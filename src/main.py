import argparse
import contextlib
import json
import itertools
import logging
from gpu_select import auto_select_visible_gpu


_AUTO_SELECTED_GPU = auto_select_visible_gpu()

from graph import Graph, Node
from add_node import RelationApplicationError, add_op_node
from convert import Converter
from dtype import DType, TensorType
from egraph import EGraph
from uf import UnionFind
from rule import (
    Rule,
    builtin_rules,
    learn_from_match,
)
from validate import validate, set_embedding_vocab_size
from config import setup_logging
from infer_input import InputRelation, load_relations_from_json
from utils import (
    configure_unified_attention_from_config_dict,
    graph_index_of,
    reset_unified_attention_config,
)
from constant_analysis import ConstantAnalyzer
from dependency_analysis import DependencyAnalyzer
from relation import relate, equal, UnRelated
from relation import RotaryInvToCosSin
from torch_execute import run_torch_op
from index_precheck import run_index_precheck


import torch
from torch._C._functorch import is_batchedtensor  # type: ignore

setup_logging()

logger = logging.getLogger(__name__)
DEFAULT_MAX_ITERATIONS = 2
_INFERCHECK_OP_ANNOTATION = "|infercheck:"
if _AUTO_SELECTED_GPU is not None:
    logger.info("Auto-selected GPU %s via CUDA_VISIBLE_DEVICES", _AUTO_SELECTED_GPU)

# TODO: fix these hacks
torch.empty = torch.zeros
torch.manual_seed(1000)

def _load_vocab_size(config_json: str | None) -> int | None:
    if not config_json:
        return None
    try:
        with open(config_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        logger.warning("Failed to load config_json %s: %s", config_json, e)
        return None
    vocab_size = payload.get("vocab_size")
    if isinstance(vocab_size, int) and vocab_size > 0:
        return vocab_size
    logger.warning("config_json %s does not contain a valid vocab_size", config_json)
    return None


def _load_config_dict(config_json: str | None) -> dict | None:
    if not config_json:
        return None
    try:
        with open(config_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        logger.warning("Failed to load config_json %s: %s", config_json, e)
        return None
    if isinstance(payload, dict):
        return payload
    logger.warning("config_json %s does not contain a JSON object", config_json)
    return None


@contextlib.contextmanager
def configured_unified_attention(config_json: str | None):
    config_dict = _load_config_dict(config_json)
    if config_dict is not None:
        configure_unified_attention_from_config_dict(config_dict)
    else:
        reset_unified_attention_config()
    try:
        yield
    finally:
        reset_unified_attention_config()


def _is_rotary_inv_name(name: str) -> bool:
    lname = name.lower()
    return "inv_freqs" in lname or ("inv" in lname and "freq" in lname)


def _is_rotary_cache_name(name: str) -> bool:
    lname = name.lower()
    return (
        "cos_sin_cache" in lname
        or ("cos" in lname and "sin" in lname and "cache" in lname)
        or "rotary_cache" in lname
    )


def _augment_rotary_input_relations(
    left_graph: Graph,
    right_graph: Graph,
    input_relations: list[InputRelation],
    config: dict | None = None,
) -> tuple[list[InputRelation], bool]:
    existing_pairs = {
        (tuple(rel.left), tuple(rel.right), rel.reverse) for rel in input_relations
    }
    left_rotary = [n for n in left_graph.inputs if _is_rotary_inv_name(n.name)]
    right_rotary = [n for n in right_graph.inputs if _is_rotary_cache_name(n.name)]
    added = False
    position_offset = 0
    if config is not None:
        raw_offset = config.get("infercheck_position_offset")
        if isinstance(raw_offset, int):
            position_offset = raw_offset
    for left in left_rotary:
        left_shape = getattr(left.type, "shape", None)
        if not (isinstance(left_shape, tuple) and len(left_shape) == 1):
            continue
        inv_dim = left_shape[0]
        if not isinstance(inv_dim, int):
            continue
        for right in right_rotary:
            right_shape = getattr(right.type, "shape", None)
            right_dtype = getattr(right.type, "dtype", None)
            if not (
                isinstance(right_shape, tuple)
                and len(right_shape) == 2
                and isinstance(right_shape[0], int)
                and isinstance(right_shape[1], int)
                and right_shape[1] == inv_dim * 2
                and isinstance(right_dtype, torch.dtype)
            ):
                continue
            key = ((left.name,), (right.name,), False)
            if key in existing_pairs:
                continue
            input_relations.append(
                InputRelation(
                    kind=[
                        RotaryInvToCosSin(
                            seq_len=right_shape[0],
                            dtype_name=str(right_dtype).split(".")[-1],
                            position_offset=position_offset,
                        )
                    ],
                    left=[left.name],
                    right=[right.name],
                    reverse=False,
                )
            )
            existing_pairs.add(key)
            added = True
            break
    return input_relations, added


def compare(
    f_path: str,
    g_path: list[str],
    relations_path: str | None,
    config_json: str | None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> bool:
    with configured_unified_attention(config_json):
        return _compare_impl(
            f_path,
            g_path,
            relations_path,
            config_json,
            max_iterations=max_iterations,
        )


def _compare_impl(
    f_path: str,
    g_path: list[str],
    relations_path: str | None,
    config_json: str | None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> bool:
    set_embedding_vocab_size(_load_vocab_size(config_json))
    config_dict = _load_config_dict(config_json)
    f = Converter.convert(f_path)
    if len(g_path) == 1:
        g = Converter.convert(g_path[0])
    else:
        g = [Converter.convert(p, suffix=f"_{i}") for i, p in enumerate(g_path)]
        assert len(g) == 2, "Currently only support merging two graphs."
        g = Graph.union_parallel(g[0], g[1])
    gs = [f, g]
    parallel_mode = hasattr(g, "all_reduce_pairs")

    if precheck_failure := run_index_precheck(gs, config_json=config_json):
        logging.error("Index precheck failed:")
        logging.error("  graph: %s", precheck_failure.graph_path)
        logging.error(
            "  node: %s = %s",
            precheck_failure.node_name,
            precheck_failure.node_src,
        )
        logging.error("  op: %s", precheck_failure.op)
        logging.error("  dim: %s", precheck_failure.indexed_dim)
        logging.error(
            "  index range: [%s, %s]",
            precheck_failure.index_min,
            precheck_failure.index_max,
        )
        logging.error("  dim size: %s", precheck_failure.dim_size)
        logging.error("  reason: %s", precheck_failure.reason)
        return False

    _annotate_unified_attention_semantics(f, config_dict)
    if isinstance(g, list):
        for graph in g:
            _annotate_unified_attention_semantics(graph, config_dict)
    else:
        _annotate_unified_attention_semantics(g, config_dict)

    # build e-graph
    egraph = EGraph.from_graphs(f, g, analysis=execute)
    # Merge all_reduce pairs from union_parallel
    if parallel_mode:
        # Parallel graphs are more sensitive to stale eclass-data propagation.
        # Use a tighter equality threshold in rebuild/repair so small tensor
        # drift does not suppress necessary updates across ranks.
        egraph.data_equal_atol = 1e-5
        egraph.data_equal_rtol = 1e-6
        for left, right in g.all_reduce_pairs:
            egraph.merge(left.id, right.id)
    bad_id = set()
    for i, value in enumerate(egraph.uf.data):
        if isinstance(value, torch.Tensor) and is_batchedtensor(value):
            bad_id.add(i)
    assert relations_path, "Input relations are required to compare two graphs."
    logger.info("Loading input relations from %s", relations_path)
    input_relations = load_relations_from_json(relations_path)
    input_relations, rotary_special_mode = _augment_rotary_input_relations(
        f, g, input_relations, config=config_dict
    )
    egraph.build_equivalence_on_parameters(f, g, input_relations)
    egraph.rebuild_all()
    rules: list[Rule] = builtin_rules()
    for i in range(1, max_iterations + 1):
        logger.info(f"=== Iteration {i} ===")
        # rewrite by rules
        matches = []
        for rule in rules:
            matches.extend(rule.match(egraph))
        for node1, node2 in matches:
            if graph_index_of(node1, gs) != graph_index_of(node2, gs):
                logger.info(f"By Rule: {node1.name} <-> {node2.name}")
            egraph.merge(node1.id, node2.id)
        egraph.rebuild()
        candidates = find_matches(
            egraph,
            bad_id,
            gs,
            i,
            parallel_mode=parallel_mode,
            rotary_special_mode=rotary_special_mode,
            cross_graph_only=(rotary_special_mode or parallel_mode),
            allow_size_ratio_match=(parallel_mode or rotary_special_mode),
        )
        for candidate in candidates:
            a, b, relations = candidate

            candidate_valid = True
            for op in relations:
                try:
                    a = add_op_node(op, a, egraph)
                except RelationApplicationError as e:
                    logger.debug(
                        "Skipping candidate %s <-> %s because %s",
                        a.name,
                        b.name,
                        e,
                    )
                    candidate_valid = False
                    break
            if not candidate_valid:
                continue
            # we already know they are equivalent
            if egraph.find(a.id) == egraph.find(b.id):
                continue

            a_value = egraph.uf.data[egraph.find(a.id)]
            b_value = egraph.uf.data[egraph.find(b.id)]

            # oh no, they are not equivalent
            value_atol, value_rtol = _candidate_value_tolerances(
                a,
                b,
                parallel_mode=parallel_mode,
                rotary_special_mode=rotary_special_mode,
            )
            if not equal(a_value, b_value, atol=value_atol, rtol=value_rtol, max_depth=1):
                continue

            # we can use rules to prove they are equivalent
            if not any(rule.match_nodes(a, b, egraph) for rule in rules):
                # we may learn new rules from the match
                if rule := learn_from_match(a, b, egraph, gs):
                    # TODO: fix this
                    try:
                        same_rule = rule.lhs == rule.rhs
                    except Exception:
                        same_rule = False
                    if same_rule:
                        egraph.merge(a.id, b.id)
                        egraph.rebuild()
                        continue
                    if rule in rules:
                        egraph.merge(a.id, b.id)
                        logging.info(f"By Rule: {a.name} <-> {b.name}")
                        egraph.rebuild()
                        continue
                    if not validate(rule):
                        # don't merge nodes if the rule is invalid
                        continue
                    rules.append(rule)
                    logging.info(f"Learned new rule: {rule}")
                else:
                    continue  # unable to learn rule, skip merging
            egraph.merge(a.id, b.id)
            logging.info(f"By Rule: {a.name} <-> {b.name}")
            egraph.rebuild()

        if match_output(rules, egraph, gs):
            return True

    if mismatch := explain_first_mismatch(egraph, gs):
        left, right = mismatch
        logging.error("First substantive mismatch:")
        logging.error("  %s: %s = %s", gs[0].path, left.name, left.src)
        logging.error("  %s: %s = %s", gs[1].path, right.name, right.src)
    logging.error("Failed to prove equivalence within iteration limit.")
    return False


def _strip_infercheck_annotation(op: str) -> str:
    return op.split(_INFERCHECK_OP_ANNOTATION, 1)[0]


def _is_unified_attention_node(node: Node) -> bool:
    return _strip_infercheck_annotation(node.op) == "torch.ops.vllm.unified_attention_with_output"


def _attention_module_name(node: Node) -> str | None:
    if not _is_unified_attention_node(node):
        return None
    if not node.args:
        return None
    name = node.args[-1]
    if isinstance(name, str):
        return name
    return None


def _infercheck_attention_tags(node: Node, config: dict | None) -> list[str]:
    if not config or config.get("model_type") != "jais":
        return []
    name = _attention_module_name(node)
    if name is None:
        return []
    if not (name.startswith("transformer.h.") and name.endswith(".attn.attn")):
        return []

    tags: list[str] = []
    if config.get("infercheck_force_jais_alibi"):
        tags.append("jais_forced_alibi")
    scale_qk_dot_by_d = config.get("mup_scale_qk_dot_by_d")
    if scale_qk_dot_by_d is None:
        scale_qk_dot_by_d = config.get("scale_qk_dot_by_d")
    if scale_qk_dot_by_d:
        tags.append("scale=dot_by_d")
    return tags


def _annotate_unified_attention_semantics(graph: Graph, config: dict | None) -> None:
    if not hasattr(graph, "nodes"):
        return
    changed = False
    for node in graph.nodes:
        tags = _infercheck_attention_tags(node, config)
        if not tags:
            continue
        base_op = _strip_infercheck_annotation(node.op)
        encoded_tags = ",".join(tags)
        annotated_op = f"{base_op}{_INFERCHECK_OP_ANNOTATION}{encoded_tags}"
        if node.op != annotated_op:
            node.op = annotated_op
            changed = True
        semantics_note = f"infercheck semantics: {', '.join(tags)}"
        if node.src is None:
            node.src = semantics_note
        elif semantics_note not in node.src:
            node.src = f"{node.src}  # {semantics_note}"
    if changed and hasattr(graph, "rebuild_op_index"):
        graph.rebuild_op_index()


def find_matches(
    egraph: EGraph,
    bad_id: set,
    gs,
    iteration: int,
    *,
    parallel_mode: bool = False,
    rotary_special_mode: bool = False,
    cross_graph_only: bool = False,
    allow_size_ratio_match: bool = False,
):
    """Try to establish equivalence between eclass."""
    groups = DependencyAnalyzer().analyze(egraph)
    for group in groups.values():
        for a, b in itertools.combinations(group, 2):
            # already equivalent
            if egraph.find(a) == egraph.find(b):
                continue
            if a in bad_id or b in bad_id:
                continue
            a_node = egraph.G.id2node[a]
            b_node = egraph.G.id2node[b]
            if a_node.op == "input" or b_node.op == "input":
                continue
            if cross_graph_only and graph_index_of(a_node, gs) == graph_index_of(b_node, gs):
                continue
            if cross_graph_only and not (
                _is_tensor_compute_node(a_node) and _is_tensor_compute_node(b_node)
            ):
                continue
            size_a = a_node.type.size()
            size_b = b_node.type.size()
            if size_a is None or size_b is None:
                continue
            if size_a == 0 or size_b == 0:
                continue
            same_size = size_a == size_b
            ratio_match = (
                allow_size_ratio_match
                and min(size_a, size_b) > 0
                and (
                    size_a // size_b == 2 and size_a % size_b == 0
                    or size_b // size_a == 2 and size_b % size_a == 0
                )
            )
            if not (same_size or ratio_match):
                continue
            if ConstantAnalyzer.is_constant(a_node) or ConstantAnalyzer.is_constant(
                b_node
            ):
                continue
            a_value = egraph.uf.data[a]
            b_value = egraph.uf.data[b]
            relate_atol, relate_rtol = _candidate_value_tolerances(
                a_node,
                b_node,
                parallel_mode=parallel_mode,
                rotary_special_mode=rotary_special_mode,
            )
            relations = relate(
                a_value,
                b_value,
                atol=relate_atol,
                rtol=relate_rtol,
                max_depth=iteration,
            )
            if isinstance(relations, UnRelated):
                continue
            logging.info(f"{a_node.name}: {a_node.src} <-> {b_node.name}: {b_node.src}")
            yield (a_node, b_node, relations)


def execute(node: Node, env, G: Graph, uf: UnionFind):
    def get_arg(parameter):
        if isinstance(parameter, Node):
            pid = uf.find(parameter.id)
            value = env[pid]
            if isinstance(value, torch.Tensor):
                if is_batchedtensor(value):
                    return value
                t = parameter.type
                if isinstance(t, TensorType):
                    target_numel = 1
                    for dim in t.shape:
                        target_numel *= dim
                    if value.numel() == target_numel:
                        try:
                            value = value.to(t.dtype).reshape(t.shape)
                        except Exception as e:
                            raise RuntimeError(
                                f"Error reshaping argument {parameter.name} to declared type"
                            ) from e
            return value
        elif isinstance(parameter, (list, tuple)):
            return parameter.__class__(get_arg(p) for p in parameter)
        elif isinstance(parameter, slice):
            return slice(
                get_arg(parameter.start),
                get_arg(parameter.stop),
                get_arg(parameter.step),
            )
        else:
            return parameter

    nid = node.id
    if nid < len(env) and isinstance(env[nid], torch.Tensor) and is_batchedtensor(env[nid]):
        return env[nid]
    if node.op == "input":
        return env[nid]
    code = node.src
    logging.debug(f"execute {node.name} = {code}")
    args = [get_arg(arg) for arg in node.args]
    kwargs = {k: get_arg(v) for k, v in node.kwargs.items()}
    try:
        value = run_torch_op(
            node.op,
            args,
            kwargs,
            is_method=node.is_method,
        )
    except Exception as e:
        logging.error(f"Error when executing: {code} -> {e}")
        raise RuntimeError(f"Error when executing {node.name} = {code}") from e
    logging.debug("%s", value)
    if node.type is None:  # some nodes may not have type info in source graph
        node.type = DType.infer(value)
    if isinstance(value, torch.Tensor):
        value = value.contiguous()
    if isinstance(value, (tuple, list)):
        value = type(value)(
            v.contiguous() if isinstance(v, torch.Tensor) else v
            for v in value
        )
    return value


def match_output(
    rules: list[Rule],
    egraph: EGraph,
    graphs: list[Graph],
    *,
    verbose: bool = True,
) -> bool:
    classes = egraph.uf.comp
    for g in graphs:
        if verbose:
            logging.info(f"Graph: {g.path}")
        for output in g.outputs:
            canonical_output = _unwrap_trivial_node(output, egraph)
            eq_class = classes[egraph.find(canonical_output.id)]
            eq_class = [find_node(n, egraph.G) for n in eq_class]
            graphs_in_class = set(graph_index_of(n, graphs) for n in eq_class)
            if len(graphs_in_class) > 1:
                if verbose:
                    logging.info("Equivalent outputs from different graphs:")
                    for n in eq_class:
                        logging.info(f"  {n.name} = {n.src}")
                    logging.info("")
            else:
                if verbose:
                    logging.info("No cross-graph equivalent outputs found for:")
                    logging.info(f"  {output.name} = {output.src}")
                    logging.info("")
                return False
    logging.info("Comparison completed.\n")
    if verbose:
        logging.info("# Learned Rules:")
        for i, rule in enumerate(rules):
            strength = getattr(rule, "validation_strength", "unvalidated")
            logging.info(f"Rule {i} [{strength}]: {rule}")
    return True


_WRAPPER_OPS = {
    "view",
    "reshape",
    "transpose",
    "contiguous",
    "clone",
    "detach",
    "type",
    "float",
    "int",
    "long",
    "bool",
    "to",
    "torch._C._autograd._get_data_attr",
}

_TRIVIAL_SLICE_OPS = {"__getitem__", "getitem", "operator.getitem"}


def explain_first_mismatch(egraph: EGraph, graphs: list[Graph]) -> tuple[Node, Node] | None:
    if len(graphs) != 2:
        return None
    outputs = list(zip(graphs[0].outputs, graphs[1].outputs))
    for left, right in outputs:
        left_frontier = _find_live_unmatched_frontier(
            left, egraph, graphs, graph_idx=0, seen=set()
        )
        right_frontier = _find_live_unmatched_frontier(
            right, egraph, graphs, graph_idx=1, seen=set()
        )
        if left_frontier or right_frontier:
            return (
                _choose_frontier_node(left_frontier, left, egraph),
                _choose_frontier_node(right_frontier, right, egraph),
            )
    return None


def _find_live_unmatched_frontier(
    node: Node,
    egraph: EGraph,
    graphs: list[Graph],
    *,
    graph_idx: int,
    seen: set[int],
) -> list[Node]:
    node = _unwrap_trivial_node(node, egraph)
    if node.id in seen:
        return []
    seen.add(node.id)

    if graph_index_of(node, graphs) != graph_idx:
        return []

    graph = graphs[graph_idx]
    child_frontiers: list[Node] = []
    for child in sorted(
        _frontier_predecessors(node),
        key=lambda current: _node_topo_key(current, graph),
    ):
        child_frontiers.extend(
            _find_live_unmatched_frontier(
                child,
                egraph,
                graphs,
                graph_idx=graph_idx,
                seen=seen,
            )
        )

    if child_frontiers:
        return _earliest_nodes(child_frontiers, graph)
    if _has_cross_graph_match(node, egraph, graphs):
        return []
    if _is_substantive_node(node):
        return [node]
    return []


def _choose_frontier_node(
    frontier: list[Node],
    fallback: Node,
    egraph: EGraph,
) -> Node:
    if frontier:
        return frontier[0]
    return _unwrap_trivial_node(fallback, egraph)


def _earliest_nodes(nodes: list[Node], graph: Graph) -> list[Node]:
    unique_nodes = {node.id: node for node in nodes}
    if not unique_nodes:
        return []
    earliest = min(_node_topo_key(node, graph) for node in unique_nodes.values())
    return sorted(
        [node for node in unique_nodes.values() if _node_topo_key(node, graph) == earliest],
        key=lambda node: node.id,
    )


def _node_topo_key(node: Node, graph: Graph) -> int:
    if node.id in graph.id2node:
        return node.id
    return 1 << 60


def _has_cross_graph_match(node: Node, egraph: EGraph, graphs: list[Graph]) -> bool:
    uf = getattr(egraph, "uf", None)
    egraph_graph = getattr(egraph, "G", None)
    if uf is None or not hasattr(uf, "comp") or egraph_graph is None:
        return False
    root = egraph.find(node.id)
    members = uf.comp[root]
    node_graph_idx = graph_index_of(node, graphs)
    for member_id in members:
        if member_id == node.id:
            continue
        other = find_node(member_id, egraph_graph)
        if graph_index_of(other, graphs) != node_graph_idx:
            return True
    return False


def _unwrap_trivial_node(node: Node, egraph: EGraph) -> Node:
    current = node
    while True:
        next_node = _unwrap_once(current, egraph)
        if next_node is None:
            return current
        current = next_node


def _unwrap_once(node: Node, egraph: EGraph) -> Node | None:
    if node.op in _WRAPPER_OPS:
        child = _single_tensor_child(node)
        if child is not None:
            return child
    if _is_trivial_causal_mask_where(node):
        child = _where_score_child(node)
        if child is not None:
            return child
    if _is_trivial_inference_dropout(node):
        child = _single_tensor_child(node)
        if child is not None:
            return child
    if node.op in _TRIVIAL_SLICE_OPS and _is_identity_like_index(node):
        child = _single_tensor_child(node)
        if child is not None:
            return child
    if node.op == "output" and node.args and isinstance(node.args[0], Node):
        return node.args[0]
    return None


def _single_tensor_child(node: Node) -> Node | None:
    candidates = _tensor_children(node)
    if len(candidates) == 1:
        return candidates[0]
    return None


def _paired_children(left: Node, right: Node) -> list[tuple[Node, Node]]:
    left_children = _tensor_children(left)
    right_children = _tensor_children(right)
    if left.op == right.op and len(left_children) == len(right_children):
        return list(zip(left_children, right_children))
    if len(left_children) == len(right_children) == 1:
        return [(left_children[0], right_children[0])]
    return []


def _tensor_children(node: Node) -> list[Node]:
    children = _extract_nodes(node.args) + _extract_nodes(tuple(node.kwargs.values()))
    return [child for child in children if _is_tensor_value_node(child)]


def _frontier_predecessors(node: Node) -> list[Node]:
    op = _strip_infercheck_annotation(node.op)
    if _is_trivial_mask_builder_where(node):
        return []
    if op == "torch.ops.vllm.unified_attention_with_output":
        return [
            arg
            for arg in node.args[:3]
            if isinstance(arg, Node) and _is_tensor_value_node(arg)
        ]
    if op == "torch._C._nn.linear":
        if node.args and isinstance(node.args[0], Node) and _is_tensor_value_node(node.args[0]):
            return [node.args[0]]
        return []
    if op == "torch.addmm":
        if (
            len(node.args) >= 2
            and isinstance(node.args[1], Node)
            and _is_tensor_value_node(node.args[1])
        ):
            return [node.args[1]]
        return []
    if op == "torch.nn.functional.layer_norm":
        if node.args and isinstance(node.args[0], Node) and _is_tensor_value_node(node.args[0]):
            return [node.args[0]]
        return []
    if op == "torch.nn.functional.dropout" or op == "torch.dropout":
        if node.args and isinstance(node.args[0], Node) and _is_tensor_value_node(node.args[0]):
            return [node.args[0]]
        return []
    if op == "torch.where":
        data_children = []
        for arg in node.args[1:3]:
            if isinstance(arg, Node) and _is_tensor_value_node(arg):
                if getattr(arg.type, "dtype", None) != torch.bool:
                    data_children.append(arg)
        if data_children:
            return data_children
        return []
    return _tensor_children(node)


def _extract_nodes(value) -> list[Node]:
    if isinstance(value, Node):
        return [value]
    if isinstance(value, (list, tuple)):
        nodes = []
        for item in value:
            nodes.extend(_extract_nodes(item))
        return nodes
    return []


def _is_identity_like_index(node: Node) -> bool:
    if len(node.args) < 2:
        return False
    index = node.args[1]
    if not isinstance(index, (list, tuple)):
        return False
    has_axis_change = False
    for item in index:
        if item is Ellipsis:
            continue
        if item is None:
            has_axis_change = True
            continue
        if isinstance(item, slice):
            if item.start in (None, 0) and item.step is None and item.stop is None:
                continue
            return False
        return False
    return not has_axis_change


def _is_trivial_inference_dropout(node: Node) -> bool:
    if node.op not in {"torch.nn.functional.dropout", "torch.dropout"}:
        return False
    training = node.kwargs.get("training")
    if training is None and len(node.args) >= 3:
        training = node.args[2]
    return training is False


def _where_score_child(node: Node) -> Node | None:
    if node.op != "torch.where" or len(node.args) < 3:
        return None
    cond, score, other = node.args[:3]
    if not (
        isinstance(cond, Node)
        and _is_tensor_value_node(cond)
        and getattr(cond.type, "dtype", None) == torch.bool
    ):
        return None
    if not (isinstance(score, Node) and _is_tensor_value_node(score)):
        return None
    if getattr(score.type, "shape", None) != getattr(node.type, "shape", None):
        return None
    if isinstance(other, Node):
        return None
    return score


def _is_trivial_causal_mask_where(node: Node) -> bool:
    return _where_score_child(node) is not None


def _is_trivial_mask_builder_where(node: Node) -> bool:
    if node.op != "torch.where" or len(node.args) < 3:
        return False
    cond, score, other = node.args[:3]
    if not (
        isinstance(cond, Node)
        and _is_tensor_value_node(cond)
        and getattr(cond.type, "dtype", None) == torch.bool
    ):
        return False
    if not isinstance(score, Node):
        return False
    score_dtype = getattr(getattr(score, "type", None), "dtype", None)
    score_shape = getattr(getattr(score, "type", None), "shape", None)
    if not isinstance(score_dtype, torch.dtype) or score_dtype == torch.bool:
        return False
    if score_shape not in {(), (1,)}:
        return False
    return True


def _is_substantive_node(node: Node) -> bool:
    return (
        _is_tensor_compute_node(node)
        and not _is_trivial_mask_builder_where(node)
        and node.op not in _WRAPPER_OPS
        and node.op not in _TRIVIAL_SLICE_OPS
    )


def _is_tensor_value_node(node: Node) -> bool:
    return (
        isinstance(getattr(node, "type", None), TensorType)
        and isinstance(getattr(node.type, "dtype", None), torch.dtype)
    )


def _is_tensor_compute_node(node: Node) -> bool:
    return (
        node.op != "input"
        and isinstance(node.type, TensorType)
        and isinstance(getattr(node.type, "dtype", None), torch.dtype)
        and node.type.dtype.is_floating_point
    )


def _candidate_value_tolerances(
    left: Node,
    right: Node,
    *,
    parallel_mode: bool,
    rotary_special_mode: bool,
) -> tuple[float, float]:
    if parallel_mode:
        if "all_reduce" in left.op or "all_reduce" in right.op:
            return 1e-1, 1e-1
        return 1e-2, 1e-2
    if rotary_special_mode:
        return 2.5e-2, 2.5e-2
    return 1e-2, 1e-2


def find_node(id: int, G: Graph) -> Node:
    if id in G.id2node:
        return G.id2node[id]
    raise ValueError(f"Node id {id} not found in graph")


# for debug only
def find_node_by_name(name: str, gs: list[Graph]) -> Node:
    for g in gs:
        for node in g.nodes:
            if node.name == name:
                return node
    raise ValueError(f"Node name {name} not found in any graph")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two computational graphs")
    parser.add_argument(
        "--f_path", help="Path to the first traced model graph", required=True
    )
    parser.add_argument(
        "--g_path",
        help="Path to the second traced model graph",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--relations",
        help="Path to a JSON file describing input relations generated by infer_input",
        required=True,
    )
    parser.add_argument(
        "--config",
        help="Optional model config JSON used by validator (e.g. vocab_size)",
        required=False,
    )
    parser.add_argument(
        "--max_iterations",
        help="Maximum number of main e-graph iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
    )
    args = parser.parse_args()

    result = compare(
        args.f_path,
        args.g_path,
        relations_path=args.relations,
        config_json=args.config,
        max_iterations=args.max_iterations,
    )
    if not result:
        exit(1)
