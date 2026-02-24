from graph import Graph, Node
from add_node import add_op_node
from convert import Converter
from dtype import DType
from egraph import EGraph
from uf import UnionFind
from rule import Rule, learn_from_match
from validate import validate, set_embedding_vocab_size
from config import setup_logging
from infer_input import load_relations_from_json
from utils import hf_to_vllm_qkv, hf_to_vllm_qkv_bias, graph_index_of
from constant_analysis import ConstantAnalyzer
from dependency_analysis import DependencyAnalyzer
from relation import relate, equal, UnRelated


import torch
import operator
import itertools
import logging
import argparse
import json
from torch._C._functorch import is_batchedtensor  # type: ignore

setup_logging()

logger = logging.getLogger(__name__)

# TODO: fix these hacks
torch.empty = torch.zeros

EXEC_GLOBALS = {
    "torch": torch,
    "device": torch.device,
    "Add": operator.add,
    "Mult": operator.mul,
    "Sub": operator.sub,
    "NotEq": operator.ne,
    "Neg": operator.neg,
    "MatMult": operator.matmul,
    "Gt": operator.gt,
    "Lt": operator.lt,
    "GtE": operator.ge,
    "BitAnd": operator.and_,
    "BitOr": operator.or_,
    "Invert": operator.invert,
    "hf_to_vllm_qkv": hf_to_vllm_qkv,
    "hf_to_vllm_qkv_bias": hf_to_vllm_qkv_bias,
}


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


def compare(
    f_path: str, g_path: list[str], relations_path: str | None, config_json: str | None
) -> bool:
    set_embedding_vocab_size(_load_vocab_size(config_json))
    f = Converter.convert(f_path)
    if len(g_path) == 1:
        g = Converter.convert(g_path[0])
    else:
        g = [Converter.convert(p, suffix=f"_{i}") for i, p in enumerate(g_path)]
        assert len(g) == 2, "Currently only support merging two graphs."
        g = Graph.union_parallel(g[0], g[1])
    gs = [f, g]

    # build e-graph
    egraph = EGraph.from_graphs(f, g, analysis=execute)
    # Merge all_reduce pairs from union_parallel
    if hasattr(g, "all_reduce_pairs"):
        for left, right in g.all_reduce_pairs:
            egraph.merge(left.id, right.id)
    bad_id = set()
    for i, value in enumerate(egraph.uf.data):
        if isinstance(value, torch.Tensor) and is_batchedtensor(value):
            bad_id.add(i)
    assert relations_path, "Input relations are required to compare two graphs."
    logger.info("Loading input relations from %s", relations_path)
    input_relations = load_relations_from_json(relations_path)
    egraph.build_equivalence_on_parameters(f, g, input_relations)
    egraph.rebuild_all()
    rules: list[Rule] = []
    for i in range(1, 21):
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
        candidates = find_matches(egraph, bad_id, gs, i)
        for candidate in candidates:
            a, b, relations = candidate

            for op in relations:
                a = add_op_node(op, a, egraph)
            # we already know they are equivalent
            if egraph.find(a.id) == egraph.find(b.id):
                continue

            a_value = egraph.uf.data[egraph.find(a.id)]
            b_value = egraph.uf.data[egraph.find(b.id)]

            # oh no, they are not equivalent
            if not equal(a_value, b_value, atol=1e-2, rtol=1e-2, max_depth=1):
                continue

            # we can use rules to prove they are equivalent
            if not any(rule.match_nodes(a, b, egraph) for rule in rules):
                # we may learn new rules from the match
                if rule := learn_from_match(a, b, egraph, gs):
                    # TODO: remove this assertion after debugging
                    assert rule not in rules
                    if not validate(rule):
                        # don't merge nodes if the rule is invalid
                        continue
                    rules.append(rule)
                    # if graph_index_of(a, gs) != graph_index_of(b, gs):
                    logging.info(f"Learned new rule: {rule}")
                else:
                    continue  # unable to learn rule, skip merging
            egraph.merge(a.id, b.id)
            # if graph_index_of(a, gs) != graph_index_of(b, gs):
            logging.info(f"By Rule: {a.name} <-> {b.name}")
            egraph.rebuild()

        if match_output(rules, egraph, gs):
            return True

    # print the last matched nodes for debug
    for g in gs:
        logging.info(f"Graph: {g.path}")
        for node in reversed(g.nodes):
            if egraph.find(node.id) in bad_id:
                continue
            eq_class = egraph.uf
            eq_class = egraph.uf.comp[egraph.find(node.id)]
            eq_class = [find_node(n, egraph.G) for n in eq_class]
            graphs_in_class = set(graph_index_of(n, gs) for n in eq_class)
            if len(graphs_in_class) > 1:
                logging.info("Equivalent outputs from different graphs:")
                for n in eq_class:
                    logging.info(f"  {n.name} = {n.src}")
                logging.info("")
                break
    logging.error("Failed to prove equivalence within iteration limit.")
    return False


def find_matches(egraph: EGraph, bad_id: set, gs, iteration: int):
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
            size_a = a_node.type.size()
            size_b = b_node.type.size()
            if size_a is None or size_b is None:
                continue
            if not (size_a == size_b or size_a // size_b == 2 or size_b // size_a == 2):
                continue
            if ConstantAnalyzer.is_constant(a_node) or ConstantAnalyzer.is_constant(
                b_node
            ):
                continue
            a_value = egraph.uf.data[a]
            b_value = egraph.uf.data[b]
            relations = relate(
                a_value,
                b_value,
                max_depth=iteration,
            )
            if isinstance(relations, UnRelated):
                continue
            # if graph_index_of(a_node, gs) != graph_index_of(b_node, gs):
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
                try:
                    t = parameter.type
                    value = value.to(t.dtype).reshape(t.shape)
                except Exception as e:
                    print(e)
                    breakpoint()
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
    if isinstance(env[nid], torch.Tensor) and is_batchedtensor(env[nid]):
        return env[nid]
    if node.op == "input":
        return env[nid]
    code = node.src
    logging.debug(f"execute {node.name} = {code}")
    args = [get_arg(arg) for arg in node.args]
    kwargs = {k: get_arg(v) for k, v in node.kwargs.items()}
    # TODO: fix this
    kwargs.pop("attn_mask", None)
    kwargs.pop("scale", None)
    try:
        if node.is_method:
            obj = args[0]
            method = getattr(obj, node.op)
            value = method(*args[1:], **kwargs)
        else:
            f = eval(node.op, EXEC_GLOBALS)
            value = f(*args, **kwargs)
    except Exception as e:
        logging.error(f"Error when executing: {code} -> {e}")
        breakpoint()
    logging.debug("%s", value)
    if node.type is None:  # some nodes may not have type info in source graph
        node.type = DType.infer(value)
    if isinstance(value, torch.Tensor):
        value = value.contiguous()
    if isinstance(value, (tuple, list)):
        value = type(value)(
            v.contiguous() if isinstance(v, torch.Tensor) else v for v in value
        )
    return value


def match_output(rules: list[Rule], egraph: EGraph, graphs: list[Graph]) -> bool:
    # Find all equivalence classes
    classes: list[list[int]] = egraph.uf.comp
    for g in graphs:
        logging.info(f"Graph: {g.path}")
        for output in g.outputs:
            # Check if equivalence class has nodes from different graphs
            eq_class = classes[egraph.find(output.id)]
            eq_class = [find_node(n, egraph.G) for n in eq_class]
            graphs_in_class = set(graph_index_of(n, graphs) for n in eq_class)
            if len(graphs_in_class) > 1:
                logging.info("Equivalent outputs from different graphs:")
                for n in eq_class:
                    logging.info(f"  {n.name} = {n.src}")
                logging.info("")
            else:
                logging.info("No cross-graph equivalent outputs found for:")
                logging.info(f"  {output.name} = {output.src}")
                logging.info("")
                return False
    logging.info("Comparison completed.\n")
    logging.info("# Learned Rules:")
    for i, rule in enumerate(rules):
        strength = getattr(rule, "validation_strength", "unvalidated")
        logging.info(f"Rule {i} [{strength}]: {rule}")
    return True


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
    args = parser.parse_args()

    result = compare(
        args.f_path,
        args.g_path,
        relations_path=args.relations,
        config_json=args.config,
    )
    if not result:
        exit(1)
