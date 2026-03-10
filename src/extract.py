import heapq
from typing import Generator
from egraph import EGraph
from graph import Node
from constant_analysis import ConstantAnalyzer
from utils import graph_index_of

_MAX_EXTRACT_BUDGET = 4000


def staircase_product(*iterables):
    valid_iters = [iter(it) for it in iterables]
    valid_pools = [[] for _ in valid_iters]
    n = len(valid_iters)

    if n == 0:
        return

    def _ensure_available(pool_index: int, item_index: int) -> bool:
        pool = valid_pools[pool_index]
        iterator = valid_iters[pool_index]
        while len(pool) <= item_index:
            try:
                pool.append(next(iterator))
            except StopIteration:
                return False
        return True

    start = (0,) * n
    heap: list[tuple[int, tuple[int, ...]]] = [(0, start)]
    visited_indices = {start}

    while heap:
        _, indices = heapq.heappop(heap)
        result_elements = []

        for i, idx in enumerate(indices):
            if not _ensure_available(i, idx):
                break
            result_elements.append(valid_pools[i][idx])
        else:
            yield tuple(result_elements)

            for i in range(n - 1, -1, -1):
                next_idx = list(indices)
                next_idx[i] += 1
                next_indices = tuple(next_idx)
                if next_indices in visited_indices:
                    continue
                visited_indices.add(next_indices)
                heapq.heappush(heap, (sum(next_indices), next_indices))


class ExtractNode:
    def __init__(self, id, op, name, args, kwargs):
        self.id = id
        self.op = op
        self.name = name
        self.args = args
        self.kwargs = kwargs

    def leaves(self):
        if self.op == "input":
            return {self.id}
        else:
            leaves = set()
            for arg in self.args:
                if isinstance(arg, ExtractNode):
                    leaves.update(arg.leaves())
                elif isinstance(arg, (list, tuple)):
                    for item in arg:
                        if isinstance(item, ExtractNode):
                            leaves.update(item.leaves())
            for kwarg in self.kwargs.values():
                if isinstance(kwarg, ExtractNode):
                    leaves.update(kwarg.leaves())
            return leaves


def extract(
    node,
    egraph: EGraph,
    common: set[int] = set(),
    _path: frozenset[int] = frozenset(),
    _budget: list[int] | None = None,
) -> Generator[tuple[set[int], ExtractNode], None, None]:
    if _budget is None:
        _budget = [_MAX_EXTRACT_BUDGET]
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [
                extract(
                    n,
                    egraph,
                    common,
                    _path,
                    _budget,
                )
                for n in node
            ]
            for combination in staircase_product(*extracted):
                ids_set = set()
                ids_list = []
                for ids, ids_list_part in combination:
                    ids_set.update(ids)
                    ids_list.append(ids_list_part)
                yield (ids_set, type(node)(ids_list))
        else:
            yield (set(), node)
        return
    node_root = egraph.find(node.id)
    if ConstantAnalyzer.is_constant(node):
        yield (set(), egraph.uf.data[node_root])
        return
    if _budget[0] <= 0:
        yield ({node_root}, ExtractNode(node.id, "input", node.name, [], {}))
        return
    _budget[0] -= 1
    nodes = egraph.nodes_in_eclass(node_root)
    if node_root in common:
        yield ({node_root}, ExtractNode(node.id, "input", node.name, [], {}))
    # Cycle detection: skip e-classes already on the current extraction path
    if node_root in _path:
        return
    child_path = _path | {node_root}
    for eclass_node in nodes:
        if eclass_node.op == "input":
            continue
        args_extracted = [
            extract(
                arg,
                egraph,
                common,
                child_path,
                _budget,
            )
            for arg in eclass_node.args + list(eclass_node.kwargs.values())
        ]

        for args_combination_ in staircase_product(*args_extracted):
            assert len(args_combination_) == len(eclass_node.args) + len(
                eclass_node.kwargs
            )
            args_ids_set = set()
            args_combination, kwargs_combination = (
                args_combination_[: len(eclass_node.args)],
                args_combination_[len(eclass_node.args) :],
            )
            kwargs_dict = {}
            args_list = []
            for ids, arg_part in args_combination:
                args_ids_set.update(ids)
                args_list.append(arg_part)
            for ids, kwarg_part in kwargs_combination:
                args_ids_set.update(ids)
                key = list(eclass_node.kwargs.keys())[len(kwargs_dict)]
                kwargs_dict[key] = kwarg_part
            node = ExtractNode(
                eclass_node.id,
                eclass_node.op,
                eclass_node.name,
                args_list,
                kwargs_dict,
            )
            yield (args_ids_set, node)


def extract_max(
    node,
    egraph: EGraph,
    depth: int = 0,
    max_depth: int = 15,
) -> tuple[set[int], ExtractNode, int]:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [extract_max(n, egraph, depth + 1, max_depth) for n in node]
            total_ids = set()
            total_s = 0
            extracted_list = []
            for ids, part, s in extracted:
                total_ids.update(ids)
                extracted_list.append(part)
                total_s += s
            return total_ids, type(node)(extracted_list), total_s
        else:
            return set(), node, 0
    node_root = egraph.find(node.id)
    if ConstantAnalyzer.is_constant(node):
        return set(), egraph.uf.data[node_root], 0
    nodes = egraph.nodes_in_eclass(node_root)
    if depth > max_depth:
        return {node_root}, ExtractNode(node.id, "input", node.name, [], {}), 1
    best_0, best_1, best_2 = None, None, -1
    for eclass_node in nodes:
        if eclass_node.op == "input":
            continue
        args_extracted = [
            extract_max(arg, egraph, depth + 1, max_depth)
            for arg in eclass_node.args + list(eclass_node.kwargs.values())
        ]
        current_2 = 1
        args_ids_set = set()
        args_combination, kwargs_combination = (
            args_extracted[: len(eclass_node.args)],
            args_extracted[len(eclass_node.args) :],
        )
        kwargs_dict = {}
        args_list = []
        for ids, arg_part, s in args_combination:
            args_ids_set.update(ids)
            args_list.append(arg_part)
            current_2 += s
        for ids, kwarg_part, s in kwargs_combination:
            args_ids_set.update(ids)
            key = list(eclass_node.kwargs.keys())[len(kwargs_dict)]
            kwargs_dict[key] = kwarg_part
            current_2 += s
        if current_2 > best_2:
            best_2 = current_2
            best_0 = args_ids_set
            best_1 = ExtractNode(
                eclass_node.id,
                eclass_node.op,
                eclass_node.name,
                args_list,
                kwargs_dict,
            )
    assert best_0 is not None
    return best_0, best_1, best_2


def extract_special(
    node,
    egraph: EGraph,
    depth: int = 0,
    max_depth: int = 15,
    gs: list = [],
) -> tuple[set[int], ExtractNode]:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [
                extract_special(n, egraph, depth + 1, max_depth, gs) for n in node
            ]
            total_ids = set()
            extracted_list = []
            for ids, part in extracted:
                total_ids.update(ids)
                extracted_list.append(part)
            return total_ids, type(node)(extracted_list)
        else:
            return set(), node
    node_root = egraph.find(node.id)
    if ConstantAnalyzer.is_constant(node):
        return set(), egraph.uf.data[node_root]

    if node.op != "input":
        eclass_node = node
    else:
        # find first graph_index not equal node
        g_index = graph_index_of(node, gs)
        nodes = egraph.nodes_in_eclass(node_root)
        eclass_node = None
        for n in nodes:
            if graph_index_of(n, gs) != g_index:
                eclass_node = n
                break
        if eclass_node is None:
            eclass_node = node

    if eclass_node.op == "input":
        return {node_root}, ExtractNode(
            eclass_node.id, "input", eclass_node.name, [], {}
        )
    args_extracted = [
        extract_special(arg, egraph, depth + 1, max_depth, gs)
        for arg in eclass_node.args + list(eclass_node.kwargs.values())
    ]
    args_ids_set = set()
    args_combination, kwargs_combination = (
        args_extracted[: len(eclass_node.args)],
        args_extracted[len(eclass_node.args) :],
    )
    kwargs_dict = {}
    args_list = []
    for ids, arg_part in args_combination:
        args_ids_set.update(ids)
        args_list.append(arg_part)
    for ids, kwarg_part in kwargs_combination:
        args_ids_set.update(ids)
        key = list(eclass_node.kwargs.keys())[len(kwargs_dict)]
        kwargs_dict[key] = kwarg_part
    extracted = ExtractNode(
        eclass_node.id,
        eclass_node.op,
        eclass_node.name,
        args_list,
        kwargs_dict,
    )
    return args_ids_set, extracted


def exist_cache(node: Node) -> bool:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            for n in node:
                if exist_cache(n):
                    return True
            return False
        return False
    if (
        "emb_buffers_inv_freq_" in node.name
        or "_emb_buffers_cos_sin_cache_" in node.name
    ):
        return True
    for arg in node.args:
        if exist_cache(arg):
            return True
    for kwarg in node.kwargs.values():
        if exist_cache(kwarg):
            return True
    return False


def collect_subnodes(node: Node) -> set[Node]:
    nodes = set()
    for arg in node.args:
        if isinstance(arg, Node):
            nodes.add(arg)
    for kwarg in node.kwargs.values():
        if isinstance(kwarg, Node):
            nodes.add(kwarg)
    return nodes


def clean_nodes(nodes: list[Node]):
    """Handle case that a <-> b and a = f(b)"""
    new_nodes = []
    for n in nodes:
        subnodes = collect_subnodes(n)
        if len(subnodes) == 1:
            subnode = list(subnodes)[0]
            if subnode in nodes:
                continue
        new_nodes.append(n)
    return new_nodes
