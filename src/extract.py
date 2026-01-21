from typing import Generator
from egraph import EGraph
from graph import Node
from constant_analysis import ConstantAnalyzer


def staircase_product(*iterables):
    valid_iters = [iter(it) for it in iterables]
    valid_pools = [[] for _ in valid_iters]
    n = len(valid_iters)

    if n == 0:
        return

    current_indices = {(0,) * n}
    visited_indices = {(0,) * n}

    while current_indices:
        next_indices = set()

        for indices in sorted(current_indices):

            result_elements = []
            is_valid_combination = True

            for i, idx in enumerate(indices):
                while len(valid_pools[i]) <= idx:
                    try:
                        valid_pools[i].append(next(valid_iters[i]))
                    except StopIteration:
                        is_valid_combination = False
                        break

                if not is_valid_combination:
                    break
                result_elements.append(valid_pools[i][idx])

            if is_valid_combination:
                yield tuple(result_elements)

                for i in range(n):
                    next_idx = list(indices)
                    next_idx[i] += 1
                    t_next_idx = tuple(next_idx)
                    if t_next_idx not in visited_indices:
                        visited_indices.add(t_next_idx)
                        next_indices.add(t_next_idx)

        current_indices = next_indices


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
    depth: int = 0,
    max_depth: int = 3,
    root_node: Node = None,
    only_input: bool = False,
) -> Generator[tuple[set[int], ExtractNode], None, None]:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [
                extract(
                    n, egraph, depth + 1, max_depth, root_node, only_input=only_input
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
    nodes = egraph.nodes_in_eclass(node_root)
    exist_input = any(n.op == "input" for n in nodes)
    if (
        len(nodes) > 1
        or len(node.users) > 1
        or (len(node.users) > 0 and node.users[0] == root_node)
        or node == root_node
        or node.op == "input"
    ):
        if not only_input or node.op == "input":
            yield ({node_root}, ExtractNode(node.id, "input", node.name, [], {}))
    else:
        if not only_input:
            depth -= 1
    if depth > max_depth:
        return
    for eclass_node in nodes:
        if only_input and not exist_input:
            if eclass_node.id != node.id:
                continue
        if eclass_node.op == "input":
            continue
        args_extracted = [
            extract(arg, egraph, depth + 1, max_depth, root_node, only_input=only_input)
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
