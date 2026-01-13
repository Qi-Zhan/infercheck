from typing import Generator
from egraph import EGraph
from graph import Node
from constant_analysis import ConstantAnalyzer


def staircase_product(*iterables):
    valid_pools = []
    valid_iters = []

    for it in iterables:
        iterator = iter(it)
        try:
            first_val = next(iterator)
            valid_pools.append([first_val])
            valid_iters.append(iterator)
        except StopIteration:
            continue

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


def extract(
    node, egraph: EGraph, depth: int = 0, max_depth: int = 4
) -> Generator[tuple[set[int], list[int]], None, None]:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [extract(n, egraph, depth, max_depth) for n in node]
            for combination in staircase_product(*extracted):
                ids_set = set()
                ids_list = []
                for ids, ids_list_part in combination:
                    ids_set.update(ids)
                    ids_list.extend(ids_list_part)
                    yield (ids_set, ids_list)
        return
    if ConstantAnalyzer.is_constant(node):
        return
    node_root = egraph.find(node.id)
    yield ({node_root}, [node.id])
    if depth > max_depth:
        return
    nodes = egraph.nodes_in_eclass(node.id)
    for eclass_node in nodes:
        if eclass_node.op == "input":
            continue
        args_extracted = []
        for arg in eclass_node.args:
            arg_extracted = extract(arg, egraph, depth + 1, max_depth)
            args_extracted.append(arg_extracted)
        for kwarg in eclass_node.kwargs.values():
            kwarg_extracted = extract(kwarg, egraph, depth + 1, max_depth)
            args_extracted.append(kwarg_extracted)
        for args_combination in staircase_product(*args_extracted):
            ids_set = set()
            ids_list = [eclass_node.id]
            for ids, ids_list_part in args_combination:
                ids_set.update(ids)
                ids_list.extend(ids_list_part)
            yield (ids_set, ids_list)
