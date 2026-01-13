from egraph import EGraph
from graph import Node
from constant_analysis import ConstantAnalyzer

import itertools


def extract(
    node, egraph: EGraph, depth: int = 0, max_depth: int = 3
) -> list[tuple[set[int], list[int]]]:
    if not isinstance(node, Node):
        if isinstance(node, (list, tuple)):
            extracted = [a for n in node if (a := extract(n, egraph, depth, max_depth))]
            if not extracted:
                return None
            s = []
            for combination in itertools.product(*extracted):
                ids_set = set()
                ids_list = []
                for ids, ids_list_part in combination:
                    ids_set.update(ids)
                    ids_list.extend(ids_list_part)
                s.append((ids_set, ids_list))
            return s
        else:  # constant
            return None
    if ConstantAnalyzer.is_constant(node):
        return None
    s = []
    node_root = egraph.find(node.id)
    s.append(({node_root}, [node.id]))
    if depth > max_depth:
        return s
    nodes = egraph.nodes_in_eclass(node.id)
    for eclass_node in nodes:
        if eclass_node.op == "input":
            continue
        args_extracted = []
        for arg in eclass_node.args:
            arg_extracted = extract(arg, egraph, depth + 1, max_depth)
            if arg_extracted:
                args_extracted.append(arg_extracted)
        for kwarg in eclass_node.kwargs.values():
            kwarg_extracted = extract(kwarg, egraph, depth + 1, max_depth)
            if kwarg_extracted:
                args_extracted.append(kwarg_extracted)
        for args_combination in itertools.product(*args_extracted):
            ids_set = set()
            ids_list = [eclass_node.id]
            for ids, ids_list_part in args_combination:
                ids_set.update(ids)
                ids_list.extend(ids_list_part)
            s.append((ids_set, ids_list))
    return s
