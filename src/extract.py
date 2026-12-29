import heapq
from collections import defaultdict
from itertools import chain

from egraph import EGraph
from graph import Node
from constant_analysis import ConstantAnalyzer
from utils import graph_index_of

_MAX_PATTERN_OPS = 4000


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


def _children(value):
    if isinstance(value, Node):
        if not ConstantAnalyzer.is_constant(value):
            yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _children(item)


class _Hypergraph:
    """One immutable snapshot per match. A later merge can change every root."""

    def __init__(self, left: Node, right: Node, eg: EGraph):
        self.eg = eg
        self.parents = None
        self.edges: dict[int, list[Node]] = {}
        self.tails: dict[int, tuple[int, ...]] = {}
        self.roots = (eg.find(left.id), eg.find(right.id))
        self.common = self._reachable(self.roots[0]) & self._reachable(self.roots[1])

    def _reachable(self, root):
        seen = set()
        todo = [root]
        while todo:
            r = todo.pop()
            if r in seen:
                continue
            seen.add(r)
            if r not in self.edges:
                self.edges[r] = []
                for node in self.eg.nodes_in_eclass(r):
                    if node.op == "input":
                        continue
                    tails = tuple(
                        self.eg.find(child.id)
                        for arg in chain(node.args, node.kwargs.values())
                        for child in _children(arg)
                    )
                    if r in tails:  # Cannot occur in a minimum finite derivation.
                        continue
                    self.edges[r].append(node)
                    self.tails[node.id] = tails
            for node in self.edges[r]:
                todo.extend(self.tails[node.id])
        return seen

    def shortest(self, side, banned):
        """Knuth's algorithm. Each op costs one, constants and cut leaves zero."""
        root = self.roots[side]
        pending = {}
        cost = {}
        parents = defaultdict(list)
        queue = []
        visited = set()
        todo = [root]
        while todo:
            r = todo.pop()
            if r in visited:
                continue
            visited.add(r)
            if r in self.common and (None, r) not in banned:
                heapq.heappush(queue, (0, r, -1))
                continue
            for node in self.edges[r]:
                if (side, node.id) in banned:
                    continue
                tails = self.tails[node.id]
                pending[node.id] = len(tails)
                cost[node.id] = 1
                if not tails:
                    heapq.heappush(queue, (1, r, node.id))
                for child in tails:  # Repeated arguments contribute repeatedly.
                    parents[child].append((r, node.id))
                    todo.append(child)

        best = {}
        while queue:
            distance, r, edge = heapq.heappop(queue)
            if r in best:
                continue
            best[r] = edge
            if r == root:
                return distance, self._trace(root, best)
            for head, eid in parents[r]:
                pending[eid] -= 1
                cost[eid] += distance
                if not pending[eid]:
                    heapq.heappush(queue, (cost[eid], head, eid))
        return None

    def _trace(self, root, best):
        cut = set()
        ops = {}
        todo = [root]
        while todo:
            r = todo.pop()
            if best[r] == -1:
                cut.add(r)
            elif r not in ops:
                ops[r] = best[r]
                todo.extend(self.tails[best[r]])
        return cut, ops

    def repairs(self, side, trace, missing):
        """Necessary deviations along a path from the other root to missing."""
        # Only a cut on such a path, or an edge introducing a new child
        # on it, can expose the missing leaf. Ignoring bans here is safe:
        # it can overestimate reachability but cannot prune a valid path.
        if self.parents is None:
            self.parents = defaultdict(set)
            for r, edges in self.edges.items():
                for edge in edges:
                    for child in self.tails[edge.id]:
                        self.parents[child].add(r)
        ancestors = {missing}
        todo = [missing]
        while todo:
            for parent in self.parents[todo.pop()]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    todo.append(parent)

        cut, ops = trace
        for r in sorted(cut & ancestors):
            yield {(None, r)}
        for r, eid in ops.items():
            if r not in ancestors or len(self.edges[r]) == 1:
                continue
            # Parallel hyperedges with the same children cannot change
            # the frontier. Exclude all of them in a single branch.
            old = set(self.tails[eid])
            alternatives = {
                n.id for n in self.edges[r]
                if any(c in ancestors and c not in old for c in self.tails[n.id])
            }
            if alternatives:
                yield {(side, n.id) for n in self.edges[r] if n.id not in alternatives}

    def materialize(self, value, ops):
        if isinstance(value, (list, tuple)):
            return type(value)([self.materialize(v, ops) for v in value])
        if not isinstance(value, Node):
            return value
        r = self.eg.find(value.id)
        if ConstantAnalyzer.is_constant(value):
            return self.eg.uf.data[r]
        if r not in ops:
            return ExtractNode(value.id, "input", value.name, [], {})
        node = self.eg.G.id2node[ops[r]]
        return ExtractNode(
            node.id, node.op, node.name,
            self.materialize(node.args, ops),
            {k: self.materialize(v, ops) for k, v in node.kwargs.items()},
        )


def paired_extractions(left: Node, right: Node, eg: EGraph, limit: int = 4096):
    """Conflict-directed A* for a minimum-op pair with identical cut leaves.

    A state forbids stops (None, class) globally or operators (side, node)
    locally. Use one representative per class per side. Refinement only
    increases the two shortest distances. Charge the left distance increase
    on each transition, and the right cost on accepting a pair. Then g is
    the left distance and h the relaxed right distance, a consistent bound.
    """
    graph = _Hypergraph(left, right, eg)
    queue = []
    seen = set()

    def push(banned):
        if banned in seen or len(seen) > limit:
            return
        seen.add(banned)
        if len(seen) > limit:
            return  # Incomplete expansion: do not claim a minimum.
        lhs = graph.shortest(0, banned)
        if lhs is None:
            return
        rhs = graph.shortest(1, banned)
        if rhs is None:
            return
        g, left_trace = lhs
        h, right_trace = rhs
        heapq.heappush(queue, (g + h, len(seen), banned, left_trace, right_trace))

    push(frozenset())
    while queue and len(seen) <= limit:
        cost, _, banned, lhs, rhs = heapq.heappop(queue)
        # Limit the unfolded tree as well as the search. A small DAG with
        # repeated children can otherwise expand into an exponential tree.
        if cost > _MAX_PATTERN_OPS:
            return
        conflict = lhs[0] ^ rhs[0]
        if conflict:
            # Either remove x as a leaf, or expose it on the missing side.
            x = min(conflict)
            push(banned | {(None, x)})
            side = 1 if x in lhs[0] else 0
            for changes in graph.repairs(side, (lhs, rhs)[side], x):
                push(banned | changes)
            continue

        yield (lhs[0], graph.materialize(left, lhs[1]),
               graph.materialize(right, rhs[1]))
        # The caller rejected this pattern. A distinct pair must open
        # a leaf or change a representative on at least one side.
        for r in sorted(lhs[0]):
            if graph.edges[r]:
                push(banned | {(None, r)})
        for side, (_, ops) in enumerate((lhs, rhs)):
            for r, eid in ops.items():
                if len(graph.edges[r]) > 1:
                    push(banned | {(side, eid)})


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
