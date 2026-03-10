from graph import Node
from constant_analysis import ConstantAnalyzer


class DependencyAnalyzer:
    def __init__(self):
        self.deps_cache = {}
        self.groups = {}
        self.in_progress = set()

    def get_deps(self, node: Node, egraph) -> frozenset[Node]:
        eclass_id = node.id
        if eclass_id in self.deps_cache:
            return self.deps_cache[eclass_id]
        if eclass_id in self.in_progress:
            return frozenset()
        self.in_progress.add(eclass_id)

        try:
            max_dep = set()
            for nid in egraph.uf.comp[egraph.uf.find(eclass_id)]:
                n = egraph.G.id2node[nid]
                if n.op == "input":
                    current_dep = {n}
                else:
                    current_dep = set()
                    for subnode in collect_subnodes(n):
                        current_dep.update(self.get_deps(subnode, egraph))
                if len(current_dep) > len(max_dep):
                    max_dep = current_dep

            res = frozenset(max_dep)
            self.deps_cache[eclass_id] = res
            return res
        finally:
            self.in_progress.remove(eclass_id)

    def analyze(self, egraph) -> dict[frozenset[Node], list[int]]:
        if self.groups:
            return self.groups
        roots = [i for i, p in enumerate(egraph.uf.parent) if i == egraph.uf.find(i)]
        groups = {}
        for r in roots:
            d = self.get_deps(egraph.G.id2node[r], egraph)
            if d not in groups:
                groups[d] = []
            groups[d].append(r)

        self.groups = groups
        return groups


def collect_subnode(node: Node | list | tuple) -> set[Node]:
    if isinstance(node, Node):
        if ConstantAnalyzer.is_constant(node):
            return set()
        return {node}
    elif isinstance(node, (list, tuple)):
        res = set()
        for item in node:
            res.update(collect_subnode(item))
        return res
    return set()


def collect_subnodes(node: Node) -> set[Node]:
    nodes = set()
    for arg in node.args:
        nodes.update(collect_subnode(arg))
    for kwarg in node.kwargs.values():
        nodes.update(collect_subnode(kwarg))
    return nodes


dependency_analyzer = DependencyAnalyzer()
