from graph import Node
from dtype import SymbolType
from dataclasses import dataclass
from typing import Any
from egraph import EGraph
from uf import UnionFind
from extract import extract, ExtractedNode


@dataclass
class Pattern:
    def match(self, node, binding, uf):
        raise NotImplementedError("Subclasses should implement this method.")


@dataclass
class AtomPattern(Pattern):
    name: str

    def match(self, node: Node, binding: dict, uf: UnionFind):
        if not isinstance(node, Node):
            return False
        nid = uf.find(node.id)
        if self.name in binding:
            return nid == binding[self.name]
        else:
            binding[self.name] = nid
            return True

    def __repr__(self):
        return self.name

    def __str__(self):
        return self.name


@dataclass
class ConstPattern(Pattern):
    value: Any

    def match(self, node, binding: dict, uf: UnionFind):
        # assuming constants are stored in kwargs with key 'value'
        return self.value == node

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"Const({self.value})"


@dataclass
class WildcardPattern(Pattern):
    def match(self, node, binding: dict, uf: UnionFind):
        return True

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return "_"


@dataclass
class OpPattern(Pattern):
    op: str
    args: list[Pattern]
    kwargs: dict[str, Pattern] = None

    def match(self, node: Node, binding: dict, uf: UnionFind):
        def _match(pattern: list | Pattern, node, binding, uf):
            if isinstance(pattern, (list, tuple)):
                if not isinstance(node, (list, tuple)) or len(node) != len(pattern):
                    return False
                for p, n in zip(pattern, node):
                    if not _match(p, n, binding, uf):
                        return False
            elif isinstance(pattern, Pattern):
                if not pattern.match(node, binding, uf):
                    return False
            return True

        if not isinstance(node, Node):
            return False
        if node.op != self.op:
            return False
        if not _match(self.args, node.args, binding, uf):
            return False
        if self.kwargs:
            for key, value in self.kwargs.items():
                if key not in node.kwargs or node.kwargs[key] != value:
                    return False
        return True

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"{self.op}({', '.join(str(arg) for arg in self.args)})"


class Rule:
    def __init__(self, lhs, rhs):
        self.lhs = lhs
        self.rhs = rhs
        # TODO: add conditions later
        self.conditions = []

    def match(self, f: Node, g: Node, uf: UnionFind):
        # check if we can prove that f matches lhs and g matches rhs
        subst1, subst2 = {}, {}
        if (
            self.lhs.match(f, subst1, uf)
            and self.rhs.match(g, subst2, uf)
            and subst1 == subst2
        ):
            return True
        subst1.clear()
        subst2.clear()
        if self.lhs.match(g, subst1, uf) and self.rhs.match(f, subst2, uf):
            return subst1 == subst2
        return False

    def __str__(self):
        return f"{self.lhs} <-> {self.rhs}"


def build_pattern(node, uf: UnionFind, root_map: dict[int, str]) -> Pattern:
    if isinstance(node, (tuple, list)):
        return node.__class__(
            [
                (
                    build_pattern(n, uf, root_map)
                    if isinstance(n, ExtractedNode)
                    else ConstPattern(n)
                )
                for n in node
            ]
        )
    elif isinstance(node, ExtractedNode):
        nid = uf.find(node.id)
        if nid in root_map:
            return AtomPattern(name=root_map[nid])
        else:
            # TODO: fix this
            if isinstance(node.type, SymbolType):
                return WildcardPattern()
            assert node.op != "input"
            args_pattern = [build_pattern(arg, uf, root_map) for arg in node.args]
            kwargs_patterns = {
                key: build_pattern(value, uf, root_map)
                for key, value in node.kwargs.items()
            }
            return OpPattern(op=node.op, args=args_pattern, kwargs=kwargs_patterns)
    else:
        # we do not care about strings such as "transformer.h.0.attn.attn"
        if isinstance(node, str):
            return WildcardPattern()
        else:
            return ConstPattern(value=node)


def find_bases(node1, node2_ids: set[int], s: set[int], egraph: EGraph) -> bool:
    if isinstance(node1, (tuple, list)):
        results = []
        for a in node1:
            result = find_bases(a, node2_ids, s, egraph)
            results.append(result)
        return all(results)
    elif isinstance(node1, ExtractedNode):
        root = egraph.find(node1.id)
        if root in node2_ids:
            s.add(root)
            return True
        else:
            # TODO: fix this
            if isinstance(node1.type, SymbolType):
                return True
            if node1.op == "input":
                return False
            return find_bases(node1.args, node2_ids, s, egraph) and find_bases(
                list(node1.kwargs.values()), node2_ids, s, egraph
            )
    else:
        return True  # constant, we don't care


def learn_from_match(
    node1: Node, node2: Node, egraph: EGraph, rules: list[Rule]
) -> Rule | None:
    """Learn rules from equivalent nodes to simplify future comparisons."""

    assert egraph.find(node1.id) != egraph.find(node2.id)
    node1, _, node1_ids = extract(node1, egraph)
    node2, _, node2_ids = extract(node2, egraph)
    # build rule from nodes1 and nodes2
    root_set1 = set()
    node1_ids = {egraph.find(nid) for nid in node1_ids}
    node2_ids = {egraph.find(nid) for nid in node2_ids}
    r1 = find_bases(node1, node2_ids, root_set1, egraph)
    r2 = find_bases(node2, node1_ids, set(), egraph)
    if not (r1 and r2):
        return None
    assert len(root_set1) <= 26
    root_map = {rid: chr(ord("a") + i) for i, rid in enumerate(root_set1)}
    pattern1 = build_pattern(node1, egraph, root_map)
    pattern2 = build_pattern(node2, egraph, root_map)
    # TODO: fix this
    if len(str(pattern1)) < len(str(pattern2)):
        return Rule(pattern2, pattern1)
    return Rule(pattern1, pattern2)


if __name__ == "__main__":
    rules = []
    egraph = EGraph()
    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "add", [node_a, node_b], {}, False)
    node_d = Node("d", "add", [node_b, node_a], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    rule = learn_from_match(node_c, node_d, egraph, rules)
    assert rule is not None
    print(rule)

    # mm(a.T, b) = linear(c, d) where a = c, b = d
    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "input", [], {}, False)
    node_d = Node("d", "input", [], {}, False)
    node_e = Node("e", "transpose", [node_a], {}, False)
    node_f = Node("f", "linear", [node_e, node_b], {}, False)
    node_g = Node("g", "matmul", [node_c, node_d], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    egraph.add(node_e, initialize_parent=False)
    egraph.add(node_f, initialize_parent=False)
    egraph.add(node_g, initialize_parent=False)
    egraph.merge(node_a.id, node_c.id)  # a = c
    egraph.merge(node_b.id, node_d.id)  # b = d
    rule = learn_from_match(node_f, node_g, egraph, rules)
    assert rule is not None
    print(rule)

    node_a = Node("a", "input", [], {}, False)
    node_b = Node("b", "input", [], {}, False)
    node_c = Node("c", "input", [], {}, False)
    node_transpose = Node("transpose", "transpose", [node_b], {}, False)
    node_d = Node("d", "torch.addmm", [node_b, node_a, node_c], {}, False)
    node_e = Node("e", "linear", [node_a, node_c, node_transpose], {}, False)
    egraph.add(node_a, initialize_parent=False)
    egraph.add(node_b, initialize_parent=False)
    egraph.add(node_c, initialize_parent=False)
    egraph.add(node_transpose, initialize_parent=False)
    egraph.add(node_d, initialize_parent=False)
    egraph.add(node_e, initialize_parent=False)
    rule = learn_from_match(node_d, node_e, egraph, rules)
    assert rule is not None
    print(rule)
