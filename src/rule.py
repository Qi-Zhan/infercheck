from graph import Graph, Node
from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Pattern:
    def match(self, node, binding):
        raise NotImplementedError("Subclasses should implement this method.")


@dataclass
class AtomPattern(Pattern):
    name: str

    def match(self, node, binding):
        node_name = node.name
        if self.name in binding:
            return node_name == binding[self.name]
        else:
            binding[self.name] = node_name
            return True


@dataclass
class OpPattern(Pattern):
    op: str
    args: list[Pattern]
    kwargs: dict[str, Any] = None

    def match(self, node, binding):
        if node.op != self.op:
            return False
        if len(node.args) != len(self.args):
            return False
        for arg, pattern in zip(node.args, self.args):
            if not pattern.match(arg, binding):
                return False
        if self.kwargs:
            for key, value in self.kwargs.items():
                if key not in node.kwargs or node.kwargs[key] != value:
                    return False
        return True


class Rule:
    def __init__(self, lhs, rhs):
        self.lhs = lhs
        self.rhs = rhs

    def match(self, f: Node, g: Node):
        # check if we can prove that f matches lhs and g matches rhs
        subst1, subst2 = {}, {}
        if self.lhs.match(f, subst1) and self.rhs.match(g, subst2):
            return subst1 == subst2
        subst1.clear()
        subst2.clear()
        if self.lhs.match(g, subst1) and self.rhs.match(f, subst2):
            return subst1 == subst2
        return False


def extract(f: Node, g: Node) -> Rule:
    # extract the most general rule from two nodes:
    raise NotImplementedError("not implement")


if __name__ == "__main__":
    # Example usage
    pass
