from typing import Any


class Node:
    count = 0

    def _set_user(self, args: list | tuple):
        for arg in args:
            if isinstance(arg, Node):
                arg.users.append(self)
            elif isinstance(arg, (list, tuple)):
                self._set_user(arg)

    def __init__(
        self,
        name: str,
        op: str,
        args: list,
        kwargs: dict[str, Any],
        is_method: bool,
        src: str = None,
    ):
        self.id = Node.count
        Node.count += 1
        self.name = name
        self.op = op
        self.args = args
        self.kwargs = kwargs
        self.type = None
        self.users = []
        self.is_method = is_method
        self._set_user(args)
        self._set_user(kwargs.values())
        self.src = src

    def __str__(self):
        assert isinstance(self.name, str)
        if self.type is not None:
            return f"Node(name={self.name}, op={self.op}, args={[arg for arg in self.args]}, kwargs={{{', '.join(f'{k}: {v}' for k, v in self.kwargs.items())}}})"
        else:
            return f"Node: {self.type}(name={self.name}, op={self.op}, args={[arg for arg in self.args]}, kwargs={{{', '.join(f'{k}: {v}' for k, v in self.kwargs.items())}}})"


class Graph:
    def __init__(self, path: str):
        self.path = path
        self.inputs: list[Node] = []
        self.outputs = None
        self.nodes: list[Node] = []
        self.id2node: dict[int, Node] = {}
        self.op2nodes: dict[str, list[Node]] = {}

    def add_node(self, node: Node):
        self.nodes.append(node)
        self.id2node[node.id] = node
        if node.op == "input":
            self.inputs.append(node)
        if node.op not in self.op2nodes:
            self.op2nodes[node.op] = []
        self.op2nodes[node.op].append(node)

    def print_graph(self):
        for node in self.nodes:
            if node in self.inputs:
                print(f"Input: {node}")
            else:
                print(f"{node}")

    def union(self, other: "Graph"):
        graph = Graph("<union>")
        graph.inputs = self.inputs + other.inputs
        graph.outputs = self.outputs + other.outputs
        graph.nodes = (
            self.inputs
            + other.inputs
            + self.nodes[len(self.inputs) :]
            + other.nodes[len(other.inputs) :]
        )
        graph.id2node = self.id2node | other.id2node
        graph.op2nodes = self.op2nodes.copy()
        for op, nodes in other.op2nodes.items():
            if op not in graph.op2nodes:
                graph.op2nodes[op] = []
            graph.op2nodes[op].extend(nodes)
        return graph
