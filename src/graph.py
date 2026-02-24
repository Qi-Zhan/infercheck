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
    def __init__(self, path: str, suffix: str):
        self.path = path
        self.inputs: list[Node] = []
        self.outputs = None
        self.nodes: list[Node] = []
        self.id2node: dict[int, Node] = {}
        self.op2nodes: dict[str, list[Node]] = {}
        self.suffix = suffix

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
        graph = Graph("<union>", suffix="")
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

    def union_parallel(self, other: "Graph"):
        """union + handle all-reduce nodes by pairing their inputs."""
        graph = Graph("<union_parallel>", suffix="")
        # use suffix
        for inputs in self.inputs:
            inputs.name += self.suffix
        for inputs in other.inputs:
            inputs.name += other.suffix
        graph.inputs = self.inputs + other.inputs
        graph.outputs = self.outputs + other.outputs
        left_body = self.nodes[len(self.inputs) :]
        right_body = other.nodes[len(other.inputs) :]
        assert len(left_body) == len(right_body)
        interleaved = [n for pair in zip(left_body, right_body) for n in pair]
        graph.nodes = self.inputs + other.inputs + interleaved
        graph.id2node = self.id2node | other.id2node
        graph.op2nodes = self.op2nodes.copy()
        for op, nodes in other.op2nodes.items():
            if op not in graph.op2nodes:
                graph.op2nodes[op] = []
            graph.op2nodes[op].extend(nodes)

        def is_all_reduce(node: Node) -> bool:
            return "all_reduce" in node.op

        def attach_user(arg, user: Node):
            if user not in arg.users:
                arg.users.append(user)

        left_all = [n for n in self.nodes if is_all_reduce(n)]
        right_all = [n for n in other.nodes if is_all_reduce(n)]
        assert len(left_all) == len(
            right_all
        ), f"Number of all-reduce nodes must match for parallel union, but got {len(left_all)} and {len(right_all)}"
        # Store pairs to be merged in the egraph later
        graph.all_reduce_pairs = []
        for left, right in zip(left_all, right_all):
            assert len(left.args) == len(right.args) == 1
            left_input = left.args[0]
            right_input = right.args[0]
            left.kwargs.clear()
            right.kwargs.clear()
            # Give both all_reduce nodes both inputs
            left.args = [left_input, right_input]
            right.args = [left_input, right_input]
            attach_user(left_input, left)
            attach_user(right_input, left)
            attach_user(left_input, right)
            attach_user(right_input, right)
            # Record pair for egraph merging
            graph.all_reduce_pairs.append((left, right))

        return graph
