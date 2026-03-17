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

    def rebuild_op_index(self):
        self.op2nodes = {}
        for node in self.nodes:
            if node.op not in self.op2nodes:
                self.op2nodes[node.op] = []
            self.op2nodes[node.op].append(node)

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

        def is_collective(node: Node) -> bool:
            return "all_reduce" in node.op or "all_gather" in node.op

        def collective_kind(node: Node) -> str:
            if "all_reduce" in node.op:
                return "all_reduce"
            if "all_gather" in node.op:
                return "all_gather"
            raise ValueError(f"Unsupported collective node: {node.op}")

        def attach_user(arg, user: Node):
            if user not in arg.users:
                arg.users.append(user)

        left_all = [n for n in self.nodes if is_collective(n)]
        right_all = [n for n in other.nodes if is_collective(n)]
        assert len(left_all) == len(
            right_all
        ), f"Number of collective nodes must match for parallel union, but got {len(left_all)} and {len(right_all)}"
        # Store all_reduce pairs to be merged in the egraph later.
        graph.all_reduce_pairs = []
        for left, right in zip(left_all, right_all):
            assert (
                collective_kind(left) == collective_kind(right)
            ), f"Mismatched collectives: {left.op} vs {right.op}"
            kind = collective_kind(left)
            if kind == "all_reduce":
                assert len(left.args) == len(right.args) == 1
                left_input = left.args[0]
                right_input = right.args[0]
                left.kwargs.clear()
                right.kwargs.clear()
                left.args = [left_input, right_input]
                right.args = [left_input, right_input]
                attach_user(left_input, left)
                attach_user(right_input, left)
                attach_user(left_input, right)
                attach_user(right_input, right)
                graph.all_reduce_pairs.append((left, right))
                continue

            # all_gather keeps its dim/world_size metadata but now sees both
            # rank-local inputs so execution can materialize the gathered tensor.
            assert len(left.args) == len(right.args) >= 3
            left_input = left.args[0]
            right_input = right.args[0]
            shared_meta = left.args[1:]
            assert shared_meta == right.args[1:], (
                f"all_gather metadata must match, got {left.args[1:]} vs"
                f" {right.args[1:]}"
            )
            left.args = [left_input, right_input, *shared_meta]
            right.args = [left_input, right_input, *shared_meta]
            attach_user(left_input, left)
            attach_user(right_input, left)
            attach_user(left_input, right)
            attach_user(right_input, right)

        return graph
