from typing import Any


class Node:
    count = 0

    def _set_user(self, args: list):
        for arg in args:
            if isinstance(arg, Node):
                arg.users.append(self)
            elif isinstance(arg, list):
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

    def add_node(self, node: Node):
        self.nodes.append(node)
        if node.op == "input":
            self.inputs.append(node)

    def print_graph(self):
        for node in self.nodes:
            if node in self.inputs:
                print(f"Input: {node}")
            else:
                print(f"{node}")

    def list(self) -> list[Node]:
        """Return nodes in topological order (Kahn's algorithm).

        Traverses node arguments to compute indegrees and uses the
        per-Node `users` lists to decrement indegrees. Raises if the
        graph contains a cycle or unresolved dependency.
        """
        from collections import deque

        # helper to collect dependency nodes from nested args
        def _collect_deps(arg):
            deps = []
            if isinstance(arg, Node):
                deps.append(arg)
            elif isinstance(arg, list):
                for a in arg:
                    deps.extend(_collect_deps(a))
            return deps

        # initial indegree count: number of Node-type arguments
        indegree: dict[int, int] = {n.id: 0 for n in self.nodes.values()}
        for n in self.nodes.values():
            deps = []
            for a in n.args:
                deps.extend(_collect_deps(a))
            indegree[n.id] = len(deps)

        q = deque([n for n in self.nodes.values() if indegree[n.id] == 0])
        ordered: list[Node] = []

        while q:
            n = q.popleft()
            ordered.append(n)
            # for each user of n, decrement indegree by the number of times
            # n appears in the user's args (handles repeated occurrences / lists)
            for u in n.users:

                def _count_in_args(arg):
                    c = 0
                    if isinstance(arg, Node):
                        return 1 if arg is n else 0
                    elif isinstance(arg, list):
                        for x in arg:
                            c += _count_in_args(x)
                    return c

                cnt = sum(_count_in_args(a) for a in u.args)
                if cnt:
                    indegree[u.id] -= cnt
                    if indegree[u.id] == 0:
                        q.append(u)

        if len(ordered) != len(self.nodes):
            raise RuntimeError(
                "Graph has cycles or unresolved dependencies; topological sort failed"
            )

        return ordered
