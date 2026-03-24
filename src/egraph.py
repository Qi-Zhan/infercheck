from graph import Node, Graph
from uf import UnionFind
from relation import equal, Concat, Reshape
from dtype import TensorType
from infer_input import InputRelation
from utils import special_input_value
from add_node import RelationApplicationError, add_op_node

from itertools import chain, combinations
import logging
logger = logging.getLogger(__name__)


class EGraph:
    """Specialized egraph for our use"""

    def __init__(self):
        self.G = Graph("<egraph>", suffix="")
        self.uf = UnionFind(0)
        self.worklist = []
        self.analysis = lambda node, data, G, uf: None
        self.parent = []
        self.data_equal_atol = 1e-2
        self.data_equal_rtol = 1e-5

    @classmethod
    def from_graphs(cls, f: Graph, g: Graph, analysis):
        obj = cls()
        obj.G = f.union(g)
        obj.worklist = []

        n = len(obj.G.nodes)
        obj.uf = UnionFind(n)

        obj.analysis = analysis
        obj.parent = [dict() for _ in range(n)]

        obj.initialize_parents()
        obj.initialize_eclass_data()
        return obj

    def initialize_parents(self):
        for node in self.G.nodes:
            index = node.id
            self.parent[index] = {p.id: self.find(p.id) for p in node.users}

    def initialize_eclass_data(self):
        uf = self.uf
        G = self.G
        data = uf.data
        for node in G.nodes:
            if node.op == "input":
                type_obj = node.type.clone() if hasattr(node.type, "clone") else node.type
                special = special_input_value(node.name, type_obj)
                value = special if special is not None else type_obj.materialize()
                data[node.id] = value
            else:
                data[node.id] = self.analysis(node, uf.data, G, uf)

    def merge(self, eclass1, eclass2):
        # eclass-data and parents update is resolved in uf union
        root = self.uf.union(eclass1, eclass2, self.parent)
        self.worklist.append(root)
        return root

    def nodes_in_eclass(self, eclass_id: int) -> list[Node]:
        """Return all concrete nodes that belong to the given eclass."""
        root = self.find(eclass_id)
        members = self.uf.comp[root]
        return [self.G.id2node[nid] for nid in members]

    def find(self, eclass):
        return self.uf.find(eclass)

    def rebuild(self):
        while len(self.worklist) > 0:
            worklist = self.worklist
            self.worklist = []
            todo = {self.find(eclass) for eclass in worklist}
            for eclass in todo:
                self.repair(eclass)

    def rebuild_all(self):
        for eclass in range(len(self.uf.parent)):
            root = self.find(eclass)
            if root == eclass:
                self.repair(eclass, should_relate=False)
        while len(self.worklist) > 0:
            worklist = self.worklist
            self.worklist = []
            todo = {self.find(eclass) for eclass in worklist}
            for eclass in todo:
                self.repair(eclass, should_relate=False)
        self.worklist.clear()

    def repair(self, eclass, should_relate=True):
        # two things to do:
        # 1. maintain congruence closure for parents
        parents = self.parent[eclass].copy()
        new_parents = {}
        for p_node, p_eclass in parents.items():
            unique = True
            merge_root = []
            for n_node, n_eclass in new_parents.items():
                if self.congruence(p_node, n_node):
                    self.merge(p_eclass, n_eclass)
                    merge_root.append(n_node)
                    unique = False
            if unique:
                new_parents[p_node] = self.find(p_eclass)
            else:
                [new_parents.pop(mr) for mr in merge_root]
                new_parents[p_node] = self.find(p_eclass)
        self.parent[eclass] = new_parents
        # 2. update eclass data
        parent_recompute_nodes = {}
        for p_node, p_eclass in self.parent[eclass].items():
            chosen = parent_recompute_nodes.get(p_eclass)
            if chosen is None or p_node < chosen:
                parent_recompute_nodes[p_eclass] = p_node
        for p_eclass, p_node in parent_recompute_nodes.items():
            new_data = self.analysis(
                self.G.id2node[p_node], self.uf.data, self.G, self.uf
            )
            old_data = self.uf.data[p_eclass]
            if not should_relate:
                if not equal(
                    new_data,
                    old_data,
                    atol=self.data_equal_atol,
                    rtol=self.data_equal_rtol,
                ):
                    self.uf.data[p_eclass] = new_data
                    self.worklist.append(p_eclass)
            else:
                flag = equal(
                    new_data,
                    old_data,
                    atol=self.data_equal_atol,
                    rtol=self.data_equal_rtol,
                )
                if not flag:
                    self.uf.data[p_eclass] = new_data
                    self.worklist.append(p_eclass)

    def add(self, node: Node, initialize_parent=True):
        expected_nid = len(self.uf.parent)
        assert node.id == expected_nid
        value = self.analysis(node, self.uf.data, self.G, self.uf)
        self.G.add_node(node)
        nid = self.uf.mkset()
        if initialize_parent:
            self.parent.append({p.id: self.find(p.id) for p in node.users})
        else:
            self.parent.append({})
        self.uf.data[nid] = value
        assert nid == node.id
        return node

    def build_equivalence_on_parameters(
        self,
        left_graph: Graph,
        right_graph: Graph,
        input_relations: list[InputRelation],
    ):
        left_lookup = {n.name: n for n in left_graph.inputs}
        right_lookup = {n.name: n for n in right_graph.inputs}

        left_remains = set(left_lookup.keys())
        right_remains = set(right_lookup.keys())
        for relation in input_relations:
            ops = relation.kind
            if not all(name in left_lookup for name in relation.left):
                continue
            if not all(name in right_lookup for name in relation.right):
                continue
            left_nodes = [left_lookup[name] for name in relation.left]
            right_nodes = [right_lookup[name] for name in relation.right]
            def concat_nodes(nodes: list[Node], axis: int, name: str) -> Node:
                concat_node = Node(
                    name=name,
                    op="torch.cat",
                    args=[nodes, axis],
                    kwargs={},
                    is_method=False,
                )
                base_type = nodes[0].type.clone()
                assert isinstance(base_type, TensorType)
                shape = list(base_type.shape)
                shape[axis] = sum(n.type.shape[axis] for n in nodes)
                base_type.shape = tuple(shape)
                concat_node.type = base_type
                return self.add(concat_node)

            try:
                if len(left_nodes) == 1 and len(right_nodes) == 1:
                    left_node = left_nodes[0]
                    right_node = right_nodes[0]
                    if relation.reverse:
                        left_node, right_node = right_node, left_node
                    for op in ops:
                        left_node = add_op_node(op, left_node, self)
                    # hack to make sure data is consistent after adding ops
                    self.uf.data[self.find(right_node.id)] = self.uf.data[
                        self.find(left_node.id)
                    ]
                    self.merge(left_node.id, right_node.id)
                elif len(left_nodes) == 1:
                    left_node = left_nodes[0]
                    # one-to-many: apply ops on the right nodes and merge into left
                    assert relation.reverse is True

                    current: Node | list[Node] = right_nodes
                    for op in ops:
                        if isinstance(op, Concat):
                            assert isinstance(current, list)
                            current = concat_nodes(
                                current,
                                op.axis,
                                f"concat_{op.axis}_for_{left_node.name}",
                            )
                        else:
                            if isinstance(current, list):
                                current = [add_op_node(op, n, self) for n in current]
                            else:
                                current = add_op_node(op, current, self)

                    if isinstance(current, list):
                        assert len(current) == 1
                        current = current[0]
                    self.uf.data[self.find(left_node.id)] = self.uf.data[
                        self.find(current.id)
                    ]
                    self.merge(current.id, left_node.id)
                elif len(right_nodes) == 1:
                    right_node = right_nodes[0]
                    current: Node | list[Node] = left_nodes
                    for op in ops:
                        if isinstance(op, Concat):
                            assert isinstance(current, list)
                            current = concat_nodes(
                                current,
                                op.axis,
                                f"concat_{op.axis}_for_{right_node.name}",
                            )
                        else:
                            if isinstance(current, list):
                                assert len(current) == 1
                                current = current[0]
                            current = add_op_node(op, current, self)

                    if isinstance(current, list):
                        assert len(current) == 1
                        current = current[0]
                    self.uf.data[self.find(right_node.id)] = self.uf.data[
                        self.find(current.id)
                    ]
                    self.merge(current.id, right_node.id)
                else:
                    raise NotImplementedError(
                        "Only support one-to-one, one-to-many, or many-to-one input relation"
                    )
            except RelationApplicationError as e:
                logger.debug("Skipping input relation %s because %s", relation, e)
                continue
            left_remains.difference_update(relation.left)
            right_remains.difference_update(relation.right)

        if len(left_remains) != 0 or len(right_remains) != 0:
            logger.debug(
                "Some input relations could not be applied. Left remains: %s, Right remains: %s",
                left_remains,
                right_remains,
            )

    def congruence(self, a, b) -> bool:
        def congruence_list(a_list, b_list) -> bool:
            if len(a_list) != len(b_list):
                return False
            for a_item, b_item in zip(a_list, b_list):
                if isinstance(a_item, Node) and isinstance(b_item, Node):
                    if self.find(a_item.id) != self.find(b_item.id):
                        return False
                elif isinstance(a_item, (list, tuple)) and isinstance(
                    b_item, (list, tuple)
                ):
                    if not congruence_list(a_item, b_item):
                        return False
                else:
                    try:
                        if a_item != b_item:
                            return False
                    except:
                        return False
            return True

        def congruence_arg(a_arg, b_arg) -> bool:
            if isinstance(a_arg, Node) and isinstance(b_arg, Node):
                return self.find(a_arg.id) == self.find(b_arg.id)
            if isinstance(a_arg, (list, tuple)) and isinstance(b_arg, (list, tuple)):
                return congruence_list(a_arg, b_arg)
            try:
                return a_arg == b_arg
            except Exception:
                return False

        a_node = self.G.id2node[a]
        b_node = self.G.id2node[b]
        if a_node.op != b_node.op:
            return False
        if (
            a_node.op in {"Add", "Mult"}
            and len(a_node.args) == len(b_node.args) == 2
            and not a_node.kwargs
            and not b_node.kwargs
        ):
            direct = (
                congruence_arg(a_node.args[0], b_node.args[0])
                and congruence_arg(a_node.args[1], b_node.args[1])
            )
            swapped = (
                congruence_arg(a_node.args[0], b_node.args[1])
                and congruence_arg(a_node.args[1], b_node.args[0])
            )
            if not (direct or swapped):
                return False
        elif not congruence_list(a_node.args, b_node.args):
            return False
        if set(a_node.kwargs.keys()) != set(b_node.kwargs.keys()):
            return False
        a_kwargs = [a_node.kwargs[k] for k in sorted(a_node.kwargs.keys())]
        b_kwargs = [b_node.kwargs[k] for k in sorted(b_node.kwargs.keys())]
        if not congruence_list(a_kwargs, b_kwargs):
            return False
        logger.info(f"By Congruence: {a_node.name} <-> {b_node.name}")
        return True

    def _append_arg_nodes(self, nodes: list[Node], arg):
        if isinstance(arg, Node):
            nodes.append(arg)
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                self._append_arg_nodes(nodes, item)

    def _check_equal(self, l1: list[Node], l2: list[Node]) -> bool:
        return set(self.find(n.id) for n in l1) == set(self.find(n.id) for n in l2)

    def debug_node(self, node: Node, depth: int, level: int = 0):
        """Print node info with indentation up to the given depth."""

        def _iter_child_nodes(arg):
            if isinstance(arg, Node):
                yield arg
            elif isinstance(arg, (list, tuple)):
                for item in arg:
                    yield from _iter_child_nodes(item)
            elif isinstance(arg, dict):
                for item in arg.values():
                    yield from _iter_child_nodes(item)

        indent = "  " * level
        root_id = self.find(node.id)
        print(f"{indent}- {node.name}: {node.id} -> {root_id}")

        if depth < 0:
            return

        children = []
        children.extend(_iter_child_nodes(node.args))
        children.extend(_iter_child_nodes(list(node.kwargs.values())))

        for child in children:
            self.debug_node(child, depth - 1, level + 1)


def powerset(s):
    "powerset([1,2,3]) --> (), (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    return chain.from_iterable(combinations(s, r) for r in range(0, len(s) + 1))
