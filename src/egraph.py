from graph import Node, Graph
from uf import UnionFind
from relation import try_relate, Relation
from infer_input import InputRelation
from utils import special_input_value

from itertools import chain, combinations
import logging

logger = logging.getLogger(__name__)


class EGraph:
    """Specialized egraph for our use"""

    def __init__(self):
        self.G = Graph("<egraph>")
        self.uf = UnionFind(0)
        self.worklist = []
        self.analysis = lambda node, data, G, uf: None
        self.parent = []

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
                special = special_input_value(node.name, node.type)
                data[node.id] = (
                    special if special is not None else node.type.materialize()
                )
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
        for p_node, p_eclass in self.parent[eclass].items():
            new_data = self.analysis(
                self.G.id2node[p_eclass], self.uf.data, self.G, self.uf
            )
            old_data = self.uf.data[p_eclass]
            if not should_relate:
                self.uf.data[p_eclass] = new_data
                self.worklist.append(p_eclass)
            else:
                if (
                    try_relate(new_data, old_data, atol=1e-5, rtol=1e-5)
                    != Relation.Equal
                ):
                    self.uf.data[p_eclass] = new_data
                    self.worklist.append(p_eclass)

    def add(self, node: Node, initialize_parent=True):
        # TODO: assume the node is unique?
        self.G.add_node(node)
        nid = self.uf.mkset()
        if initialize_parent:
            self.parent.append({p.id: self.find(p.id) for p in node.users})
        else:
            self.parent.append({})
        self.uf.data[nid] = self.analysis(node, self.uf.data, self.G, self.uf)
        assert nid == node.id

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
            kind = relation.kind
            if not all(name in left_lookup for name in relation.left):
                continue
            if not all(name in right_lookup for name in relation.right):
                continue
            left_nodes = [left_lookup[name] for name in relation.left]
            right_nodes = [right_lookup[name] for name in relation.right]
            left_remains.difference_update(relation.left)
            right_remains.difference_update(relation.right)
            match kind:
                case Relation.Equal:
                    self.merge(left_nodes[0].id, right_nodes[0].id)
                case Relation.HF2VLLM:
                    self._apply_hf2vllm_relation(
                        hf_node=left_nodes[0],
                        vllm_node=right_nodes[0],
                        relation_info=relation.info,
                    )
                case Relation.VLLM2HF:
                    self._apply_hf2vllm_relation(
                        hf_node=right_nodes[0],
                        vllm_node=left_nodes[0],
                        relation_info=relation.info,
                    )
                case Relation.Transpose:
                    assert self.transpose_case(left_nodes[0], right_nodes[0])
                case Relation.Padding:
                    assert self.padding_nodes(left_nodes[0], right_nodes[0])
                case Relation.Merge:
                    axis = relation.info.get("axis", 0)
                    right_node = right_nodes[0]
                    concat_node = Node(
                        name=f"concat_for_{right_node.name}",
                        op="torch.cat",
                        args=list(left_nodes),
                        kwargs={"dim": axis},
                        is_method=False,
                    )
                    concat_node.type = right_node.type
                    self.add(concat_node)
                    self.uf.data[right_node.id] = self.uf.data[concat_node.id]
                    self.merge(concat_node.id, right_node.id)
                case _:
                    raise NotImplementedError(
                        f"Relation kind {kind} is not supported in egraph merging."
                    )
        if len(left_remains) != 0 or len(right_remains) != 0:
            logger.warning(
                f"Some input relations could not be applied. Left remains: {left_remains}, Right remains: {right_remains}"
            )

    def transpose_case(self, f_node: Node, g_node: Node) -> bool:
        """Handle the case where one parameter is transposed compared to the other.

        Args:
            f_node: Node from first graph
            g_node: Node from second graph

        Returns:
            True if transpose case was handled, False otherwise
        """
        assert (
            len(f_node.type.shape) == len(g_node.type.shape) == 2
            and f_node.type.shape == g_node.type.transpose().shape
        )

        transpose_node = Node(
            name=f"transpose_for_{g_node.name}",
            op="torch.transpose",
            args=[f_node, 0, 1],
            kwargs={},
            is_method=False,
        )
        transpose_node.type = f_node.type.transpose()
        self.add(transpose_node)
        # TODO: hack to make sure
        self.uf.data[g_node.id] = self.uf.data[transpose_node.id]
        self.merge(transpose_node.id, g_node.id)
        return True

    def padding_nodes(self, f_node: Node, g_node: Node):
        """Handle the case where one parameter is padded compared to the other."""
        f_shape = f_node.type.shape
        g_shape = g_node.type.shape

        # Check if shapes differ only in one dimension
        diff_dims = [i for i in range(len(f_shape)) if f_shape[i] != g_shape[i]]

        if len(diff_dims) != 1:
            return False

        dim_idx = diff_dims[0]

        # Check if all other dimensions are the same
        if not all(
            f_shape[i] == g_shape[i] for i in range(len(f_shape)) if i != dim_idx
        ):
            return False

        # This is a padding case - determine which one is padded
        if f_shape[dim_idx] < g_shape[dim_idx]:
            # g is padded, slice g to match f
            slice_node = Node(
                name=f"slice_for_{f_node.name}",
                op="torch.narrow",
                args=[g_node, dim_idx, 0, f_shape[dim_idx]],
                kwargs={},
                is_method=False,
            )
            slice_node.type = f_node.type
            self.add(slice_node)
            self.merge(slice_node.id, f_node.id)
            # TODO: hack to make sure data
            self.uf.data[f_node.id] = self.uf.data[slice_node.id]
        elif f_shape[dim_idx] > g_shape[dim_idx]:
            # f is padded, slice f to match g
            slice_node = Node(
                name=f"slice_for_{g_node.name}",
                op="torch.narrow",
                args=[f_node, dim_idx, 0, g_shape[dim_idx]],
                kwargs={},
                is_method=False,
            )
            slice_node.type = g_node.type
            self.add(slice_node)
            self.merge(slice_node.id, g_node.id)
            self.uf.data[g_node.id] = self.uf.data[slice_node.id]
        return True

    def _apply_hf2vllm_relation(
        self,
        *,
        hf_node: Node,
        vllm_node: Node,
        relation_info: dict,
    ) -> None:
        num_heads = int(relation_info["num_heads"])
        convert_node = self._build_hf2vllm_node(hf_node, vllm_node, num_heads)
        self.uf.data[vllm_node.id] = self.uf.data[convert_node.id]
        self.merge(convert_node.id, vllm_node.id)

    def _build_hf2vllm_node(
        self,
        hf_node: Node,
        target_node: Node,
        num_heads: int,
    ) -> Node:
        op = self._hf2vllm_op_for_node(hf_node)
        convert_node = Node(
            name=f"{op}_for_{hf_node.name}",
            op=op,
            args=[hf_node, num_heads],
            kwargs={},
            is_method=False,
        )
        convert_node.type = target_node.type
        self.add(convert_node)
        return convert_node

    @staticmethod
    def _hf2vllm_op_for_node(node: Node) -> str:
        dtype = getattr(node, "type", None)
        shape = getattr(dtype, "shape", None)
        if shape is None:
            raise ValueError(f"Node {node.name} is missing shape information")
        rank = len(shape)
        if rank == 2:
            return "hf_to_vllm_qkv"
        if rank == 1:
            return "hf_to_vllm_qkv_bias"
        raise ValueError(
            f"Unsupported tensor rank {rank} for HF/VLLM conversion on node {node.name}"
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

        a_node = self.G.id2node[a]
        b_node = self.G.id2node[b]
        if a_node.op != b_node.op:
            return False
        if not congruence_list(a_node.args, b_node.args):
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
