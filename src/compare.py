from graph import Graph, Node
from convert import Converter
from utils import equal, align_values
from uf import UnionFind


import torch
from itertools import zip_longest
import logging, os
import colorlog

handler = colorlog.StreamHandler()
handler.setFormatter(
    colorlog.ColoredFormatter(
        "%(log_color)s[%(levelname)-8s]%(reset)s "
        "%(cyan)s%(filename)s:%(lineno)d%(reset)s "
        "- %(message)s",
    )
)
logger = colorlog.getLogger()
logger.addHandler(handler)
logger.setLevel(logging.__getattribute__(os.getenv("LOGLEVEL", "INFO").upper()))

EXEC_GLOBALS = {
    "torch": torch,
    "device": torch.device,
    "Add": lambda x, y: x + y,
    "Mult": lambda x, y: x * y,
    "Sub": lambda x, y: x - y,
    "NotEq": lambda x, y: x != y,
    "Neg": lambda x: -x,
}


class Environment:
    def __init__(self):
        self.values: dict[int, torch.Tensor] = {}

    def get_or_call(self, i: int, default) -> torch.Tensor:
        if i not in self.values:
            self.values[i] = default()
        return self.values[i]

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.values[i]

    def __setitem__(self, i: int, v: torch.Tensor):
        self.values[i] = v

    def clean_unused(self, gs: list[Graph]):
        raise NotImplementedError("todo!")


def compare(f_path, g_path) -> bool:
    f = Converter.convert(f_path)
    g = Converter.convert(g_path)
    graphs = [f, g]
    # set up environments
    uf = UnionFind(sum(len(g.nodes) for g in graphs))
    env = Environment()

    build_equivalence_on_parameters(uf, env, f, g)

    f_index, g_index = len(f.inputs), len(g.inputs)  # skip inputs
    for nodes in zip_longest(f.nodes[f_index:], g.nodes[g_index:]):
        # fileter out None
        nodes = [n for n in nodes if n is not None]
        result = build_equivalences(nodes, graphs, uf, env)

    return summary(uf, graphs)


def align_nodes(f_node: Node, g_node: Node, uf: UnionFind, env: Environment):
    f_value = env.get_or_call(f_node.id, f_node.type.materialize)
    g_value = env.get_or_call(g_node.id, g_node.type.materialize)
    f_value, g_value = align_values(f_value, g_value)
    env.values[f_node.id] = f_value
    env.values[g_node.id] = g_value
    uf.union(f_node.id, g_node.id)


def transpose_case(f_node: Node, g_node: Node, uf: UnionFind, env: Environment) -> bool:
    """Handle the case where one parameter is transposed compared to the other.

    Args:
        f_node: Node from first graph
        g_node: Node from second graph
        uf: UnionFind structure
        env: Environment containing values

    Returns:
        True if transpose case was handled, False otherwise
    """
    if (
        len(f_node.type.shape) != 2
        or len(g_node.type.shape) != 2
        or f_node.type.transpose().shape != g_node.type.shape
    ):
        return False

    transpose_node = Node(
        name=f"transpose_for_{g_node.name}",
        op="torch.transpose",
        args=[f_node, 0, 1],
        kwargs={},
        is_method=False,
    )
    transpose_node.type = f_node.type.transpose()
    nid = uf.mkset()
    assert nid == transpose_node.id
    align_nodes(transpose_node, g_node, uf, env)
    env.values[f_node.id] = env.values[transpose_node.id].transpose(0, 1)
    return True


def padding_nodes(f_node: Node, g_node: Node, uf: UnionFind, env: Environment):
    """Handle the case where one parameter is padded compared to the other."""
    f_shape = f_node.type.shape
    g_shape = g_node.type.shape

    # Check if shapes differ only in one dimension
    diff_dims = [i for i in range(len(f_shape)) if f_shape[i] != g_shape[i]]

    if len(diff_dims) != 1:
        return False

    dim_idx = diff_dims[0]

    # Check if all other dimensions are the same
    if not all(f_shape[i] == g_shape[i] for i in range(len(f_shape)) if i != dim_idx):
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
        nid = uf.mkset()
        assert nid == slice_node.id
        uf.union(f_node.id, slice_node.id)
        g_value = env.get_or_call(g_node.id, g_node.type.materialize)
        f_value = g_value.narrow(dim_idx, 0, f_shape[dim_idx]).to(f_node.type.dtype)
        env.values[f_node.id] = f_value
        env.values[slice_node.id] = f_value
        env.values[g_node.id] = g_value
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
        nid = uf.mkset()
        assert nid == slice_node.id
        uf.union(g_node.id, slice_node.id)
        f_value = env.get_or_call(f_node.id, f_node.type.materialize)
        g_value = f_value.narrow(dim_idx, 0, g_shape[dim_idx])
        g_value = g_value.to(g_node.type.dtype)
        env.values[slice_node.id] = g_value
        env.values[f_node.id] = f_value
        env.values[g_node.id] = g_value

    return True


def build_equivalence_on_parameters(
    uf: UnionFind, env: Environment, f_graph: Graph, g_graph: Graph
):
    f_names = set(n.name for n in f_graph.inputs)
    g_names = set(n.name for n in g_graph.inputs)
    f_only, g_only = f_names - g_names, g_names - f_names
    if f_only or g_only:
        logging.warning(
            f"Input parameter names do not match, f_only={f_only}, g_only={g_only}"
        )

    for g_node in g_graph.inputs:
        for f_node in f_graph.inputs:
            # consider different type of relation
            if f_node.name == g_node.name:
                # We consider transpose first becasuse we believe shape=[T, T] is more likely transposed
                # TODO: we have to resort to external hints if the assumption above does not hold
                if transpose_case(f_node, g_node, uf, env):
                    pass  # Already handled in the function
                elif f_node.type.shape == g_node.type.shape:
                    align_nodes(f_node, g_node, uf, env)
                elif padding_nodes(f_node, g_node, uf, env):
                    pass  # Already handled in the function
                else:
                    # Different number of dimensions
                    raise ValueError(
                        f"Input parameter shape mismatch: {f_node.type.shape} vs {g_node.type.shape}"
                    )
                break


def find_node(id: int, gs: list[Graph]) -> Node:
    for g in gs:
        for node in g.nodes:
            if node.id == id:
                return node
    raise ValueError(f"Node id {id} not found in any graph")


# determine which graph each node belongs to
def graph_index_of(n: Node, gs: list[Graph]) -> int:
    for i, g in enumerate(gs):
        if n in g.nodes:
            return i
    raise ValueError(f"Node {n.name} not found in any graph")


def build_equivalences(
    nodes: list[Node], gs: list[Graph], uf: UnionFind, env: Environment
):
    """Try to establish equivalence between variables in different graphs.
    We only consider `new` variables created in this step and compare them against all other variables.
    """
    for node in nodes:
        env.values[node.id] = execute(node, env, gs)
    for node in nodes:
        value, nid = env[node.id], node.id
        if "BatchedTensor" in str(value) or not isinstance(value, torch.Tensor):
            continue  # skip batched tensors and only compare tensors for now
        n_root = uf.find(nid)
        for exist_id, exist_value in env.values.items():
            if "BatchedTensor" in str(exist_value) or not isinstance(
                exist_value, torch.Tensor
            ):
                continue  # skip batched tensors for now
            # same node already in the same equivalence class
            if nid == exist_id or uf.find(exist_id) == n_root:
                continue
            if equal(value, exist_value):
                exist_node = find_node(exist_id, gs)
                if graph_index_of(exist_node, gs) != graph_index_of(node, gs):
                    # logging.info(f"{exist_node.name} = {exist_node.src} <-> {node.name} = {node.src}")
                    logging.info(f"{exist_node.name} <-> {node.name}")
                align_nodes(exist_node, node, uf, env)


def execute(node: Node, env: Environment, gs: list[Graph]):
    def get_arg(parameter):
        if isinstance(parameter, Node):
            if parameter.id not in env.values:
                logging.warning(f"materializing {parameter.src} for execution")
                env.values[parameter.id] = parameter.type.materialize()
            return env[parameter.id]
        elif isinstance(parameter, (list, tuple)):
            return parameter.__class__(get_arg(p) for p in parameter)
        elif isinstance(parameter, slice):
            return slice(
                get_arg(parameter.start),
                get_arg(parameter.stop),
                get_arg(parameter.step),
            )
        else:
            return parameter

    assert node.op != "input"
    code = node.src
    assert code is not None
    logging.info(f"execute {node.name} = {code}")
    try:
        args = [get_arg(arg) for arg in node.args]
        kwargs = {k: get_arg(v) for k, v in node.kwargs.items()}
        kwargs.pop("attn_mask", None)
    except KeyError as e:
        logging.error(f"Missing value for node id {e.args[0]} when executing: {code}")
        breakpoint()
    if node.is_method:
        obj = args[0]
        method = getattr(obj, node.op)
        value = method(*args[1:], **kwargs)
    else:
        f = eval(node.op, EXEC_GLOBALS)
        try:
            value = f(*args, **kwargs)
        except Exception as e:
            logging.error(f"Error when executing: {code} -> {e}")
            breakpoint()
    logging.debug("%s", value)
    # if node.op == "torch.ops.vllm.unified_attention_with_output":
    #     print(node.id)
    #     print(args[3])
    # if node.op == "torch._C._nn.scaled_dot_product_attention":
    #     print(value[0].transpose(1, 0))
    #     # breakpoint()
    return value


def summary(uf: UnionFind, graphs: list[Graph]) -> bool:
    flag = True
    logging.info("# SUMMARY")
    # Find all equivalence classes
    classes: dict[int, list[Node]] = {}
    for g in graphs:
        for node in g.nodes:
            leader = uf.find(node.id)
            if leader not in classes:
                classes[leader] = []
            classes[leader].append(node)

    for g in graphs:
        logging.info(f"Graph: {g.path}")
        #
        for output in g.outputs:
            eq_class = classes[uf.find(output.id)]
            # Check if equivalence class has nodes from different graphs
            graphs_in_class = set(graph_index_of(n, graphs) for n in eq_class)

            if len(graphs_in_class) > 1:
                logging.info("Equivalent outputs from different graphs:")
                for n in eq_class:
                    logging.info(f"  {n.name} = {n.src}")
                logging.info("")
            else:
                flag = False
                logging.info("No cross-graph equivalent outputs found for:")
                logging.info(f"  {output.name} = {output.src}")
                logging.info("")
    logging.info("Comparison completed.\n")
    return flag


def find_node_by_name(name: str, gs: list[Graph]) -> Node:
    for g in gs:
        for node in g.nodes:
            if node.name == name:
                return node
    raise ValueError(f"Node name {name} not found in any graph")


if __name__ == "__main__":
    import sys

    f_path = sys.argv[1]
    g_path = sys.argv[2]

    result = compare(f_path, g_path)
    if not result:
        exit(1)
