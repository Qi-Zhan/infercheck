from typing import Callable

import torch

from graph import Node
from dtype import DType, TensorType, TupleType
from relation import (
    Relation,
    HF2VLLM,
    Transpose,
    Padding,
    Split,
    Flatten,
    Cast,
    Reshape,
    RotaryInvToCosSin,
)


class RelationApplicationError(RuntimeError):
    """Raised when a synthesized relation cannot be replayed on a graph node."""


def add_op_node(op: Relation, node: Node, egraph) -> Node:
    """Add a new node that applies the given op on the given node.
    Consider whether the node already exists in the egraph before adding.
    """
    match op:
        case HF2VLLM(num_heads):
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            op_name = _hf2vllm_op_for_node(node, egraph=egraph)
            existing = _find_existing_user(
                node,
                op_name,
                lambda user: len(user.args) >= 2 and user.args[1] == num_heads,
            )
            if existing:
                return existing
            node = build_hf2vllm_node(
                hf_node=node,
                num_heads=num_heads,
                op_name=op_name,
                result_type=DType.infer(runtime_result),
            )
        case Transpose(axis1, axis2):
            existing = _find_existing_user(
                node,
                "transpose",
                lambda user: len(user.args) >= 3
                and user.args[1] == axis1
                and user.args[2] == axis2,
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            node = transpose_case(node, axis1, axis2, runtime_result)
        case Padding(axis, pad_width):
            existing = _find_existing_user(
                node,
                "torch.narrow",
                lambda user: _padding_matches(user, node, axis, pad_width),
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            node = padding_case(node, axis, pad_width, DType.infer(runtime_result))
        case Split(axis):
            existing = _find_existing_user(
                node,
                "torch.chunk",
                lambda user: len(user.args) >= 3
                and user.args[1] == 2
                and user.args[2] == axis,
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            result_type = DType.infer(runtime_result)
            split_node = Node(
                name=f"split_{node.name}",
                op="torch.chunk",
                args=[node, 2, axis],
                kwargs={},
                is_method=False,
            )
            egraph.add(split_node)
            split_node.type = TupleType([result_type.clone(), result_type.clone()])
            node = split_node
            # get the first output of the split
            first_output_node = Node(
                name=f"{split_node.name}_0",
                op="__getitem__",
                args=[split_node, 0],
                kwargs={},
                is_method=True,
            )
            first_output_node.type = result_type.clone()
            node = first_output_node
        case Reshape(new_shape):
            existing = _find_existing_user(
                node,
                "reshape",
                lambda user: len(user.args) >= 2 and user.args[1] == new_shape,
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            reshape_node = Node(
                name=f"reshape_{node.name}",
                op="reshape",
                args=[node, new_shape],
                kwargs={},
                is_method=True,
            )
            reshape_node.type = DType.infer(runtime_result)
            node = reshape_node
        case Flatten():
            existing = _find_existing_user(
                node,
                "reshape",
                lambda user: len(user.args) >= 2 and user.args[1] == (-1,),
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            flatten_node = Node(
                name=f"flatten_{node.name}",
                op="reshape",
                args=[node, (-1,)],
                kwargs={},
                is_method=True,
            )
            flatten_node.type = DType.infer(runtime_result)
            node = flatten_node
        case Cast(dtype_name):
            dtype = getattr(torch, dtype_name)
            existing = _find_existing_user(
                node,
                "to",
                lambda user: len(user.args) >= 2 and user.args[1] == dtype,
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            cast_node = Node(
                name=f"cast_{dtype_name}_{node.name}",
                op="to",
                args=[node, dtype],
                kwargs={},
                is_method=True,
            )
            cast_node.type = DType.infer(runtime_result)
            node = cast_node
        case RotaryInvToCosSin(seq_len, dtype_name):
            existing = _find_existing_user(
                node,
                "rotary_cos_sin_cache_from_inv",
                lambda user: len(user.args) >= 3
                and user.args[1] == seq_len
                and user.args[2] == dtype_name,
            )
            if existing:
                return existing
            runtime_result = _apply_relation_to_current_value(op, node, egraph)
            rotary_node = Node(
                name=f"rotary_cache_for_{node.name}",
                op="rotary_cos_sin_cache_from_inv",
                args=[node, seq_len, dtype_name],
                kwargs={},
                is_method=False,
            )
            rotary_node.type = DType.infer(runtime_result)
            node = rotary_node
        case _:
            raise NotImplementedError(
                f"Relation kind {op} is not supported in egraph merging."
            )
    return egraph.add(node)


def transpose_case(
    f_node: Node, axis1: int, axis2: int, runtime_result: torch.Tensor
) -> Node:
    transpose_node = Node(
        name=f"transpose_{f_node.name}",
        op="transpose",
        args=[f_node, axis1, axis2],
        kwargs={},
        is_method=True,
    )
    try:
        transpose_node.type = f_node.type.transpose(axis1, axis2)
    except (AttributeError, IndexError):
        transpose_node.type = DType.infer(runtime_result)
    return transpose_node


def padding_case(f_node: Node, axis: int, pad_width: int, result_type: DType) -> Node:
    slice_node = Node(
        name=f"slice_for_{f_node.name}",
        op="torch.narrow",
        args=[f_node, axis, 0, result_type.shape[axis]],
        kwargs={},
        is_method=False,
    )
    slice_node.type = result_type
    return slice_node


def build_hf2vllm_node(
    hf_node: Node,
    num_heads: int,
    op_name: str,
    result_type: DType,
) -> Node:
    convert_node = Node(
        name=f"{op_name}_for_{hf_node.name}",
        op=op_name,
        args=[hf_node, num_heads],
        kwargs={},
        is_method=False,
    )
    convert_node.type = result_type
    return convert_node


def _hf2vllm_op_for_node(node: Node, egraph=None) -> str:
    if egraph is not None:
        runtime_value = _resolve_current_value_for_relation(node, egraph)
        rank = getattr(runtime_value, "ndim", None)
        if rank == 2:
            return "hf_to_vllm_qkv"
        if rank == 1:
            return "hf_to_vllm_qkv_bias"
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


def _find_existing_user(
    node: Node, target_op: str, predicate: Callable[[Node], bool]
) -> Node | None:
    """Return an existing user of `node` that matches op and predicate, if any."""
    for user in node.users:
        if user.op == target_op and predicate(user):
            return user
    return None


def _apply_relation_to_current_value(op: Relation, node: Node, egraph):
    runtime_value = _resolve_current_value_for_relation(node, egraph)
    try:
        return op.apply(runtime_value)
    except Exception as e:
        raise RelationApplicationError(
            f"Cannot apply relation {op} to node {node.name}"
        ) from e


def _resolve_current_value_for_relation(node: Node, egraph):
    value = egraph.uf.data[egraph.find(node.id)]
    if isinstance(value, torch.Tensor):
        node_type = getattr(node, "type", None)
        if isinstance(node_type, TensorType):
            target_numel = 1
            for dim in node_type.shape:
                target_numel *= dim
            if value.numel() == target_numel:
                try:
                    value = value.to(node_type.dtype).reshape(node_type.shape)
                except Exception as e:
                    raise RelationApplicationError(
                        f"Cannot materialize node {node.name} to declared type {node_type.shape}"
                    ) from e
    return value


def _padding_matches(user: Node, base_node: Node, axis: int, pad_width: int) -> bool:
    if user.op != "torch.narrow" or len(user.args) < 4:
        return False
    # args: [input, dim, start, length]
    dim_matches = user.args[1] == axis
    start_matches = user.args[2] == 0
    expected_length = base_node.type.shape[axis] - pad_width
    length_matches = user.args[3] == expected_length
    return dim_matches and start_matches and length_matches
