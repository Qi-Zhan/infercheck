from typing import Callable

import torch

from graph import Node
from dtype import TupleType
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


def add_op_node(op: Relation, node: Node, egraph) -> Node:
    """Add a new node that applies the given op on the given node.
    Consider whether the node already exists in the egraph before adding.
    """
    match op:
        case HF2VLLM(num_heads):
            op_name = _hf2vllm_op_for_node(node)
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
            node = transpose_case(node, axis1, axis2)
        case Padding(axis, pad_width):
            existing = _find_existing_user(
                node,
                "torch.narrow",
                lambda user: _padding_matches(user, node, axis, pad_width),
            )
            if existing:
                return existing
            node = padding_case(node, axis, pad_width)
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
            split_node = Node(
                name=f"split_{node.name}",
                op="torch.chunk",
                args=[node, 2, axis],
                kwargs={},
                is_method=False,
            )
            egraph.add(split_node)
            t = node.type.clone()
            t1, t2 = t.clone(), t.clone()
            split_shape = list(t.shape)
            split_shape[axis] = split_shape[axis] // 2
            t1.shape = tuple(split_shape)
            t2.shape = tuple(split_shape)
            split_node.type = TupleType([t1, t2])
            node = split_node
            # get the first output of the split
            first_output_node = Node(
                name=f"{split_node.name}_0",
                op="__getitem__",
                args=[split_node, 0],
                kwargs={},
                is_method=True,
            )
            first_output_node.type = t1.clone()
            node = first_output_node
        case Reshape(new_shape):
            existing = _find_existing_user(
                node,
                "reshape",
                lambda user: len(user.args) >= 2 and user.args[1] == new_shape,
            )
            if existing:
                return existing
            reshape_node = Node(
                name=f"reshape_{node.name}",
                op="reshape",
                args=[node, new_shape],
                kwargs={},
                is_method=True,
            )
            reshape_node.type = node.type.clone()
            reshape_node.type.shape = new_shape
            node = reshape_node
        case Flatten():
            existing = _find_existing_user(
                node,
                "reshape",
                lambda user: len(user.args) >= 2 and user.args[1] == (-1,),
            )
            if existing:
                return existing
            flatten_node = Node(
                name=f"flatten_{node.name}",
                op="reshape",
                args=[node, (-1,)],
                kwargs={},
                is_method=True,
            )
            flatten_node.type = node.type.clone()
            flatten_node.type.shape = (node.type.size(),)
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
            cast_node = Node(
                name=f"cast_{dtype_name}_{node.name}",
                op="to",
                args=[node, dtype],
                kwargs={},
                is_method=True,
            )
            cast_node.type = node.type.clone()
            cast_node.type.dtype = dtype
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
            rotary_node = Node(
                name=f"rotary_cache_for_{node.name}",
                op="rotary_cos_sin_cache_from_inv",
                args=[node, seq_len, dtype_name],
                kwargs={},
                is_method=False,
            )
            rotary_node.type = node.type.clone()
            rotary_node.type.shape = (seq_len, node.type.shape[0] * 2)
            rotary_node.type.dtype = getattr(torch, dtype_name)
            node = rotary_node
        case _:
            raise NotImplementedError(
                f"Relation kind {op} is not supported in egraph merging."
            )
    return egraph.add(node)


def transpose_case(f_node: Node, axis1: int, axis2: int) -> Node:
    transpose_node = Node(
        name=f"transpose_{f_node.name}",
        op="transpose",
        args=[f_node, axis1, axis2],
        kwargs={},
        is_method=True,
    )
    transpose_node.type = f_node.type.transpose(axis1, axis2)
    return transpose_node


def padding_case(f_node: Node, axis: int, pad_width: int) -> Node:
    f_shape = f_node.type.shape
    dim_idx = axis
    slice_node = Node(
        name=f"slice_for_{f_node.name}",
        op="torch.narrow",
        args=[f_node, dim_idx, 0, f_shape[dim_idx] - pad_width],
        kwargs={},
        is_method=False,
    )
    slice_node.type = f_node.type.clone()
    slice_node.type.shape = (
        f_shape[:dim_idx] + (f_shape[dim_idx] - pad_width,) + f_shape[dim_idx + 1 :]
    )
    return slice_node


def build_hf2vllm_node(
    hf_node: Node,
    num_heads: int,
) -> Node:
    op = _hf2vllm_op_for_node(hf_node)
    convert_node = Node(
        name=f"{op}_for_{hf_node.name}",
        op=op,
        args=[hf_node, num_heads],
        kwargs={},
        is_method=False,
    )
    convert_node.type = hf_node.type.clone()
    convert_node.type.shape = hf_node.type.shape
    return convert_node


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


def _find_existing_user(
    node: Node, target_op: str, predicate: Callable[[Node], bool]
) -> Node | None:
    """Return an existing user of `node` that matches op and predicate, if any."""
    for user in node.users:
        if user.op == target_op and predicate(user):
            return user
    return None


def _padding_matches(user: Node, base_node: Node, axis: int, pad_width: int) -> bool:
    if user.op != "torch.narrow" or len(user.args) < 4:
        return False
    # args: [input, dim, start, length]
    dim_matches = user.args[1] == axis
    start_matches = user.args[2] == 0
    expected_length = base_node.type.shape[axis] - pad_width
    length_matches = user.args[3] == expected_length
    return dim_matches and start_matches and length_matches
