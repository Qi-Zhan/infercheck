import enum
import math
from typing import Any, Optional

import torch
from utils import hf_to_vllm_qkv, hf_to_vllm_qkv_bias


class Relation(enum.Enum):
    Equal = 0
    Reshape = 1
    Transpose = 2
    UnRelated = 3
    HF2VLLM = 4
    VLLM2HF = 5
    Merge = 6
    Padding = 7


def _divisors(value: int) -> list[int]:
    if value <= 0:
        return []
    small: list[int] = []
    large: list[int] = []
    i = 1
    while i * i <= value:
        if value % i == 0:
            small.append(i)
            if i != value // i:
                large.append(value // i)
        i += 1
    return small + large[::-1]


def _iter_head_candidates(hidden_dim: int, preferred: int | None = None) -> list[int]:
    candidates = []
    if preferred is not None and preferred > 0:
        candidates.append(preferred)
    for divisor in _divisors(hidden_dim):
        if divisor not in candidates:
            candidates.append(divisor)
    return candidates


def _is_simple_matrix_transpose(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> bool:
    """Check whether swapping the last two dims of tensor_a matches tensor_b."""
    if tensor_a.ndim < 2 or tensor_b.ndim < 2:
        return False
    if tensor_a.shape[:-2] != tensor_b.shape[:-2]:
        return False
    if (
        tensor_a.shape[-2] != tensor_b.shape[-1]
        or tensor_a.shape[-1] != tensor_b.shape[-2]
    ):
        return False
    return torch.allclose(
        tensor_a.transpose(-2, -1),
        tensor_b,
        atol=atol,
        rtol=rtol,
    )


def _is_padding_relation(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> bool:
    """Check whether one tensor equals the other plus zero padding along one dim."""
    if tensor_a.ndim == 0 or tensor_b.ndim == 0:
        return False
    if tensor_a.ndim != tensor_b.ndim:
        return False
    dims = tensor_a.ndim
    sa = tensor_a.shape
    sb = tensor_b.shape
    diff_dims = [i for i in range(dims) if sa[i] != sb[i]]
    if len(diff_dims) != 1:
        return False
    dim = diff_dims[0]
    # ensure all other dims match exactly
    if any(sa[i] != sb[i] for i in range(dims) if i != dim):
        return False
    # determine which tensor is padded (the larger one along the differing dim)
    if sa[dim] == sb[dim]:
        return False
    if sa[dim] < sb[dim]:
        smaller, larger = tensor_a, tensor_b
    else:
        smaller, larger = tensor_b, tensor_a
    smaller_len = smaller.shape[dim]
    larger_len = larger.shape[dim]
    pad = larger_len - smaller_len
    if pad <= 0:
        return False
    prefix = larger.narrow(dim, 0, smaller_len)
    if not torch.allclose(prefix, smaller, atol=atol, rtol=rtol):
        return False
    padding_slice = larger.narrow(dim, smaller_len, pad)
    if not torch.allclose(
        padding_slice, torch.zeros_like(padding_slice), atol=atol, rtol=rtol
    ):
        return False
    return True


def is_hf2vllm(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    num_heads: int | None = 64,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Optional[int]:
    if not (isinstance(tensor_a, torch.Tensor) and isinstance(tensor_b, torch.Tensor)):
        return None
    if tensor_a.shape != tensor_b.shape:
        return None
    if tensor_a.ndim not in (1, 2):
        return None

    if tensor_a.ndim == 2:
        hidden = tensor_a.shape[1]
        if tensor_a.shape[0] != 3 * hidden:
            return None
        for heads in _iter_head_candidates(hidden, num_heads):
            if heads <= 0 or hidden % heads != 0:
                continue
            try:
                converted = hf_to_vllm_qkv(tensor_a.contiguous(), heads)
            except RuntimeError:
                continue
            if torch.allclose(converted, tensor_b, atol=atol, rtol=rtol):
                return heads
        return None

    size = tensor_a.shape[0]
    if size % 3 != 0:
        return None
    base = size // 3
    for heads in _iter_head_candidates(base, num_heads):
        if heads <= 0 or base % heads != 0:
            continue
        try:
            converted = hf_to_vllm_qkv_bias(tensor_a.contiguous(), heads)
        except RuntimeError:
            continue
        if torch.allclose(converted, tensor_b, atol=atol, rtol=rtol):
            return heads
    return None


def is_vllm2hf(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    num_heads: int | None = 64,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> Optional[int]:
    return is_hf2vllm(
        tensor_b,
        tensor_a,
        num_heads=num_heads,
        atol=atol,
        rtol=rtol,
    )


def try_relate(a, b, atol=1e-2, rtol=1e-2, is_input=False) -> Relation:
    """Deep equality that understands tensors, placeholders, scalars and simple containers.

    Treats shapes that differ only by leading singleton dims as equivalent (e.g. [1,4,5] ~= [4,5]).
    """
    if a is None or b is None:
        return Relation.UnRelated
    # exact same object
    if a is b:
        return Relation.Equal

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        a = a.float()
        b = b.float()
        # quick check first element
        # TODO: we assume all possible relations preserve first element?
        # a_fisrt_element = a.view(-1)[0].item()
        # b_first_element = b.view(-1)[0].item()
        # if abs(b_first_element - a_fisrt_element) > atol + rtol * abs(b_first_element):
        #     return Relation.UnRelated

        sa = tuple(a.shape)
        sb = tuple(b.shape)
        same_shape = sa == sb
        if same_shape:
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                return Relation.Equal
            if is_hf2vllm(a, b, atol=atol, rtol=rtol) is not None:
                return Relation.HF2VLLM
            if is_vllm2hf(a, b, atol=atol, rtol=rtol) is not None:
                return Relation.VLLM2HF
        if _is_simple_matrix_transpose(a, b, atol=atol, rtol=rtol):
            return Relation.Transpose
        if is_input and _is_padding_relation(a, b, atol=atol, rtol=rtol):
            return Relation.Padding
        if same_shape:
            return Relation.UnRelated
        if a.numel() == b.numel():
            a = a.reshape_as(b)
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                # TODO: distinguish reshape and equal
                return Relation.Equal
                return Relation.Reshape
            else:
                return Relation.UnRelated

    # scalar numbers
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # use isclose for floats
        if isinstance(a, float) or isinstance(b, float):
            return (
                Relation.Equal
                if math.isclose(float(a), float(b))
                else Relation.UnRelated
            )
        return Relation.Equal if a == b else Relation.UnRelated
    if isinstance(a, bool) or isinstance(b, bool):
        return Relation.Equal if a == b else Relation.UnRelated
    if (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
    ):
        # all elements must same
        relations = [try_relate(x, y, atol=atol, rtol=rtol) for x, y in zip(a, b)]
        if len(set(relations)) == 1:
            return relations[0]
        else:
            return Relation.UnRelated
    return Relation.UnRelated


_RELATION_ALIAS_MAP: dict[str, Relation] = {
    "eq": Relation.Equal,
    "equal": Relation.Equal,
    "merge": Relation.Merge,
    "padding": Relation.Padding,
    "pad": Relation.Padding,
    "transpose": Relation.Transpose,
    "reshape": Relation.Reshape,
    "hf2vllm": Relation.HF2VLLM,
    "vllm2hf": Relation.VLLM2HF,
    "unrelated": Relation.UnRelated,
}


def relation_to_string(kind: Relation) -> str:
    if not isinstance(kind, Relation):
        raise TypeError(f"Expected Relation enum, got {type(kind)!r}")
    for enum_member, legacy in (
        (Relation.Equal, "eq"),
        (Relation.Transpose, "transpose"),
        (Relation.Merge, "merge"),
        (Relation.Padding, "padding"),
    ):
        if kind is enum_member:
            return legacy
    return kind.name.lower()


def relation_from_value(value: Any) -> Relation:
    if isinstance(value, Relation):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if not lowered:
            raise ValueError("Empty relation kind string")
        if lowered in _RELATION_ALIAS_MAP:
            return _RELATION_ALIAS_MAP[lowered]
        for name, member in Relation.__members__.items():
            if name.lower() == lowered:
                return member
        raise ValueError(f"Unknown relation kind string: {value}")
    if isinstance(value, (int, float)):
        int_value = int(value)
        try:
            return Relation(int_value)
        except ValueError as exc:
            raise ValueError(f"Unknown relation kind id: {value}") from exc
    raise TypeError(f"Unsupported relation kind value: {value!r}")
