import math
import torch
from typing import Optional
from dataclasses import dataclass
from dataclasses_json import dataclass_json

from utils import hf_to_vllm_qkv, hf_to_vllm_qkv_bias


@dataclass_json
@dataclass(frozen=True)
class Relation: ...


@dataclass_json
@dataclass(frozen=True)
class Equal(Relation): ...


@dataclass_json
@dataclass(frozen=True)
class Reshape(Relation): ...


@dataclass_json
@dataclass(frozen=True)
class Transpose(Relation):
    axis1: int
    axis2: int


@dataclass_json
@dataclass(frozen=True)
class Merge(Relation):
    axis: int


@dataclass_json
@dataclass(frozen=True)
class Padding(Relation):
    axis: int
    pad_width: int


@dataclass_json
@dataclass(frozen=True)
class HF2VLLM(Relation):
    num_heads: int


@dataclass_json
@dataclass(frozen=True)
class VLLM2HF(Relation):
    num_heads: int


@dataclass_json
@dataclass(frozen=True)
class UnRelated(Relation): ...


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


def _padding_relation_info(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> tuple[int, int] | None:
    """Return (axis, pad_width) if one tensor is the other plus zero padding."""
    if tensor_a.ndim == 0 or tensor_b.ndim == 0:
        return None
    if tensor_a.ndim != tensor_b.ndim:
        return None
    dims = tensor_a.ndim
    sa = tensor_a.shape
    sb = tensor_b.shape
    diff_dims = [i for i in range(dims) if sa[i] != sb[i]]
    if len(diff_dims) != 1:
        return None
    dim = diff_dims[0]
    if any(sa[i] != sb[i] for i in range(dims) if i != dim):
        return None
    if sa[dim] == sb[dim]:
        return None
    if sa[dim] < sb[dim]:
        smaller, larger = tensor_a, tensor_b
    else:
        smaller, larger = tensor_b, tensor_a
    smaller_len = smaller.shape[dim]
    larger_len = larger.shape[dim]
    pad = larger_len - smaller_len
    if pad <= 0:
        return None
    prefix = larger.narrow(dim, 0, smaller_len)
    if not torch.allclose(prefix, smaller, atol=atol, rtol=rtol):
        return None
    padding_slice = larger.narrow(dim, smaller_len, pad)
    if not torch.allclose(
        padding_slice, torch.zeros_like(padding_slice), atol=atol, rtol=rtol
    ):
        return None
    return dim, pad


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
        return UnRelated()
    # exact same object
    if a is b:
        return Equal()

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        a = a.float()
        b = b.float()
        # quick check first element
        # TODO: we assume all possible relations preserve first element?
        # a_fisrt_element = a.view(-1)[0].item()
        # b_first_element = b.view(-1)[0].item()
        # if abs(b_first_element - a_fisrt_element) > atol + rtol * abs(b_first_element):
        #     return UnRelated()

        sa = tuple(a.shape)
        sb = tuple(b.shape)
        same_shape = sa == sb
        if same_shape:
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                return Equal()
            if (num_heads := is_hf2vllm(a, b, atol=atol, rtol=rtol)) is not None:
                return HF2VLLM(num_heads=num_heads)
            if (num_heads := is_vllm2hf(a, b, atol=atol, rtol=rtol)) is not None:
                return VLLM2HF(num_heads=num_heads)
        if _is_simple_matrix_transpose(a, b, atol=atol, rtol=rtol):
            return Transpose(axis1=-2, axis2=-1)
        if is_input:
            if pad_info := _padding_relation_info(a, b, atol=atol, rtol=rtol):
                axis, pad_width = pad_info
                return Padding(axis=axis, pad_width=pad_width)
        if same_shape:
            return UnRelated()
        if a.numel() == b.numel():
            a = a.reshape_as(b)
            if torch.allclose(a, b, atol=atol, rtol=rtol):
                # TODO: distinguish reshape and equal
                return Equal()
                return Reshape()
            else:
                return UnRelated()

    # scalar numbers
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # use isclose for floats
        if isinstance(a, float) or isinstance(b, float):
            return Equal() if math.isclose(float(a), float(b)) else UnRelated()
        return Equal() if a == b else UnRelated()
    if isinstance(a, bool) or isinstance(b, bool):
        return Equal() if a == b else UnRelated()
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
            return UnRelated()
    return UnRelated()
