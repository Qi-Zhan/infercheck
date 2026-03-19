import math
import torch
from collections import deque
from typing import Optional
from dataclasses import dataclass
from dataclasses_json import dataclass_json

from utils import (
    hf_to_vllm_qkv,
    hf_to_vllm_qkv_bias,
    rotary_cos_sin_cache_from_inv,
)


@dataclass(frozen=True)
@dataclass_json
class Relation:
    """Base class for synthesis operations."""

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __str__(self) -> str:
        raise NotImplementedError


@dataclass_json
@dataclass(frozen=True)
class Reshape(Relation):
    shape: tuple[int, ...]

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(self.shape)

    def __str__(self) -> str:
        args = ", ".join(str(p) for p in self.shape)
        return f"reshape({args})"


@dataclass_json
@dataclass(frozen=True)
class Flatten(Relation):
    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(-1)

    def __str__(self) -> str:
        return "flatten()"


@dataclass_json
@dataclass(frozen=True)
class Cast(Relation):
    dtype_name: str

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(getattr(torch, self.dtype_name))

    def __str__(self) -> str:
        return f"cast({self.dtype_name})"


@dataclass_json
@dataclass(frozen=True)
class Transpose(Relation):
    axis1: int
    axis2: int

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(self.axis1, self.axis2)

    def __str__(self) -> str:
        return f"transpose({self.axis1}, {self.axis2})"


@dataclass_json
@dataclass(frozen=True)
class Split(Relation):
    axis: int

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        dim = tensor.shape[self.axis]
        if dim % 2 != 0:
            raise ValueError("Cannot split uneven dimension")
        half = dim // 2
        first = tensor.narrow(self.axis, 0, half)
        second = tensor.narrow(self.axis, half, half)
        if not torch.allclose(first, second):
            raise ValueError("Split halves are not identical")
        return first

    def __str__(self) -> str:
        return f"split({self.axis})"


@dataclass_json
@dataclass(frozen=True)
class Concat(Relation):
    axis: int

    def apply(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(tensors, dim=self.axis)

    def __str__(self) -> str:
        return f"concat({self.axis})"


@dataclass_json
@dataclass(frozen=True)
class Padding(Relation):
    axis: int
    pad_width: int

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        shape = list(tensor.shape)
        shape[self.axis] -= self.pad_width
        return tensor.narrow(self.axis, 0, shape[self.axis])

    def __str__(self) -> str:
        return f"padding(axis={self.axis}, pad_width={self.pad_width})"


@dataclass_json
@dataclass(frozen=True)
class HF2VLLM(Relation):
    num_heads: int

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 2:
            return hf_to_vllm_qkv(tensor, self.num_heads)
        elif tensor.ndim == 1:
            return hf_to_vllm_qkv_bias(tensor, self.num_heads)
        else:
            raise ValueError("Unsupported tensor ndim for HF2VLLM")

    def __str__(self) -> str:
        return f"HF2VLLM(num_heads={self.num_heads})"


@dataclass_json
@dataclass(frozen=True)
class RotaryInvToCosSin(Relation):
    seq_len: int
    dtype_name: str
    position_offset: int = 0

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        dtype = getattr(torch, self.dtype_name)
        return rotary_cos_sin_cache_from_inv(
            tensor,
            self.seq_len,
            dtype=dtype,
            position_offset=self.position_offset,
        )

    def __str__(self) -> str:
        return (
            "RotaryInvToCosSin("
            f"seq_len={self.seq_len}, dtype_name={self.dtype_name}, "
            f"position_offset={self.position_offset})"
        )


@dataclass_json
@dataclass(frozen=True)
class UnRelated(Relation): ...


def equal(a, b, atol=1e-5, rtol=1e-5, max_depth=0) -> bool:
    relation = relate(a, b, atol=atol, rtol=rtol, max_depth=max_depth)
    return not relation


def relate(
    a,
    b,
    atol=1e-2,
    rtol=1e-2,
    is_input=False,
    max_depth=0,
) -> tuple[Relation, ...] | UnRelated:
    if a is None or b is None:
        return UnRelated()
    # exact same object
    if a is b:
        return ()

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        # Fast path for the overwhelmingly common "zero-step" comparison used by
        # eclass-data rebuilds. Avoid float casts / synthesis when we are only
        # checking whether the current tensors already agree.
        if max_depth == 0 and not is_input:
            if a.shape != b.shape:
                return UnRelated()
            if a.numel() == 0:
                return ()
            if a.dtype == b.dtype and torch.equal(a, b):
                return ()
            if torch.is_floating_point(a) or torch.is_floating_point(b):
                common_dtype = torch.promote_types(a.dtype, b.dtype)
                aa = a.to(common_dtype)
                bb = b.to(common_dtype)
                return () if torch.allclose(aa, bb, atol=atol, rtol=rtol) else UnRelated()
            return () if torch.equal(a, b) else UnRelated()

        a = a.float()
        b = b.float()
        if a.numel() == 0 or b.numel() == 0:
            return () if a.shape == b.shape else UnRelated()
        # quick check first element
        # TODO: we assume all possible relations preserve first element?
        a_fisrt_element = a.view(-1)[0].item()
        b_first_element = b.view(-1)[0].item()
        if abs(b_first_element - a_fisrt_element) > atol + rtol * abs(b_first_element):
            return UnRelated()
        # use synthesis to find relation
        for tensor, ops in synthesis(
            a,
            b,
            max_depth=max_depth,
            allow_input_ops=is_input,
        ):
            if tensor.shape == b.shape and torch.allclose(
                tensor, b, atol=atol, rtol=rtol
            ):
                # remove redundant ops
                if len(ops) > 0 and isinstance(ops[-1], Reshape):
                    ops = ops[:-1]
                return ops
        return UnRelated()

    # scalar numbers
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # use isclose for floats
        if isinstance(a, float) or isinstance(b, float):
            return () if math.isclose(float(a), float(b)) else UnRelated()
        return () if a == b else UnRelated()
    if isinstance(a, bool) or isinstance(b, bool):
        return () if a == b else UnRelated()
    if (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
    ):
        # all elements must same
        relations = [
            relate(x, y, atol=atol, rtol=rtol, max_depth=max_depth)
            for x, y in zip(a, b)
        ]
        if len(set(relations)) == 1:
            return relations[0]
        else:
            return UnRelated()
    return UnRelated()


def synthesis(
    a: torch.Tensor,
    b: torch.Tensor,
    max_depth: int = 0,
    allow_input_ops: bool = False,
):
    """Search for a small sequence of ops that makes ``a`` match ``b``.

    The returned plans describe the operations to apply on ``a`` (in order) so
    that the transformed tensor is related to ``b``—typically equal under the
    given tolerances. Plans are ordered by increasing number of steps.
    """

    def _enumerate_synthesis_ops(
        tensor: torch.Tensor, target: torch.Tensor
    ) -> list[Relation]:
        ops = []
        shape = list(tensor.shape)

        if shape and shape[0] == 1:
            # try removing leading singleton dim
            new_shape = tuple(shape[1:])
            ops.append(Reshape(new_shape))
        if tuple(shape) != tuple(target.shape) and tensor.numel() == target.numel():
            ops.append(Reshape(tuple(target.shape)))

        for axis, dim in enumerate(shape):
            if dim % 2 != 0:
                continue
            half = dim // 2
            first = tensor.narrow(axis, 0, half)
            second = tensor.narrow(axis, half, half)
            if torch.allclose(first, second):
                ops.append(Split(axis))

        ndim = len(shape)
        for i in range(ndim):
            for j in range(i + 1, ndim):
                ops.append(Transpose(i, j))

        return ops

    queue: deque[tuple[torch.Tensor, tuple[Relation, ...]]] = deque()
    queue.append((a, tuple()))

    while queue:
        tensor, steps = queue.popleft()
        yield tensor, steps
        if len(steps) >= max_depth:
            continue
        for op in _enumerate_synthesis_ops(tensor, b):
            try:
                new_tensor = op.apply(tensor)
            except Exception:
                continue
            queue.append((new_tensor, steps + (op,)))

    if allow_input_ops:
        # padding
        if pad_info := _padding_relation_info(a, b):
            axis, pad_width = pad_info
            result = torch.narrow(a, axis, 0, a.shape[axis] - pad_width)
            yield result, (Padding(axis=axis, pad_width=pad_width),)
        # HF2VLLM
        if (num_heads := is_hf2vllm(a, b)) is not None:
            yield b, (HF2VLLM(num_heads=num_heads),)


def relates(
    a: torch.Tensor,
    b: list[torch.Tensor],
    atol=1e-2,
    rtol=1e-2,
    max_depth=0,
) -> tuple[Relation, ...] | UnRelated:
    assert isinstance(b, list)
    assert isinstance(a, torch.Tensor)
    for target in b:
        assert isinstance(target, torch.Tensor)
    # use synthesis to find relation
    for tensor, ops in synthesises(
        a,
        b,
        max_depth=max_depth,
    ):
        if tensor.shape == a.shape and torch.allclose(tensor, a, atol=atol, rtol=rtol):
            return ops
    return UnRelated()


def synthesises(
    a: torch.Tensor,
    b: list[torch.Tensor],
    max_depth: int = 0,
):
    # simple implementation: try concatenation along each axis
    for axis in range(a.ndim):
        try:
            concatenated = torch.cat(b, dim=axis)
        except RuntimeError:
            continue
        yield concatenated, (Concat(axis=axis),)

    # try reshape -> concat -> reshape using existing ops
    if a.numel() == sum(t.numel() for t in b):
        numels = {t.numel() for t in b}
        if len(numels) == 1:
            base_numel = next(iter(numels))
            for k in _divisors(base_numel):
                if k <= 1:
                    continue
                if base_numel % k != 0:
                    continue
                reshaped = [t.reshape(k, base_numel // k) for t in b]
                for dim in range(reshaped[0].ndim):
                    try:
                        concatenated = torch.cat(reshaped, dim=dim)
                    except RuntimeError:
                        continue
                    result = concatenated.reshape(a.shape)
                    yield result, (
                        Reshape((k, base_numel // k)),
                        Concat(axis=dim),
                        Reshape(a.shape),
                    )


def _padding_relation_info(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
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
    return dim, pad


def is_hf2vllm(
    tensor_a: torch.Tensor,
    tensor_b: torch.Tensor,
    num_heads: int | None = 64,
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
