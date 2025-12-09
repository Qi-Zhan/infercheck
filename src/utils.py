import math
from typing import Any
import torch


class DType:
    """Lightweight descriptor for a tensor or scalar type/shape.

    Used by `resolve_type` to avoid allocating concrete tensors during setup.
    """

    def __init__(
        self, dtype: torch.dtype, shape: tuple | None, is_scalar: bool = False
    ):
        self.dtype = dtype
        self.shape = None if shape is None else tuple(shape)
        self.is_scalar = is_scalar

    def materialize(self):
        """Create a concrete torch.Tensor based on this placeholder."""
        if self.is_scalar:
            return 2  # scalar placeholder value
        elif (
            self.dtype == torch.long
            or self.dtype == torch.int64
            or self.dtype == torch.int32
        ):
            return torch.randint(0, 10, self.shape, dtype=self.dtype)
        else:
            return torch.randn(self.shape, dtype=self.dtype)

    def transpose(self):
        if self.shape is None or len(self.shape) != 2:
            raise ValueError("Can only transpose 2D shapes")
        return DType(
            dtype=self.dtype,
            shape=(self.shape[1], self.shape[0]),
            is_scalar=self.is_scalar,
        )


class SymbolType(DType):
    def __init__(self):
        self.shape = (1,)

    def materialize(self):
        return 2


def resolve_type(s: str, env, sym_default: int = 2) -> Any:
    """Resolve a type annotation string into a concrete value or TypePlaceholder."""
    # parse annotations like "f32[1, s72, 512]" or "Sym(s72)" or "i64[1, s72]" or "bf16[50304, 512]"

    if s is None:
        raise ValueError("Annotation string is required")

    s = s.strip()
    # Symbolic size like Sym(s72)
    if s.startswith("Sym("):
        inside = s[s.find("(") + 1 : s.rfind(")")]
        sym = inside
        assert sym.startswith("s")
        env[sym] = env.get(sym, sym_default)
        return SymbolType()

    # dtype with shape like "f32[1, s72, 512]" or scalar like "f32[]"
    if "[" in s and "]" in s:
        dtype_str, shape_str = s.split("[", 1)
        shape_str = shape_str.rstrip("]")
        dims = [d.strip() for d in shape_str.split(",") if d.strip() != ""]
        parsed_dims: list[int] = []
        for d in dims:
            if d.startswith("s"):
                parsed_dims.append(env.get(d, sym_default))
            else:
                di = int(d)
                parsed_dims.append(di)

        # normalize dtype string and map to real torch dtype
        dt = dtype_str.strip().lower()
        if dt in ("f32", "float32"):
            torch_dt = torch.float32
        elif dt in ("f64", "float64"):
            torch_dt = torch.float64
        elif dt in ("i64", "int64"):
            torch_dt = torch.int64
        elif dt in ("i32", "int32"):
            torch_dt = torch.int32
        elif dt == "bf16":
            torch_dt = getattr(torch, "bfloat16", torch.float32)
        elif dt == "f16" or dt == "float16":
            torch_dt = torch.float16
        elif dt in ("b8", "bool"):
            torch_dt = torch.bool
        else:
            raise ValueError(f"Unknown dtype in annotation: {dt}")

        # Return a lightweight placeholder (don't allocate real tensors here)
        if len(parsed_dims) == 0:
            return DType(dtype=torch_dt, shape=None, is_scalar=True)
        return DType(dtype=torch_dt, shape=tuple(parsed_dims), is_scalar=False)

    # fallback: unknown annotation -> raise
    raise ValueError(f"Unknown type annotation: {s}")


def _shapes_equivalent_by_squeezing(a: tuple | None, b: tuple | None) -> bool:
    """Return True when shapes match after removing leading 1 dims from the longer shape.

    Examples: (1,4,5) and (4,5) -> True
    """
    if a is None or b is None:
        return False
    sa = tuple(a)
    sb = tuple(b)
    # strip leading 1s from the longer
    if len(sa) < len(sb):
        sa, sb = sb, sa
    # now sa is the longer or equal
    # remove leading ones from sa until lengths equal
    i = 0
    while len(sa) - i > len(sb) and i < len(sa) and sa[i] == 1:
        i += 1
    sa2 = sa[i:]
    return sa2 == sb


def _squeeze_leading_ones_tensor(tensor, target_shape: tuple):
    # try to remove leading singleton dims until reaching target length
    x = tensor
    try:
        while x.dim() > len(target_shape) and x.shape[0] == 1:
            x = x.squeeze(0)
        if tuple(x.shape) == tuple(target_shape):
            return x
    except Exception:
        pass
    return None


def equal(a, b) -> bool:
    """Deep equality that understands tensors, placeholders, scalars and simple containers.

    Treats shapes that differ only by leading singleton dims as equivalent (e.g. [1,4,5] ~= [4,5]).
    """
    # exact same object
    if a is b:
        return True

    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        a = a.float()
        b = b.float()
        sa = tuple(a.shape)
        sb = tuple(b.shape)
        if sa == sb:
            return torch.allclose(a, b, atol=1e-1, rtol=1e-2)
        # try squeezing leading ones from either side
        if _shapes_equivalent_by_squeezing(sa, sb):
            # attempt to align shapes by squeezing leading ones on the longer
            if len(sa) > len(sb):
                a2 = _squeeze_leading_ones_tensor(a, sb)
                if a2 is not None:
                    return torch.allclose(a2, b, atol=1e-1, rtol=1e-2)
            else:
                b2 = _squeeze_leading_ones_tensor(b, sa)
                if b2 is not None:
                    return torch.allclose(a, b2, atol=1e-1, rtol=1e-2)
        return False

    # scalar numbers
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # use isclose for floats
        if isinstance(a, float) or isinstance(b, float):
            return math.isclose(float(a), float(b))
        return a == b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if (
        isinstance(a, (list, tuple))
        and isinstance(b, (list, tuple))
        and len(a) == len(b)
    ):
        return all(equal(x, y) for x, y in zip(a, b))
    return False


def align_values(value1, value2):
    if isinstance(value1, torch.Tensor) and isinstance(value2, torch.Tensor):
        if value1.dtype == value2.dtype:
            return value1, value1.reshape_as(value2)
        # Both floating point: convert to lower precision
        if torch.is_floating_point(value1) and torch.is_floating_point(value2):
            bits1 = torch.finfo(value1.dtype).bits
            bits2 = torch.finfo(value2.dtype).bits
            if bits1 < bits2:
                return value1, value1.to(dtype=value2.dtype).reshape_as(value2)
            else:
                return value2.to(dtype=value1.dtype).reshape_as(value1), value2
        # One is floating point: use its dtype
        if torch.is_floating_point(value1):
            return value2.reshape_as(value1), value2.to(dtype=value1.dtype)
        if torch.is_floating_point(value2):
            return value1, value1.to(dtype=value2.dtype).reshape_as(value2)
        # Neither floating point: can't align
        return value1, value1.reshape_as(value2)
    elif isinstance(value1, (int, float)) and isinstance(value2, (int, float)):
        return value1, value2.__class__(value1)
    else:
        raise ValueError("Can only align tensor or scalar values")


def naive_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    name: str,
):
    """
    query/key/value: [seq, n_heads, head_dim]
    """
    assert (
        query.shape == key.shape == value.shape
    ), f"Query, key, and value must have the same shape, got {query.shape}, {key.shape}, {value.shape}"
    sdpa_query = query.transpose(1, 0).contiguous()
    sdpa_key = key.transpose(1, 0).contiguous()
    sdpa_value = value.transpose(1, 0).contiguous()

    sdpa_attn_output = torch._C._nn.scaled_dot_product_attention(
        sdpa_query,
        sdpa_key,
        sdpa_value,
        attn_mask=None,
        dropout_p=0.0,
        scale=None,
        is_causal=False,
    )
    attn_output = sdpa_attn_output.transpose(1, 0).contiguous()
    output.copy_(attn_output)


# patch in place
torch.ops.vllm.unified_attention_with_output = naive_attention


if __name__ == "__main__":
    # simple test
    shape = (2, 8, 64)
    q, k, v = (
        torch.randn(shape),
        torch.randn(shape),
        torch.randn(shape),
    )
    ua_output = torch.zeros_like(q)
    torch.ops.vllm.unified_attention_with_output(
        q, k, v, ua_output, "test_unified_attention"
    )

    sdpa_q = q.transpose(1, 0).contiguous().reshape((1, 8, 2, 64))
    sdpa_k = k.transpose(1, 0).contiguous().reshape((1, 8, 2, 64))
    sdpa_v = v.transpose(1, 0).contiguous().reshape((1, 8, 2, 64))

    sdpa_attn_output = torch._C._nn.scaled_dot_product_attention(
        sdpa_q,
        sdpa_k,
        sdpa_v,
        attn_mask=None,
        dropout_p=0.0,
        scale=None,
        is_causal=False,
    )

    attn_output = sdpa_attn_output.reshape((8, 2, 64)).transpose(0, 1).contiguous()

    print(torch.allclose(attn_output, ua_output, atol=1e-1, rtol=1e-2))
