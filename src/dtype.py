from typing import Any
from math import prod
from config import DEVICE

import torch


class DType:

    def materialize(self):
        raise NotImplementedError(f"Implement in subclass {self.__class__.__name__}")

    def transpose(self):
        raise NotImplementedError(f"Implement in subclass {self.__class__.__name__}")

    def size(self) -> None | int:
        raise NotImplementedError(f"Implement in subclass {self.__class__.__name__}")

    def clone(self) -> "DType":
        raise NotImplementedError(f"Implement in subclass {self.__class__.__name__}")

    @classmethod
    def infer(cls, value: Any) -> "DType":
        if value is None:
            return NoneType
        if isinstance(value, torch.Tensor):
            return TensorType(dtype=value.dtype, shape=tuple(value.shape))
        elif isinstance(value, (int, float, bool)):
            return ScalarType(dtype=type(value))
        elif isinstance(value, list):
            elem_types = [DType.infer(elem) for elem in value]
            return ListType(elem_type=elem_types)
        elif isinstance(value, tuple):
            elem_types = [DType.infer(elem) for elem in value]
            return TupleType(elem_type=elem_types)
        elif isinstance(value, torch.amp.autocast_mode.autocast):
            return ScalarType(dtype=torch.float16)
        else:
            raise ValueError(f"Cannot infer DType from value: {value}")


class ScalarType(DType):
    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype
        self.shape = ()
        self.is_scalar = True

    def size(self) -> int:
        return 1

    def materialize(self):
        if self.dtype == torch.bool:
            return True  # scalar placeholder value
        return 2  # scalar placeholder value

    def clone(self) -> "ScalarType":
        return ScalarType(dtype=self.dtype)


class TensorType(DType):
    def __init__(self, dtype: torch.dtype, shape: tuple):
        self.dtype = dtype
        self.shape = tuple(shape)

    def size(self) -> int:
        return prod(self.shape)

    def materialize(self):
        if self.dtype in (torch.long, torch.int64, torch.int32):
            if len(self.shape) == 0:
                return torch.tensor(0, dtype=self.dtype, device=DEVICE)
            # for positions_ids, otherwise mask will fail
            values = torch.arange(self.shape[-1], dtype=self.dtype, device=DEVICE)
            view_shape = (1,) * (len(self.shape) - 1) + (self.shape[-1],)
            values = values.view(view_shape)
            return values.expand(self.shape)
        elif self.dtype in (torch.uint8, torch.int8, torch.int16):
            high = {
                torch.uint8: 16,
                torch.int8: 8,
                torch.int16: 16,
            }[self.dtype]
            return torch.randint(0, high, self.shape, dtype=self.dtype, device=DEVICE)
        elif self.dtype == torch.bool:
            return torch.randint(0, 2, self.shape, dtype=self.dtype, device=DEVICE)
        else:
            return torch.randn(self.shape, dtype=self.dtype, device=DEVICE) / 10

    def transpose(self, axis0, axis1):
        shapes = list(self.shape)
        shapes[axis0], shapes[axis1] = shapes[axis1], shapes[axis0]
        return TensorType(
            dtype=self.dtype,
            shape=tuple(shapes),
        )

    def clone(self) -> "TensorType":
        return TensorType(dtype=self.dtype, shape=self.shape)


class ListType(DType):
    def __init__(self, elem_type: list[DType]):
        self.elem_type = elem_type
        self.shape = tuple(elem.shape for elem in elem_type)

    def materialize(self):
        return [elem.materialize() for elem in self.elem_type]

    def size(self) -> int:
        return sum(elem.size() for elem in self.elem_type if elem.size() is not None)

    def clone(self) -> "ListType":
        return ListType(elem_type=[elem.clone() for elem in self.elem_type])


class TupleType(DType):
    def __init__(self, elem_type: list[DType]):
        self.elem_type = elem_type
        self.shape = tuple(elem.shape for elem in elem_type)

    def materialize(self):
        return tuple(elem.materialize() for elem in self.elem_type)

    def size(self) -> int:
        return sum(elem.size() for elem in self.elem_type if elem.size() is not None)

    def clone(self) -> "TupleType":
        return TupleType(elem_type=[elem.clone() for elem in self.elem_type])


class SymbolType(DType):
    def __init__(self):
        self.shape = (1,)

    def materialize(self):
        return 2

    def size(self) -> int:
        return 1

    def clone(self) -> "SymbolType":
        return self


class NoneType(DType):
    def __init__(self):
        self.shape = None

    def materialize(self):
        return None

    def size(self) -> None:
        return None

    def clone(self) -> "NoneType":
        return self


NoneType = NoneType()


def _eval_dim(expr: str, env: dict, sym_default: int) -> int:
    """Evaluate a small arithmetic dim expression like s70+1 safely."""

    import ast
    import re

    # Newer traced graphs may emit symbolic helpers like IntTrueDiv(s70, 8192).
    # These are still simple integer dim expressions for our purposes.
    expr = re.sub(r"\bIntTrueDiv\s*\(", "IntTrueDiv(", expr)

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("s"):
                return env.get(name, sym_default)
            raise ValueError(f"Unknown symbol in dim: {name}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div)
        ):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Div):
                return int(left / right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = node.func.id
            args = [_eval(arg) for arg in node.args]
            if func == "Max":
                return max(args)
            if func == "Min":
                return min(args)
            if func == "IntTrueDiv":
                if len(args) != 2:
                    raise ValueError(f"IntTrueDiv expects 2 args: {expr}")
                return int(args[0] / args[1])
        raise ValueError(f"Unsupported dim expression: {expr}")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree.body)


def resolve_type(s: str, env, sym_default: int = 2) -> DType:
    """Resolve a type annotation string into a concrete value or TypePlaceholder."""
    # parse annotations like "f32[1, s72, 512]" or "Sym(s72)" or "i64[1, s72]" or "bf16[50304, 512]"

    if s is None:
        raise ValueError("Annotation string is required")

    s = s.strip()
    # Symbolic size like Sym(s72)
    if s.startswith("Sym("):
        inside = s[s.find("(") + 1 : s.rfind(")")]
        sym = inside.strip()
        if sym.startswith("s"):
            env[sym] = env.get(sym, sym_default)
        else:
            # Older traced graphs may emit constant symbolic annotations such as
            # Sym(0). They still represent scalar symbolic values for our type
            # system, but do not need an env binding.
            try:
                _eval_dim(sym, env, sym_default)
            except Exception as exc:
                raise AssertionError(f"Unsupported symbolic annotation: {s}") from exc
        return SymbolType()

    # dtype with shape like "f32[1, s72, 512]" or scalar like "f32[]"
    if "[" in s and "]" in s:
        dtype_str, shape_str = s.split("[", 1)
        shape_str = shape_str.rstrip("]")

        dims: list[str] = []
        current: list[str] = []
        depth = 0
        for ch in shape_str:
            if ch == "," and depth == 0:
                dim = "".join(current).strip()
                if dim:
                    dims.append(dim)
                current = []
                continue
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth -= 1
            current.append(ch)
        dim = "".join(current).strip()
        if dim:
            dims.append(dim)

        parsed_dims: list[int] = []
        for d in dims:
            parsed_dims.append(_eval_dim(d, env, sym_default))

        # normalize dtype string and map to real torch dtype
        dt = dtype_str.strip().lower()
        if dt in ("f32", "float32"):
            torch_dt = torch.float32
        elif dt in ("f64", "float64"):
            torch_dt = torch.float64
        elif dt in ("i64", "int64"):
            torch_dt = torch.int64
        elif dt in ("u8", "uint8"):
            torch_dt = torch.uint8
        elif dt in ("i32", "int32"):
            torch_dt = torch.int32
        elif dt == "bf16":
            torch_dt = getattr(torch, "bfloat16", torch.float32)
        elif dt == "f16" or dt == "float16":
            torch_dt = torch.float16
        elif dt in ("c64", "complex64"):
            torch_dt = torch.complex64
        elif dt in ("c128", "complex128"):
            torch_dt = torch.complex128
        elif dt in ("b8", "bool"):
            torch_dt = torch.bool
        else:
            raise ValueError(f"Unknown dtype in annotation: {dt}")

        # Return a lightweight placeholder (don't allocate real tensors here)
        if len(parsed_dims) == 0:
            return ScalarType(dtype=torch_dt)
        return TensorType(dtype=torch_dt, shape=tuple(parsed_dims))

    # fallback: unknown annotation -> raise
    raise ValueError(f"Unknown type annotation: {s}")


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
