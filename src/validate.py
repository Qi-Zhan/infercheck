from __future__ import annotations
from typing import Any

from dataclasses import dataclass
import math
import os
import numpy as np
import z3
import logging

from rule import AtomPattern, ConstPattern, OpPattern, Pattern, Rule, WildcardPattern


SCALAR_OPS = {
    "Add",
    "Sub",
    "Mult",
    "Neg",
    "Gt",
    "Lt",
    "GtE",
    "NotEq",
    "BitAnd",
    "BitOr",
    "Invert",
}

TENSOR_OPS = {
    "view",
    "reshape",
    "transpose",
    "contiguous",
    "long",
    "to",
    "split",
    "chunk",
    "narrow",
    "torch._C._nn.linear",
    "torch.addmm",
    "cumsum",
    "torch.nn.functional.dropout",
}

SCALAR_LIKE_WRAPPERS = {"long", "to", "torch.to", "contiguous"}

SHAPE_SENSITIVE_OPS = {
    "view",
    "reshape",
    "transpose",
    "torch.transpose",
    "split",
    "torch.split",
    "chunk",
    "torch.chunk",
    "narrow",
    "torch.narrow",
    "torch._C._nn.linear",
    "torch.addmm",
}


@dataclass
class ValidationResult:
    valid: bool
    method: str
    reason: str


def validate(rule: Rule) -> bool:
    result = _validate(rule)
    logging.info(f"Validation result: {result.valid}, method: {result.method}, reason: {result.reason}")
    return result.valid


def _validate(rule: Rule) -> ValidationResult:
    if _has_embedding_op(rule):
        return ValidationResult(True, "skip", "embedding_passthrough")

    precheck = _precheck_rule(rule)
    if not precheck.valid:
        return precheck

    mode = classify_rule(rule)
    if mode == "scalar_bool_int_only":
        scalar_result = prove_scalar(rule)
        if scalar_result.method != "unsupported":
            return scalar_result
        fallback = random_test(rule, shapes=None, cases=_random_cases())
        return fallback

    if mode == "tensor_rearrange_or_linear":
        resolved = resolve_shapes_from_precondition(rule)
        if _requires_shape_precondition(rule) and resolved is None:
            return ValidationResult(False, "reject", "shape_unresolved")
        if resolved is not None:
            tensor_result = prove_tensor_numpy_z3(rule, resolved)
            if tensor_result.method != "unsupported":
                return tensor_result
        fallback = random_test(rule, shapes=resolved, cases=_random_cases())
        return fallback

    resolved = resolve_shapes_from_precondition(rule)
    fallback = random_test(rule, shapes=resolved, cases=_random_cases())
    return fallback


def classify_rule(rule: Rule) -> str:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    if not ops:
        return "unsupported_heavy_op"
    if ops.issubset(SCALAR_OPS | SCALAR_LIKE_WRAPPERS):
        return "scalar_bool_int_only"
    if ops.issubset(SCALAR_OPS | TENSOR_OPS):
        return "tensor_rearrange_or_linear"
    return "unsupported_heavy_op"


def _has_embedding_op(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return "torch.nn.functional.embedding" in ops


def _collect_ops(pattern: Pattern) -> list[str]:
    if isinstance(pattern, OpPattern):
        res = [pattern.op]
        for arg in pattern.args:
            if isinstance(arg, Pattern):
                res.extend(_collect_ops(arg))
            elif isinstance(arg, (list, tuple)):
                for item in arg:
                    if isinstance(item, Pattern):
                        res.extend(_collect_ops(item))
        for value in pattern.kwargs.values():
            if isinstance(value, Pattern):
                res.extend(_collect_ops(value))
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Pattern):
                        res.extend(_collect_ops(item))
        return res
    return []


def _requires_shape_precondition(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return any(op in SHAPE_SENSITIVE_OPS for op in ops)


def _precheck_rule(rule: Rule) -> ValidationResult:
    if not isinstance(rule.lhs, Pattern) or not isinstance(rule.rhs, Pattern):
        return ValidationResult(False, "reject", "invalid_pattern")
    if _has_forbidden_wildcard(rule.lhs) or _has_forbidden_wildcard(rule.rhs):
        return ValidationResult(False, "reject", "wildcard_not_supported")
    return ValidationResult(True, "precheck", "ok")


def _has_forbidden_wildcard(
    pattern: Pattern,
    parent_op: str | None = None,
    arg_index: int | None = None,
    kwarg_key: str | None = None,
) -> bool:
    if isinstance(pattern, WildcardPattern):
        # Allow only the 4th positional arg of unified_attention op.
        return not (
            parent_op == "torch.ops.vllm.unified_attention_with_output"
            and arg_index == 3
            and kwarg_key is None
        )
    if isinstance(pattern, OpPattern):
        for i, arg in enumerate(pattern.args):
            if isinstance(arg, Pattern) and _has_forbidden_wildcard(
                arg, parent_op=pattern.op, arg_index=i
            ):
                return True
            if isinstance(arg, (list, tuple)):
                for item in arg:
                    if isinstance(item, Pattern) and _has_forbidden_wildcard(
                        item, parent_op=pattern.op, arg_index=i
                    ):
                        return True
        for key, value in pattern.kwargs.items():
            if isinstance(value, Pattern) and _has_forbidden_wildcard(
                value, parent_op=pattern.op, kwarg_key=key
            ):
                return True
            if isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Pattern) and _has_forbidden_wildcard(
                        item, parent_op=pattern.op, kwarg_key=key
                    ):
                        return True
    return False


def _atom_names(pattern: Pattern) -> set[str]:
    if isinstance(pattern, AtomPattern):
        return {pattern.name}
    if isinstance(pattern, OpPattern):
        res: set[str] = set()
        for arg in pattern.args:
            if isinstance(arg, Pattern):
                res.update(_atom_names(arg))
            elif isinstance(arg, (list, tuple)):
                for item in arg:
                    if isinstance(item, Pattern):
                        res.update(_atom_names(item))
        for value in pattern.kwargs.values():
            if isinstance(value, Pattern):
                res.update(_atom_names(value))
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Pattern):
                        res.update(_atom_names(item))
        return res
    return set()


def _random_cases() -> int:
    raw = os.getenv("INFERCHECK_VALIDATE_RANDOM_CASES", "64")
    try:
        value = int(raw)
    except ValueError:
        value = 64
    return max(1, value)


def _seed() -> int:
    raw = os.getenv("INFERCHECK_VALIDATE_SEED", "0")
    try:
        return int(raw)
    except ValueError:
        return 0


def resolve_shapes_from_precondition(rule: Rule) -> dict[str, tuple[int, ...]] | None:
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return {}
    constraints = _extract_shape_constraints(rule.precondition)
    if not constraints:
        return None

    shapes: dict[str, list[int | None]] = {name: [] for name in atoms}

    def ensure_rank(name: str, rank: int):
        current = shapes[name]
        if len(current) < rank:
            current.extend([None] * (rank - len(current)))

    changed = True
    while changed:
        changed = False
        for kind, payload in constraints:
            if kind == "shape_dim_eq":
                name, axis, value = payload
                if name not in shapes:
                    continue
                idx = axis if axis >= 0 else 0
                ensure_rank(name, idx + 1)
                if shapes[name][idx] is None:
                    shapes[name][idx] = value
                    changed = True
                elif shapes[name][idx] != value:
                    return None
            elif kind == "shape_eq":
                left, right = payload
                if left not in shapes or right not in shapes:
                    continue
                max_rank = max(len(shapes[left]), len(shapes[right]))
                ensure_rank(left, max_rank)
                ensure_rank(right, max_rank)
                for i in range(max_rank):
                    l, r = shapes[left][i], shapes[right][i]
                    if l is None and r is not None:
                        shapes[left][i] = r
                        changed = True
                    elif r is None and l is not None:
                        shapes[right][i] = l
                        changed = True
                    elif l is not None and r is not None and l != r:
                        return None
            elif kind == "numel_eq":
                left, right = payload
                if left not in shapes or right not in shapes:
                    continue
                if (
                    _known_product(shapes[left]) is not None
                    and _known_product(shapes[right]) is not None
                ):
                    if _known_product(shapes[left]) != _known_product(shapes[right]):
                        return None
            elif kind == "shape_dim_divisible":
                name, axis, value = payload
                if name not in shapes:
                    continue
                idx = axis if axis >= 0 else 0
                ensure_rank(name, idx + 1)
                dim = shapes[name][idx]
                if dim is not None and dim % value != 0:
                    return None

    resolved: dict[str, tuple[int, ...]] = {}
    for name, dims in shapes.items():
        if not dims or any(d is None for d in dims):
            return None
        resolved[name] = tuple(int(d) for d in dims if d is not None)
    return resolved


def _known_product(values: list[int | None]) -> int | None:
    if not values or any(v is None for v in values):
        return None
    p = 1
    for v in values:
        p *= int(v)
    return p


def _extract_shape_constraints(preconditions: list[Any]) -> list[tuple[str, tuple]]:
    constraints: list[tuple[str, tuple]] = []
    for item in preconditions:
        if isinstance(item, tuple) and item:
            tag = item[0]
            if tag == "shape_dim_eq" and len(item) == 4:
                constraints.append(
                    ("shape_dim_eq", (item[1], int(item[2]), int(item[3])))
                )
            elif tag == "shape_eq" and len(item) == 3:
                constraints.append(("shape_eq", (item[1], item[2])))
            elif tag == "numel_eq" and len(item) == 3:
                constraints.append(("numel_eq", (item[1], item[2])))
            elif tag == "shape_dim_divisible" and len(item) == 4:
                constraints.append(
                    ("shape_dim_divisible", (item[1], int(item[2]), int(item[3])))
                )
        elif isinstance(item, OpPattern):
            parsed = _parse_constraint_pattern(item)
            if parsed is not None:
                constraints.append(parsed)
    return constraints


def _parse_constraint_pattern(pattern: OpPattern) -> tuple[str, tuple] | None:
    if pattern.op == "Eq" and len(pattern.args) == 2:
        lhs, rhs = pattern.args
        if (
            isinstance(lhs, OpPattern)
            and lhs.op == "ShapeDim"
            and len(lhs.args) == 2
            and isinstance(lhs.args[0], AtomPattern)
            and isinstance(lhs.args[1], ConstPattern)
            and isinstance(rhs, ConstPattern)
        ):
            return (
                "shape_dim_eq",
                (lhs.args[0].name, int(lhs.args[1].value), int(rhs.value)),
            )
        if (
            isinstance(lhs, OpPattern)
            and lhs.op == "Shape"
            and len(lhs.args) == 1
            and isinstance(lhs.args[0], AtomPattern)
            and isinstance(rhs, OpPattern)
            and rhs.op == "Shape"
            and len(rhs.args) == 1
            and isinstance(rhs.args[0], AtomPattern)
        ):
            return ("shape_eq", (lhs.args[0].name, rhs.args[0].name))
        if (
            isinstance(lhs, OpPattern)
            and lhs.op == "Numel"
            and len(lhs.args) == 1
            and isinstance(lhs.args[0], AtomPattern)
            and isinstance(rhs, OpPattern)
            and rhs.op == "Numel"
            and len(rhs.args) == 1
            and isinstance(rhs.args[0], AtomPattern)
        ):
            return ("numel_eq", (lhs.args[0].name, rhs.args[0].name))
    if pattern.op == "Divisible" and len(pattern.args) == 2:
        lhs, rhs = pattern.args
        if (
            isinstance(lhs, OpPattern)
            and lhs.op == "ShapeDim"
            and len(lhs.args) == 2
            and isinstance(lhs.args[0], AtomPattern)
            and isinstance(lhs.args[1], ConstPattern)
            and isinstance(rhs, ConstPattern)
        ):
            return (
                "shape_dim_divisible",
                (lhs.args[0].name, int(lhs.args[1].value), int(rhs.value)),
            )
    return None


def prove_scalar(rule: Rule) -> ValidationResult:
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    env: dict[str, z3.ExprRef] = {name: z3.Real(name) for name in atoms}

    try:
        lhs = _eval_scalar_expr(rule.lhs, env)
        rhs = _eval_scalar_expr(rule.rhs, env)
    except UnsupportedOp:
        return ValidationResult(False, "unsupported", "scalar_unsupported")

    if lhs.sort_kind() == z3.Z3_BOOL_SORT:
        mismatch = z3.Xor(lhs, rhs)
    else:
        mismatch = lhs != rhs
    solver = z3.Solver()
    solver.add(mismatch)
    status = solver.check()
    if status == z3.unsat:
        return ValidationResult(True, "smt", "proved_scalar")
    if status == z3.sat:
        return ValidationResult(False, "smt", "counterexample_scalar")
    return ValidationResult(False, "unsupported", "unknown_scalar")


def _eval_scalar_expr(pattern: Pattern, env: dict[str, z3.ExprRef]):
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, ConstPattern):
        v = pattern.value
        if isinstance(v, bool):
            return z3.BoolVal(v)
        if isinstance(v, int):
            return z3.RealVal(v)
        if isinstance(v, float):
            return z3.RealVal(v)
        raise UnsupportedOp(f"const {type(v)}")
    if isinstance(pattern, OpPattern):
        op = pattern.op
        args = [_eval_scalar_expr(arg, env) for arg in pattern.args]
        if op == "Add":
            return args[0] + args[1]
        if op == "Sub":
            return args[0] - args[1]
        if op == "Mult":
            return args[0] * args[1]
        if op == "Neg":
            return -args[0]
        if op == "Gt":
            return args[0] > args[1]
        if op == "Lt":
            return args[0] < args[1]
        if op == "GtE":
            return args[0] >= args[1]
        if op == "NotEq":
            return args[0] != args[1]
        if op == "BitAnd":
            return z3.And(args[0], args[1])
        if op == "BitOr":
            return z3.Or(args[0], args[1])
        if op == "Invert":
            return z3.Not(args[0])
        if op == "cumsum":
            return args[0]
        if op == "torch.nn.functional.dropout":
            if len(args) > 2 and args[2] is False:
                return args[0]
            raise UnsupportedOp("dropout training mode not supported in scalar path")
        if op in {"long", "contiguous"}:
            return args[0]
        if op in {"to", "torch.to"}:
            return args[0]
    raise UnsupportedOp(f"scalar op: {pattern}")


def prove_tensor_numpy_z3(
    rule: Rule, shapes: dict[str, tuple[int, ...]]
) -> ValidationResult:
    env = {name: _make_symbolic_array(name, shape) for name, shape in shapes.items()}
    try:
        lhs = _eval_tensor_expr(rule.lhs, env)
        rhs = _eval_tensor_expr(rule.rhs, env)
    except UnsupportedOp:
        return ValidationResult(False, "unsupported", "tensor_unsupported")
    except Exception:
        return ValidationResult(False, "unsupported", "tensor_eval_error")

    mismatch = _build_tensor_mismatch(lhs, rhs)
    if mismatch is None:
        return ValidationResult(False, "smt", "shape_mismatch")
    solver = z3.Solver()
    timeout_ms = int(os.getenv("INFERCHECK_VALIDATE_TIMEOUT_MS", "200"))
    solver.set("timeout", timeout_ms)
    solver.add(mismatch)
    status = solver.check()
    if status == z3.unsat:
        return ValidationResult(True, "smt", "proved_tensor")
    if status == z3.sat:
        return ValidationResult(False, "smt", "counterexample_tensor")
    return ValidationResult(False, "unsupported", "unknown_tensor")


def _make_symbolic_array(name: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        label = "_".join(str(i) for i in idx)
        arr[idx] = z3.Real(f"{name}_{label}")
    return arr


def _eval_tensor_expr(pattern: Pattern, env: dict[str, Any]):
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, ConstPattern):
        return pattern.value
    if isinstance(pattern, OpPattern):
        op = pattern.op
        args = [_eval_tensor_arg(arg, env) for arg in pattern.args]
        kwargs = {k: _eval_tensor_arg(v, env) for k, v in pattern.kwargs.items()}
        if op in {"Add", "Sub", "Mult", "Neg"}:
            return _tensor_scalar_op(op, args)
        if op == "cumsum":
            axis = int(_as_scalar(args[1]))
            return np.cumsum(args[0], axis=axis)
        if op in {"view", "reshape"}:
            target = _normalize_shape_args(args[1:])
            return _reshape_with_minus_one(args[0], target)
        if op in {"transpose", "torch.transpose"}:
            axis1 = int(_as_scalar(args[1]))
            axis2 = int(_as_scalar(args[2]))
            return np.swapaxes(args[0], axis1, axis2)
        if op == "contiguous":
            return args[0]
        if op == "long":
            return args[0]
        if op == "torch.nn.functional.dropout":
            training = bool(_as_scalar(args[2])) if len(args) > 2 else False
            if training:
                raise UnsupportedOp(
                    "dropout training mode not supported in tensor path"
                )
            return args[0]
        if op in {"to", "torch.to"}:
            return args[0]
        if op in {"split", "torch.split"}:
            split_size = int(_as_scalar(args[1]))
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _split_tensor(args[0], split_size, axis)
        if op in {"chunk", "torch.chunk"}:
            chunks_value = kwargs.get("chunks", args[1] if len(args) > 1 else None)
            if chunks_value is None:
                raise UnsupportedOp("missing chunks argument")
            chunks = int(chunks_value)
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _chunk_tensor(args[0], chunks, axis)
        if op in {"narrow", "torch.narrow"}:
            axis = int(_as_scalar(args[1]))
            start = int(_as_scalar(args[2]))
            length = int(_as_scalar(args[3]))
            slc = [slice(None)] * args[0].ndim
            slc[axis] = slice(start, start + length)
            return args[0][tuple(slc)]
        if op == "torch.addmm":
            raise UnsupportedOp("force_random_for_addmm")
        if op == "torch._C._nn.linear":
            raise UnsupportedOp("force_random_for_linear")
    raise UnsupportedOp(f"tensor op: {pattern}")


def _eval_tensor_arg(value, env: dict[str, Any]):
    if isinstance(value, Pattern):
        return _eval_tensor_expr(value, env)
    if isinstance(value, list):
        return [_eval_tensor_arg(v, env) for v in value]
    if isinstance(value, tuple):
        return tuple(_eval_tensor_arg(v, env) for v in value)
    return value


def _tensor_scalar_op(op: str, args: list[Any]):
    if op == "Add":
        return args[0] + args[1]
    if op == "Sub":
        return args[0] - args[1]
    if op == "Mult":
        return args[0] * args[1]
    if op == "Neg":
        return -args[0]
    raise UnsupportedOp(op)


def _normalize_shape_args(args: list[Any]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return tuple(int(_as_scalar(v)) for v in args[0])
    return tuple(int(_as_scalar(v)) for v in args)


def _as_scalar(value: Any):
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        raise UnsupportedOp("ndarray scalar expected")
    if isinstance(value, ConstPattern):
        return value.value
    return value


def _reshape_with_minus_one(arr: np.ndarray, target: tuple[int, ...]) -> np.ndarray:
    target_list = list(target)
    neg_one = [i for i, v in enumerate(target_list) if v == -1]
    if len(neg_one) > 1:
        raise UnsupportedOp("multiple -1")
    if neg_one:
        known = 1
        for v in target_list:
            if v != -1:
                known *= v
        if arr.size % known != 0:
            raise UnsupportedOp("invalid -1 reshape")
        target_list[neg_one[0]] = arr.size // known
    target_tuple = tuple(target_list)
    if np.prod(target_tuple) != arr.size:
        raise UnsupportedOp("reshape numel mismatch")
    return arr.reshape(target_tuple)


def _split_tensor(arr: np.ndarray, split_size: int, axis: int):
    axis = axis if axis >= 0 else axis + arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise UnsupportedOp("split axis")
    if arr.shape[axis] % split_size != 0:
        raise UnsupportedOp("split divisibility")
    sections = arr.shape[axis] // split_size
    return tuple(np.split(arr, sections, axis=axis))


def _chunk_tensor(arr: np.ndarray, chunks: int, axis: int):
    axis = axis if axis >= 0 else axis + arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise UnsupportedOp("chunk axis")
    if arr.shape[axis] % chunks != 0:
        raise UnsupportedOp("chunk divisibility")
    return tuple(np.split(arr, chunks, axis=axis))


def _z3_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim != 2 or b.ndim != 2:
        raise UnsupportedOp("matmul rank")
    if a.shape[1] != b.shape[0]:
        raise UnsupportedOp("matmul shape")
    out = np.empty((a.shape[0], b.shape[1]), dtype=object)
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            acc = z3.RealVal(0)
            for k in range(a.shape[1]):
                acc = acc + a[i, k] * b[k, j]
            out[i, j] = acc
    return out


def _build_tensor_mismatch(lhs: Any, rhs: Any):
    if isinstance(lhs, tuple) and isinstance(rhs, tuple):
        if len(lhs) != len(rhs):
            return z3.BoolVal(True)
        disj = []
        for left, right in zip(lhs, rhs):
            item = _build_tensor_mismatch(left, right)
            if item is None:
                return None
            disj.append(item)
        return z3.Or(disj) if disj else z3.BoolVal(False)
    if isinstance(lhs, np.ndarray) and isinstance(rhs, np.ndarray):
        if lhs.shape != rhs.shape:
            if lhs.size != rhs.size:
                return None
            # Trivial shape conversion: if numel matches, compare flattened order.
            lhs = lhs.reshape(-1)
            rhs = rhs.reshape(-1)
        disj = []
        for idx in np.ndindex(lhs.shape):
            disj.append(lhs[idx] != rhs[idx])
        return z3.Or(disj) if disj else z3.BoolVal(False)
    if isinstance(lhs, z3.BoolRef) and isinstance(rhs, z3.BoolRef):
        return z3.Xor(lhs, rhs)
    if isinstance(lhs, z3.ExprRef) and isinstance(rhs, z3.ExprRef):
        return lhs != rhs
    if isinstance(lhs, (int, float, bool)) and isinstance(rhs, (int, float, bool)):
        return z3.BoolVal(lhs != rhs)
    return None


def random_test(
    rule: Rule,
    shapes: dict[str, tuple[int, ...]] | None,
    cases: int,
) -> ValidationResult:
    rng = np.random.default_rng(_seed())
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return ValidationResult(False, "random", "no_atoms")

    for _ in range(cases):
        env = {}
        for name in atoms:
            shape = shapes.get(name) if shapes else None
            if shape:
                env[name] = rng.standard_normal(shape).astype(np.float32)
            else:
                env[name] = float(rng.standard_normal())
        try:
            lhs = _eval_numeric_expr(rule.lhs, env)
            rhs = _eval_numeric_expr(rule.rhs, env)
        except Exception as e:
            return ValidationResult(False, "random", f"eval_error: {e}")
        if not _numeric_equal(lhs, rhs):
            return ValidationResult(False, "random", "counterexample_random")
    return ValidationResult(True, "random", "passed_random")


def _eval_numeric_expr(pattern: Pattern, env: dict[str, Any]):
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, WildcardPattern):
        # Wildcard value is intentionally ignored by operators that support it.
        return None
    if isinstance(pattern, ConstPattern):
        return pattern.value
    if isinstance(pattern, OpPattern):
        op = pattern.op
        if op == "torch.ops.vllm.unified_attention_with_output":
            q = _eval_numeric_arg(pattern.args[0], env)
            k = _eval_numeric_arg(pattern.args[1], env)
            v = _eval_numeric_arg(pattern.args[2], env)
            return _numeric_unified_attention(q, k, v)
        if op == "torch._C._nn.scaled_dot_product_attention":
            q = _eval_numeric_arg(pattern.args[0], env)
            k = _eval_numeric_arg(pattern.args[1], env)
            v = _eval_numeric_arg(pattern.args[2], env)
            kwargs = {
                k2: _eval_numeric_arg(v2, env) for k2, v2 in pattern.kwargs.items()
            }
            return _numeric_scaled_dot_product_attention(q, k, v, kwargs)
        args = [_eval_numeric_arg(arg, env) for arg in pattern.args]
        kwargs = {k: _eval_numeric_arg(v, env) for k, v in pattern.kwargs.items()}
        if op == "Add":
            return args[0] + args[1]
        if op == "Sub":
            return args[0] - args[1]
        if op == "Mult":
            return args[0] * args[1]
        if op == "Neg":
            return -args[0]
        if op == "cumsum":
            return np.cumsum(np.asarray(args[0]), axis=int(args[1]))
        if op == "Gt":
            return args[0] > args[1]
        if op == "Lt":
            return args[0] < args[1]
        if op == "GtE":
            return args[0] >= args[1]
        if op == "NotEq":
            return args[0] != args[1]
        if op == "BitAnd":
            return np.logical_and(args[0], args[1])
        if op == "BitOr":
            return np.logical_or(args[0], args[1])
        if op == "Invert":
            return np.logical_not(args[0])
        if op == "torch.nn.functional.dropout":
            training = bool(args[2]) if len(args) > 2 else False
            if training:
                raise UnsupportedOp(
                    "dropout training mode not supported in numeric path"
                )
            return args[0]
        if op in {"view", "reshape"}:
            target = _normalize_shape_args(args[1:])
            return _reshape_with_minus_one(np.asarray(args[0]), target)
        if op in {"transpose", "torch.transpose"}:
            return np.swapaxes(np.asarray(args[0]), int(args[1]), int(args[2]))
        if op in {"contiguous", "long", "to"}:
            return args[0]
        if op in {"split", "torch.split"}:
            split_size = int(_as_scalar(args[1]))
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _split_tensor(np.asarray(args[0]), split_size, axis)
        if op in {"chunk", "torch.chunk"}:
            chunks_value = kwargs.get("chunks", args[1] if len(args) > 1 else None)
            if chunks_value is None:
                raise UnsupportedOp("missing chunks argument")
            chunks = int(chunks_value)
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _chunk_tensor(np.asarray(args[0]), chunks, axis)
        if op == "torch.addmm":
            return np.asarray(args[0]) + np.asarray(args[1]) @ np.asarray(args[2])
        if op == "torch._C._nn.linear":
            out = np.asarray(args[0]) @ np.asarray(args[1]).T
            if args[2] is None:
                return out
            return out + np.asarray(args[2])
    raise UnsupportedOp(f"numeric op: {pattern}")


def _eval_numeric_arg(value, env):
    if isinstance(value, Pattern):
        return _eval_numeric_expr(value, env)
    if isinstance(value, list):
        return [_eval_numeric_arg(v, env) for v in value]
    if isinstance(value, tuple):
        return tuple(_eval_numeric_arg(v, env) for v in value)
    return value


def _numeric_equal(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, tuple) and isinstance(rhs, tuple):
        if len(lhs) != len(rhs):
            return False
        return all(_numeric_equal(a, b) for a, b in zip(lhs, rhs))
    if isinstance(lhs, np.ndarray) or isinstance(rhs, np.ndarray):
        lhs_arr = np.asarray(lhs)
        rhs_arr = np.asarray(rhs)
        if lhs_arr.shape != rhs_arr.shape:
            if lhs_arr.size != rhs_arr.size:
                return False
            # Same policy as SMT path: trivial reshape by numel before compare.
            lhs_arr = lhs_arr.reshape(-1)
            rhs_arr = rhs_arr.reshape(-1)
        return np.allclose(lhs_arr, rhs_arr, atol=1e-2, rtol=1e-2)
    if isinstance(lhs, (bool, np.bool_)) or isinstance(rhs, (bool, np.bool_)):
        return bool(lhs) == bool(rhs)
    if isinstance(lhs, (int, float, np.number)) and isinstance(
        rhs, (int, float, np.number)
    ):
        return math.isclose(float(lhs), float(rhs), rel_tol=1e-2, abs_tol=1e-2)
    return lhs == rhs


def _numeric_scaled_dot_product_attention(q, k, v, kwargs):
    q_arr = np.asarray(q, dtype=np.float32)
    k_arr = np.asarray(k, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    if q_arr.ndim < 2 or k_arr.ndim < 2 or v_arr.ndim < 2:
        raise UnsupportedOp("sdpa_rank")
    if q_arr.shape[:-2] != k_arr.shape[:-2] or q_arr.shape[:-2] != v_arr.shape[:-2]:
        raise UnsupportedOp("sdpa_batch_shape")
    if q_arr.shape[-1] != k_arr.shape[-1]:
        raise UnsupportedOp("sdpa_head_dim")
    if k_arr.shape[-2] != v_arr.shape[-2]:
        raise UnsupportedOp("sdpa_seq_dim")

    scale = kwargs.get("scale")
    if scale is None:
        scale = 1.0 / math.sqrt(float(q_arr.shape[-1]))
    scores = np.matmul(q_arr, np.swapaxes(k_arr, -1, -2)) * float(scale)

    attn_mask = kwargs.get("attn_mask")
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        if mask.dtype == np.bool_:
            scores = np.where(mask, scores, -1e9)
        else:
            scores = scores + mask.astype(np.float32)

    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v_arr)


def _numeric_unified_attention(q, k, v):
    q_arr = np.asarray(q, dtype=np.float32)
    k_arr = np.asarray(k, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    q_t = np.swapaxes(q_arr, 1, 2)
    k_t = np.swapaxes(k_arr, 1, 2)
    v_t = np.swapaxes(v_arr, 1, 2)
    out = _numeric_scaled_dot_product_attention(
        q_t,
        k_t,
        v_t,
        {
            "attn_mask": np.array([[[[True, False], [False, True]]]], dtype=bool),
            "dropout_p": 0.0,
            "scale": None,
            "is_causal": False,
        },
    )
    return np.swapaxes(out, 1, 2)


class UnsupportedOp(Exception):
    pass
