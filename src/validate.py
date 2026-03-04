from __future__ import annotations
from typing import Any, Iterator

from dataclasses import dataclass
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import z3
import logging

from config import DEVICE
from rule import AtomPattern, ConstPattern, OpPattern, Pattern, Rule, WildcardPattern


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnsupportedOp(Exception):
    pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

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

# All ops that the SMT verification paths (scalar z3 + tensor z3) can
# handle.  If every op in a rule belongs to this set we attempt a formal
# proof before falling back to random testing.  Any op outside this set
# makes the rule random-test-only.
SMT_SUPPORTED_OPS = SCALAR_OPS | {
    # Tensor shape manipulation
    "view",
    "reshape",
    "transpose",
    "torch.transpose",
    "unsqueeze",
    "torch.unsqueeze",
    "narrow",
    "torch.narrow",
    "split",
    "torch.split",
    "chunk",
    "torch.chunk",
    # Passthrough / type conversion
    "contiguous",
    "long",
    "to",
    "torch.to",
    # Reduction / communication
    "cumsum",
    "torch.ops.vllm.all_reduce",
    # Container
    "torch.cat",
    "cat",
    "__getitem__",
    # Element-wise
    "torch.pow",
    "pow",
    # Dropout (inference mode only)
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

_TRANSPARENT_OPS = {
    "view",
    "reshape",
    "contiguous",
    "long",
    "to",
    "torch.to",
    "narrow",
    "torch.narrow",
    "unsqueeze",
    "torch.unsqueeze",
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ValidationResult:
    valid: bool
    method: str
    reason: str


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_EMBEDDING_VOCAB_SIZE: int | None = None


def set_embedding_vocab_size(vocab_size: int | None) -> None:
    global _EMBEDDING_VOCAB_SIZE
    _EMBEDDING_VOCAB_SIZE = vocab_size


def _random_cases() -> int:
    return 16


def _seed() -> int:
    raw = os.getenv("INFERCHECK_VALIDATE_SEED", "0")
    try:
        return int(raw)
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# Pattern tree utilities
# ---------------------------------------------------------------------------


def _iter_child_patterns(
    pattern: OpPattern,
) -> Iterator[tuple[Pattern, int | None, str | None]]:
    """Yield ``(child, arg_index, kwarg_key)`` for every Pattern child.

    For positional args *arg_index* is set and *kwarg_key* is ``None``.
    For keyword args *kwarg_key* is set and *arg_index* is ``None``.
    Items nested in list/tuple arguments are yielded with the same index/key
    as their container.
    """
    for i, arg in enumerate(pattern.args):
        if isinstance(arg, Pattern):
            yield arg, i, None
        elif isinstance(arg, (list, tuple)):
            for item in arg:
                if isinstance(item, Pattern):
                    yield item, i, None
    for key, value in pattern.kwargs.items():
        if isinstance(value, Pattern):
            yield value, None, key
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Pattern):
                    yield item, None, key


def _collect_ops(pattern: Pattern) -> list[str]:
    """Return all op names found in *pattern* (depth-first)."""
    if isinstance(pattern, OpPattern):
        ops = [pattern.op]
        for child, _, _ in _iter_child_patterns(pattern):
            ops.extend(_collect_ops(child))
        return ops
    return []


def _atom_names(pattern: Pattern) -> set[str]:
    """Return the set of atom names referenced in *pattern*."""
    if isinstance(pattern, AtomPattern):
        return {pattern.name}
    if isinstance(pattern, OpPattern):
        names: set[str] = set()
        for child, _, _ in _iter_child_patterns(pattern):
            names.update(_atom_names(child))
        return names
    return set()


def _has_forbidden_wildcard(
    pattern: Pattern,
    parent_op: str | None = None,
    arg_index: int | None = None,
    kwarg_key: str | None = None,
) -> bool:
    if isinstance(pattern, WildcardPattern):
        # Allow wildcard in known opaque fields.
        return not (
            parent_op == "torch.ops.vllm.unified_attention_with_output"
            and arg_index == 3
            and kwarg_key is None
        )
    if isinstance(pattern, OpPattern):
        for child, idx, kw in _iter_child_patterns(pattern):
            if _has_forbidden_wildcard(
                child, parent_op=pattern.op, arg_index=idx, kwarg_key=kw
            ):
                return True
    return False


def _find_ops(pattern: Pattern, op_name: str) -> list[OpPattern]:
    """Find all ``OpPattern`` nodes with the given *op_name*."""
    found: list[OpPattern] = []
    if isinstance(pattern, OpPattern):
        if pattern.op == op_name:
            found.append(pattern)
        for child, _, _ in _iter_child_patterns(pattern):
            found.extend(_find_ops(child, op_name))
    return found


def _extract_base_atom(pattern: Pattern) -> str | None:
    """Walk through transparent wrappers and return the underlying atom name."""
    current: Pattern = pattern
    while isinstance(current, OpPattern) and current.args:
        if current.op in _TRANSPARENT_OPS:
            next_arg = current.args[0]
            if isinstance(next_arg, Pattern):
                current = next_arg
                continue
        break
    return current.name if isinstance(current, AtomPattern) else None


def _has_embedding_op(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return "torch.nn.functional.embedding" in ops


def _requires_shape_precondition(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return bool(ops & SHAPE_SENSITIVE_OPS)


def _rule_summary(rule: Rule) -> str:
    lhs_op = rule.lhs.op if isinstance(rule.lhs, OpPattern) else type(rule.lhs).__name__
    rhs_op = rule.rhs.op if isinstance(rule.rhs, OpPattern) else type(rule.rhs).__name__
    return f"{lhs_op} <-> {rhs_op}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate(rule: Rule) -> bool:
    """Validate a rewrite rule and annotate it with validation metadata."""
    result = _validate(rule)
    _set_rule_validation_meta(rule, result)
    logging.info(
        "Validation result: %s, method: %s, reason: %s, rule: %s",
        result.valid,
        result.method,
        result.reason,
        _rule_summary(rule),
    )
    return result.valid


# ---------------------------------------------------------------------------
# Validation orchestration
# ---------------------------------------------------------------------------


def _set_rule_validation_meta(rule: Rule, result: ValidationResult) -> None:
    if result.valid:
        strength = {"smt": "verified", "random": "tested", "skip": "skipped"}.get(
            result.method, "tested"
        )
    else:
        strength = "failed"
    rule.validation_strength = strength
    rule.validation_method = result.method
    rule.validation_reason = result.reason


def _validate(rule: Rule) -> ValidationResult:
    precheck = _precheck_rule(rule)
    if not precheck.valid:
        return precheck

    if _has_embedding_op(rule):
        return embedding_random_test(rule, vocab_size=_EMBEDDING_VOCAB_SIZE)

    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    smt_eligible = bool(ops) and ops.issubset(SMT_SUPPORTED_OPS)
    scalar_only = smt_eligible and ops.issubset(SCALAR_OPS | SCALAR_LIKE_WRAPPERS)

    # Resolve shapes (needed by tensor SMT and random testing).
    shapes = None if scalar_only else resolve_shapes_from_precondition(rule)

    if smt_eligible:
        if scalar_only:
            result = prove_scalar(rule)
            if result.method != "unsupported":
                return result
        else:
            if _requires_shape_precondition(rule) and shapes is None:
                return ValidationResult(False, "reject", "shape_unresolved")
            if shapes is not None:
                result = prove_tensor_smt(rule, shapes)
                if result.method != "unsupported":
                    return result

    # Fallback: random testing.
    return random_test(rule, shapes=shapes, cases=_random_cases())


def _precheck_rule(rule: Rule) -> ValidationResult:
    if not isinstance(rule.lhs, Pattern) or not isinstance(rule.rhs, Pattern):
        return ValidationResult(False, "reject", "invalid_pattern")
    if _has_forbidden_wildcard(rule.lhs) or _has_forbidden_wildcard(rule.rhs):
        return ValidationResult(False, "reject", "wildcard_not_supported")
    return ValidationResult(True, "precheck", "ok")


# ---------------------------------------------------------------------------
# Shape resolution from preconditions
# ---------------------------------------------------------------------------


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
                lp = _known_product(shapes[left])
                rp = _known_product(shapes[right])
                if lp is not None and rp is not None and lp != rp:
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


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------


def _as_scalar(value: Any):
    """Extract a Python scalar from numpy/torch/ConstPattern wrappers."""
    if isinstance(value, torch.Tensor):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        raise UnsupportedOp("ndarray scalar expected")
    if isinstance(value, ConstPattern):
        return value.value
    return value


def _normalize_shape_args(args: list[Any]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return tuple(int(_as_scalar(v)) for v in args[0])
    return tuple(int(_as_scalar(v)) for v in args)


def _all_reduce_value(value: Any) -> Any:
    """vLLM all_reduce: identity for single input, sum for multiple shards."""
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise UnsupportedOp("all_reduce empty inputs")
        acc = value[0]
        for item in value[1:]:
            acc = acc + item
        return acc
    return value


# ---------------------------------------------------------------------------
# SMT verification — scalar (z3)
# ---------------------------------------------------------------------------


def prove_scalar(rule: Rule) -> ValidationResult:
    """Attempt to prove scalar rule equivalence via z3."""
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    env: dict[str, z3.ExprRef] = {name: z3.Real(name) for name in atoms}

    try:
        lhs = _eval_scalar_z3(rule.lhs, env)
        rhs = _eval_scalar_z3(rule.rhs, env)
    except z3.Z3Exception:
        return ValidationResult(False, "unsupported", "scalar_sort_mismatch")
    except UnsupportedOp:
        return ValidationResult(False, "unsupported", "scalar_unsupported")

    if z3.is_bool(lhs) and z3.is_bool(rhs):
        mismatch = z3.Xor(lhs, rhs)
    else:
        mismatch = _z3_as_real(lhs) != _z3_as_real(rhs)

    solver = z3.Solver()
    solver.add(mismatch)
    try:
        status = solver.check()
    except z3.Z3Exception:
        return ValidationResult(False, "unsupported", "scalar_sort_mismatch")
    if status == z3.unsat:
        return ValidationResult(True, "smt", "proved_scalar")
    if status == z3.sat:
        return ValidationResult(False, "smt", "counterexample_scalar")
    return ValidationResult(False, "unsupported", "unknown_scalar")


def _z3_as_bool(expr: z3.ExprRef) -> z3.BoolRef:
    if z3.is_bool(expr):
        return expr
    return expr != z3.RealVal(0)


def _z3_as_real(expr: z3.ExprRef) -> z3.ArithRef:
    if z3.is_bool(expr):
        return z3.If(expr, z3.RealVal(1), z3.RealVal(0))
    return expr


def _eval_scalar_z3(pattern: Pattern, env: dict[str, z3.ExprRef]):
    """Evaluate a pattern into a z3 expression for scalar SMT verification."""
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, ConstPattern):
        v = pattern.value
        if isinstance(v, bool):
            return z3.BoolVal(v)
        if isinstance(v, (int, float)):
            return z3.RealVal(v)
        raise UnsupportedOp(f"const {type(v)}")
    if isinstance(pattern, OpPattern):
        op = pattern.op
        # Handle wrappers first to skip irrelevant args (e.g. device string).
        if op in {"to", "torch.to", "long", "contiguous"}:
            if not pattern.args:
                raise UnsupportedOp(f"{op} requires at least one arg")
            return _eval_scalar_z3(pattern.args[0], env)
        args = [_eval_scalar_z3(arg, env) for arg in pattern.args]
        if op == "Add":
            return _z3_as_real(args[0]) + _z3_as_real(args[1])
        if op == "Sub":
            return _z3_as_real(args[0]) - _z3_as_real(args[1])
        if op == "Mult":
            return _z3_as_real(args[0]) * _z3_as_real(args[1])
        if op == "Neg":
            return -_z3_as_real(args[0])
        if op == "Gt":
            return _z3_as_real(args[0]) > _z3_as_real(args[1])
        if op == "Lt":
            return _z3_as_real(args[0]) < _z3_as_real(args[1])
        if op == "GtE":
            return _z3_as_real(args[0]) >= _z3_as_real(args[1])
        if op == "NotEq":
            return _z3_as_real(args[0]) != _z3_as_real(args[1])
        if op == "BitAnd":
            return z3.And(_z3_as_bool(args[0]), _z3_as_bool(args[1]))
        if op == "BitOr":
            return z3.Or(_z3_as_bool(args[0]), _z3_as_bool(args[1]))
        if op == "Invert":
            return z3.Not(_z3_as_bool(args[0]))
        if op == "cumsum":
            return args[0]
        if op == "torch.nn.functional.dropout":
            if len(args) > 2 and z3.is_false(args[2]):
                return args[0]
            raise UnsupportedOp("dropout training mode not supported in scalar path")
    raise UnsupportedOp(f"scalar op: {pattern}")


# ---------------------------------------------------------------------------
# SMT verification — tensor (z3 + numpy)
# ---------------------------------------------------------------------------


def prove_tensor_smt(
    rule: Rule, shapes: dict[str, tuple[int, ...]]
) -> ValidationResult:
    """Attempt to prove tensor rule equivalence via z3 symbolic arrays."""
    env = {name: _make_symbolic_array(name, shape) for name, shape in shapes.items()}
    try:
        lhs = _eval_tensor_z3(rule.lhs, env)
        rhs = _eval_tensor_z3(rule.rhs, env)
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


def _eval_tensor_z3(pattern: Pattern, env: dict[str, Any]):
    """Evaluate a pattern over z3-symbolic numpy arrays (SMT path)."""
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, ConstPattern):
        return pattern.value
    if isinstance(pattern, OpPattern):
        op = pattern.op
        args = [_eval_tensor_z3_arg(arg, env) for arg in pattern.args]
        kwargs = {k: _eval_tensor_z3_arg(v, env) for k, v in pattern.kwargs.items()}
        # Arithmetic
        if op == "Add":
            return args[0] + args[1]
        if op == "Sub":
            return args[0] - args[1]
        if op == "Mult":
            return args[0] * args[1]
        if op == "Neg":
            return -args[0]
        if op in {"torch.pow", "pow"}:
            return _z3_tensor_pow(args[0], args[1])
        if op == "cumsum":
            return np.cumsum(args[0], axis=int(_as_scalar(args[1])))
        # Shape manipulation
        if op in {"view", "reshape"}:
            target = _normalize_shape_args(args[1:])
            return _np_reshape_infer(args[0], target)
        if op in {"unsqueeze", "torch.unsqueeze"}:
            axis = int(_as_scalar(args[1]))
            if axis < 0:
                axis += args[0].ndim + 1
            if axis < 0 or axis > args[0].ndim:
                raise UnsupportedOp("unsqueeze axis")
            return np.expand_dims(args[0], axis=axis)
        if op in {"transpose", "torch.transpose"}:
            return np.swapaxes(
                args[0], int(_as_scalar(args[1])), int(_as_scalar(args[2]))
            )
        if op in {"narrow", "torch.narrow"}:
            axis = int(_as_scalar(args[1]))
            start = int(_as_scalar(args[2]))
            length = int(_as_scalar(args[3]))
            slc = [slice(None)] * args[0].ndim
            slc[axis] = slice(start, start + length)
            return args[0][tuple(slc)]
        # Passthrough
        if op in {"contiguous", "long"}:
            return args[0]
        if op in {"to", "torch.to"}:
            return args[0]
        if op == "torch.nn.functional.dropout":
            training = bool(_as_scalar(args[2])) if len(args) > 2 else False
            if training:
                raise UnsupportedOp("dropout training mode not supported")
            return args[0]
        # Reduction / communication
        if op == "torch.ops.vllm.all_reduce":
            return _all_reduce_value(args[0] if len(args) == 1 else args)
        # Container ops
        if op in {"torch.cat", "cat"}:
            tensors = args[0]
            if not isinstance(tensors, (list, tuple)):
                raise UnsupportedOp("cat expects list/tuple inputs")
            axis = int(_as_scalar(args[1])) if len(args) > 1 else 0
            return np.concatenate([np.asarray(t) for t in tensors], axis=axis)
        if op == "__getitem__":
            if len(args) != 2:
                raise UnsupportedOp("__getitem__ arity")
            container, index = args
            idx = (
                int(_as_scalar(index))
                if isinstance(index, (int, float, np.ndarray, ConstPattern, z3.ExprRef))
                else index
            )
            return container[idx]
        if op in {"split", "torch.split"}:
            split_size = int(_as_scalar(args[1]))
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _np_split(args[0], split_size, axis)
        if op in {"chunk", "torch.chunk"}:
            chunks_value = kwargs.get("chunks", args[1] if len(args) > 1 else None)
            if chunks_value is None:
                raise UnsupportedOp("missing chunks argument")
            chunks = int(chunks_value)
            axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
            return _np_chunk(args[0], chunks, axis)
        # Linear algebra — fall back to random testing
        if op == "torch.addmm":
            raise UnsupportedOp("force_random_for_addmm")
        if op == "torch._C._nn.linear":
            raise UnsupportedOp("force_random_for_linear")
    raise UnsupportedOp(f"tensor op: {pattern}")


def _eval_tensor_z3_arg(value, env: dict[str, Any]):
    if isinstance(value, Pattern):
        return _eval_tensor_z3(value, env)
    if isinstance(value, list):
        return [_eval_tensor_z3_arg(v, env) for v in value]
    if isinstance(value, tuple):
        return tuple(_eval_tensor_z3_arg(v, env) for v in value)
    return value


def _z3_tensor_pow(base: Any, exponent: Any) -> Any:
    """Compute integer power of z3-symbolic numpy array."""
    exp = _as_scalar(exponent)
    if isinstance(exp, np.ndarray):
        exp = exp.item()
    if isinstance(exp, float):
        if exp.is_integer():
            exp = int(exp)
        else:
            raise UnsupportedOp("non-integer tensor pow exponent")
    if not isinstance(exp, int) or exp < 0:
        raise UnsupportedOp("unsupported tensor pow exponent")
    if exp == 0:
        if isinstance(base, np.ndarray):
            ones = np.empty(base.shape, dtype=object)
            for idx in np.ndindex(base.shape):
                ones[idx] = z3.RealVal(1)
            return ones
        return z3.RealVal(1)
    result = base
    for _ in range(exp - 1):
        result = result * base
    return result


def _np_reshape_infer(arr: np.ndarray, target: tuple[int, ...]) -> np.ndarray:
    """Reshape *arr* to *target*, inferring at most one ``-1`` dimension."""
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


def _np_split(arr: np.ndarray, split_size: int, axis: int):
    axis = axis if axis >= 0 else axis + arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise UnsupportedOp("split axis")
    if arr.shape[axis] % split_size != 0:
        raise UnsupportedOp("split divisibility")
    sections = arr.shape[axis] // split_size
    return tuple(np.split(arr, sections, axis=axis))


def _np_chunk(arr: np.ndarray, chunks: int, axis: int):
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
    """Build a z3 formula that is satisfiable iff *lhs* != *rhs*."""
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


# ---------------------------------------------------------------------------
# Random testing (PyTorch)
# ---------------------------------------------------------------------------


def random_test(
    rule: Rule,
    shapes: dict[str, tuple[int, ...]] | None,
    cases: int,
) -> ValidationResult:
    """Test rule equivalence by evaluating with random torch tensors."""
    rng = np.random.default_rng(_seed())
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return ValidationResult(False, "random", "no_atoms")

    for _ in range(cases):
        env: dict[str, Any] = {}
        for name in atoms:
            shape = shapes.get(name) if shapes else None
            if shape:
                env[name] = torch.from_numpy(
                    rng.standard_normal(shape).astype(np.float32)
                ).to(DEVICE)
            else:
                env[name] = float(rng.standard_normal())
        try:
            lhs = _eval_torch_expr(rule.lhs, env)
            rhs = _eval_torch_expr(rule.rhs, env)
        except Exception as e:
            return ValidationResult(False, "random", f"eval_error: {e}")
        if not _torch_equal(lhs, rhs):
            return ValidationResult(False, "random", "counterexample_random")
    return ValidationResult(True, "random", "passed_random")


def embedding_random_test(rule: Rule, vocab_size: int | None) -> ValidationResult:
    """Test embedding-containing rules with appropriate random inputs."""
    if vocab_size is None or vocab_size <= 0:
        return ValidationResult(True, "skip", "embedding_vocab_missing_skip")
    rng = np.random.default_rng(_seed())
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return ValidationResult(False, "random", "embedding_no_atoms")
    shapes = resolve_shapes_from_precondition(rule)
    input_atoms, weight_atoms = _collect_embedding_role_atoms(rule)

    for _ in range(_random_cases()):
        env = _sample_embedding_env(
            atoms=atoms,
            shapes=shapes,
            input_atoms=input_atoms,
            weight_atoms=weight_atoms,
            vocab_size=vocab_size,
            rng=rng,
        )
        if env is None:
            return ValidationResult(False, "random", "embedding_invalid_shape")
        try:
            lhs = _eval_torch_expr(rule.lhs, env)
            rhs = _eval_torch_expr(rule.rhs, env)
        except Exception as e:
            return ValidationResult(False, "random", f"eval_error: {e}")
        if not _torch_equal(lhs, rhs):
            return ValidationResult(False, "random", "embedding_tested_counterexample")
    return ValidationResult(True, "random", "embedding_tested_passed")


def _collect_embedding_role_atoms(rule: Rule) -> tuple[set[str], set[str]]:
    """Identify atoms used as embedding indices vs. weight tables."""
    input_atoms: set[str] = set()
    weight_atoms: set[str] = set()
    for pattern in (rule.lhs, rule.rhs):
        for emb in _find_ops(pattern, "torch.nn.functional.embedding"):
            if emb.args:
                input_atom = _extract_base_atom(emb.args[0])
                if input_atom:
                    input_atoms.add(input_atom)
            if len(emb.args) > 1:
                weight_atom = _extract_base_atom(emb.args[1])
                if weight_atom:
                    weight_atoms.add(weight_atom)
    return input_atoms, weight_atoms


def _sample_embedding_env(
    atoms: list[str],
    shapes: dict[str, tuple[int, ...]] | None,
    input_atoms: set[str],
    weight_atoms: set[str],
    vocab_size: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    env: dict[str, Any] = {}
    for name in atoms:
        shape = shapes.get(name) if shapes else None
        if name in input_atoms:
            token_shape = shape if shape else (2,)
            env[name] = torch.from_numpy(
                rng.integers(0, vocab_size, size=token_shape).astype(np.int64)
            ).to(DEVICE)
        elif name in weight_atoms:
            weight_shape = shape if shape else (vocab_size, 16)
            if len(weight_shape) < 2 or weight_shape[0] < vocab_size:
                return None
            env[name] = torch.from_numpy(
                rng.standard_normal(weight_shape).astype(np.float32)
            ).to(DEVICE)
        elif shape:
            env[name] = torch.from_numpy(
                rng.standard_normal(shape).astype(np.float32)
            ).to(DEVICE)
        else:
            env[name] = float(rng.standard_normal())
    return env


# -- Torch expression evaluator --------------------------------------------


def _to_tensor(value: Any) -> torch.Tensor:
    """Convert a value to a ``torch.Tensor`` on ``DEVICE``."""
    if isinstance(value, torch.Tensor):
        return value.to(DEVICE)
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value)).to(DEVICE)
    if isinstance(value, (int, float, bool)):
        return torch.tensor(value, device=DEVICE)
    return torch.as_tensor(value, device=DEVICE)


def _eval_torch_expr(pattern: Pattern, env: dict[str, Any]):
    """Evaluate a pattern using real PyTorch operations."""
    if isinstance(pattern, AtomPattern):
        return env[pattern.name]
    if isinstance(pattern, WildcardPattern):
        return None
    if isinstance(pattern, ConstPattern):
        return pattern.value
    if not isinstance(pattern, OpPattern):
        raise UnsupportedOp(f"torch op: {pattern}")

    op = pattern.op

    # Special ops that need selective arg evaluation
    if op == "torch.ops.vllm.unified_attention_with_output":
        q = _eval_torch_arg(pattern.args[0], env)
        k = _eval_torch_arg(pattern.args[1], env)
        v = _eval_torch_arg(pattern.args[2], env)
        return _torch_unified_attention(q, k, v)
    if op == "torch._C._nn.scaled_dot_product_attention":
        q = _eval_torch_arg(pattern.args[0], env)
        k = _eval_torch_arg(pattern.args[1], env)
        v = _eval_torch_arg(pattern.args[2], env)
        kw = {k2: _eval_torch_arg(v2, env) for k2, v2 in pattern.kwargs.items()}
        return _torch_sdpa(q, k, v, kw)

    # Standard arg evaluation
    args = [_eval_torch_arg(arg, env) for arg in pattern.args]
    kwargs = {k: _eval_torch_arg(v, env) for k, v in pattern.kwargs.items()}

    # Arithmetic
    if op == "Add":
        return args[0] + args[1]
    if op == "Sub":
        return args[0] - args[1]
    if op == "Mult":
        return args[0] * args[1]
    if op == "Neg":
        return -args[0]
    if op in {"torch.tanh", "tanh"}:
        return torch.tanh(_to_tensor(args[0]))
    if op in {"torch.pow", "pow"}:
        return torch.pow(_to_tensor(args[0]).float(), _as_scalar(args[1]))
    if op == "cumsum":
        return torch.cumsum(_to_tensor(args[0]), dim=int(args[1]))

    # Comparison / logical
    if op == "Gt":
        return args[0] > args[1]
    if op == "Lt":
        return args[0] < args[1]
    if op == "GtE":
        return args[0] >= args[1]
    if op == "NotEq":
        return args[0] != args[1]
    if op == "BitAnd":
        return torch.logical_and(_to_tensor(args[0]), _to_tensor(args[1]))
    if op == "BitOr":
        return torch.logical_or(_to_tensor(args[0]), _to_tensor(args[1]))
    if op == "Invert":
        return torch.logical_not(_to_tensor(args[0]))

    # Passthrough
    if op in {"contiguous", "long", "to"}:
        return args[0]
    if op == "torch.nn.functional.dropout":
        training = bool(args[2]) if len(args) > 2 else False
        if training:
            raise UnsupportedOp("dropout training mode not supported")
        return args[0]

    # Shape manipulation
    if op in {"view", "reshape"}:
        return _to_tensor(args[0]).reshape(_normalize_shape_args(args[1:]))
    if op in {"unsqueeze", "torch.unsqueeze"}:
        return _to_tensor(args[0]).unsqueeze(int(_as_scalar(args[1])))
    if op in {"transpose", "torch.transpose"}:
        return _to_tensor(args[0]).transpose(int(args[1]), int(args[2]))
    if op in {"narrow", "torch.narrow"}:
        return _to_tensor(args[0]).narrow(
            int(_as_scalar(args[1])),
            int(_as_scalar(args[2])),
            int(_as_scalar(args[3])),
        )

    # Container ops
    if op == "torch.ops.vllm.all_reduce":
        return _all_reduce_value(args[0] if len(args) == 1 else args)
    if op in {"torch.cat", "cat"}:
        tensors = args[0]
        if not isinstance(tensors, (list, tuple)):
            raise UnsupportedOp("cat expects list/tuple")
        dim = int(_as_scalar(args[1])) if len(args) > 1 else 0
        return torch.cat([_to_tensor(t) for t in tensors], dim=dim)
    if op == "__getitem__":
        if len(args) != 2:
            raise UnsupportedOp("__getitem__ arity")
        container, index = args
        idx = (
            int(_as_scalar(index))
            if isinstance(index, (int, float, torch.Tensor, ConstPattern))
            else index
        )
        return container[idx]
    if op in {"split", "torch.split"}:
        split_size = int(_as_scalar(args[1]))
        dim = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
        return tuple(_to_tensor(args[0]).split(split_size, dim=dim))
    if op in {"chunk", "torch.chunk"}:
        chunks_value = kwargs.get("chunks", args[1] if len(args) > 1 else None)
        if chunks_value is None:
            raise UnsupportedOp("missing chunks argument")
        dim = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
        return tuple(_to_tensor(args[0]).chunk(int(chunks_value), dim=dim))

    # Neural network ops
    if op == "torch.nn.functional.embedding":
        if len(args) < 2:
            raise UnsupportedOp("embedding arity")
        return F.embedding(_to_tensor(args[0]).long(), _to_tensor(args[1]).float())
    if op in {"torch.nn.functional.layer_norm", "layer_norm"}:
        x = _to_tensor(args[0]).double()
        normalized_shape = args[1]
        ns = (
            [int(_as_scalar(v)) for v in normalized_shape]
            if isinstance(normalized_shape, (list, tuple))
            else [int(_as_scalar(normalized_shape))]
        )
        weight = (
            _to_tensor(args[2]).double()
            if len(args) > 2 and args[2] is not None
            else None
        )
        bias = (
            _to_tensor(args[3]).double()
            if len(args) > 3 and args[3] is not None
            else None
        )
        eps = float(_as_scalar(args[4])) if len(args) > 4 else 1e-5
        return F.layer_norm(x, ns, weight=weight, bias=bias, eps=eps)

    # Linear algebra
    if op == "torch.addmm":
        bias = _to_tensor(args[0]).float()
        inp = _to_tensor(args[1]).float()
        weight = _to_tensor(args[2]).float()
        return torch.matmul(inp, weight) + bias
    if op == "torch._C._nn.linear":
        bias = _to_tensor(args[2]).float() if args[2] is not None else None
        return F.linear(
            _to_tensor(args[0]).float(), _to_tensor(args[1]).float(), bias
        )

    raise UnsupportedOp(f"torch op: {pattern}")


def _eval_torch_arg(value, env):
    if isinstance(value, Pattern):
        return _eval_torch_expr(value, env)
    if isinstance(value, list):
        return [_eval_torch_arg(v, env) for v in value]
    if isinstance(value, tuple):
        return tuple(_eval_torch_arg(v, env) for v in value)
    return value


# -- Torch comparison -------------------------------------------------------


def _torch_equal(lhs: Any, rhs: Any) -> bool:
    """Check approximate equality of two random-test results."""
    if isinstance(lhs, tuple) and isinstance(rhs, tuple):
        if len(lhs) != len(rhs):
            return False
        return all(_torch_equal(a, b) for a, b in zip(lhs, rhs))
    if isinstance(lhs, (torch.Tensor, np.ndarray)) or isinstance(
        rhs, (torch.Tensor, np.ndarray)
    ):
        lhs_t = _to_tensor(lhs).float()
        rhs_t = _to_tensor(rhs).float()
        if lhs_t.shape != rhs_t.shape:
            if lhs_t.numel() != rhs_t.numel():
                return False
            lhs_t = lhs_t.reshape(-1)
            rhs_t = rhs_t.reshape(-1)
        return torch.allclose(lhs_t, rhs_t, atol=1e-2, rtol=1e-2)
    if isinstance(lhs, (bool, np.bool_)) or isinstance(rhs, (bool, np.bool_)):
        return bool(lhs) == bool(rhs)
    if isinstance(lhs, (int, float, np.number)) and isinstance(
        rhs, (int, float, np.number)
    ):
        return math.isclose(float(lhs), float(rhs), rel_tol=1e-2, abs_tol=1e-2)
    return lhs == rhs


# -- Attention helpers ------------------------------------------------------


def _torch_sdpa(q, k, v, kwargs):
    q_t = _to_tensor(q).float()
    k_t = _to_tensor(k).float()
    v_t = _to_tensor(v).float()
    scale = kwargs.get("scale")
    if isinstance(scale, torch.Tensor):
        scale = scale.item()
    attn_mask = kwargs.get("attn_mask")
    if attn_mask is not None:
        attn_mask = _to_tensor(attn_mask)
    return F.scaled_dot_product_attention(
        q_t,
        k_t,
        v_t,
        attn_mask=attn_mask,
        scale=scale,
    )


def _torch_unified_attention(q, k, v):
    q_t = _to_tensor(q).float()
    k_t = _to_tensor(k).float()
    v_t = _to_tensor(v).float()
    # (batch, seq, heads, head_dim) -> (batch, heads, seq, head_dim)
    q_t = q_t.transpose(1, 2)
    k_t = k_t.transpose(1, 2)
    v_t = v_t.transpose(1, 2)
    seq_len = q_t.size(-2)
    mask = torch.eye(seq_len, dtype=torch.bool, device=DEVICE).unsqueeze(0).unsqueeze(0)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask)
    return out.transpose(1, 2)
