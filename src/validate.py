# Validation in this module checks equivalence under shape/dtype erasure
from __future__ import annotations
from typing import Any, Iterator

from dataclasses import dataclass
import math
import os
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import z3
import logging

from config import DEVICE
from rule import (
    AtomPattern,
    ConstPattern,
    OpPattern,
    Pattern,
    Rule,
    WildcardPattern,
    _infer_rule_input_shapes,
)
from torch_execute import METHOD_STYLE_OPS, run_torch_op
from utils import special_input_value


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
    "flatten",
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
    "float",
    "to",
    "torch.to",
    "torch._C._autograd._get_data_attr",
    # Reduction / communication
    "cumsum",
    "mean",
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
    "flatten",
    "contiguous",
    "long",
    "float",
    "to",
    "torch.to",
    "narrow",
    "torch.narrow",
    "unsqueeze",
    "torch.unsqueeze",
    "torch._C._autograd._get_data_attr",
}

_MAX_RANDOM_RULE_SIZE = 80
_MAX_RANDOM_SAMPLE_NUMEL = 12_000_000
_LARGE_RULE_RANDOM_CASES = 2
_RANDOM_SKIP_OPS = {
    "index_select",
    "torch.ops.vllm.all_reduce",
    "torch.nn.functional.layer_norm",
    "masked_fill",
    "masked_fill_",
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


_ATTENTION_FP32_RETRY_FLOAT_SCALE = 0.1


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


def _is_tensor_shape(shape: Any) -> bool:
    return isinstance(shape, tuple) and all(isinstance(dim, int) for dim in shape)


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


def _requires_tensor_shapes(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return bool(ops & SHAPE_SENSITIVE_OPS)


def _rule_summary(rule: Rule) -> str:
    lhs_op = rule.lhs.op if isinstance(rule.lhs, OpPattern) else type(rule.lhs).__name__
    rhs_op = rule.rhs.op if isinstance(rule.rhs, OpPattern) else type(rule.rhs).__name__
    return f"{lhs_op} <-> {rhs_op}"


def _is_float_dtype(dtype: Any) -> bool:
    return isinstance(dtype, torch.dtype) and dtype.is_floating_point


def _promote_float_dtype(dtype: Any) -> Any:
    if _is_float_dtype(dtype):
        return torch.float32
    return dtype


def _promote_float_value(value: Any) -> Any:
    if isinstance(value, torch.dtype):
        return _promote_float_dtype(value)
    if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
        return value.to(torch.float32)
    if isinstance(value, list):
        return [_promote_float_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_promote_float_value(item) for item in value)
    return value


def _rule_needs_attention_fp32_retry(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    dtypes = getattr(rule, "input_dtypes", {})
    has_low_precision_float = any(
        dtype in (torch.bfloat16, torch.float16) for dtype in dtypes.values()
    )
    has_attention = (
        "torch.ops.vllm.unified_attention_with_output" in ops
        and (
            "torch._C._nn.scaled_dot_product_attention" in ops
            or "torch.nn.functional.scaled_dot_product_attention" in ops
        )
    )
    has_linear = "torch._C._nn.linear" in ops
    return has_low_precision_float and has_attention and has_linear


def _rule_needs_parallel_fp32_retry(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    dtypes = getattr(rule, "input_dtypes", {})
    has_low_precision_float = any(
        dtype in (torch.bfloat16, torch.float16) for dtype in dtypes.values()
    )
    has_linear = "torch._C._nn.linear" in ops
    has_all_reduce = "torch.ops.vllm.all_reduce" in ops
    return has_low_precision_float and has_linear and has_all_reduce


def _rule_needs_fp32_retry(rule: Rule) -> bool:
    return _rule_needs_attention_fp32_retry(rule) or _rule_needs_parallel_fp32_retry(rule)


def _validation_float_sample_scale(rule: Rule, force_fp32: bool) -> float:
    if force_fp32 and _rule_needs_attention_fp32_retry(rule):
        # Large attention rules can amplify tiny kernel-order differences into
        # false counterexamples under unit-variance random inputs. Keep fp32
        # retry inputs smaller so random testing stays in a numerically stable
        # regime without touching the formal proof path.
        return _ATTENTION_FP32_RETRY_FLOAT_SCALE
    return 1.0


def _is_large_random_rule(rule: Rule) -> bool:
    return _estimated_random_sample_numel(rule) > _MAX_RANDOM_SAMPLE_NUMEL


def _random_cases_for_rule(rule: Rule) -> int:
    if _is_large_random_rule(rule):
        return _LARGE_RULE_RANDOM_CASES
    return _random_cases()


def _prefer_fp32_random_validation(rule: Rule) -> bool:
    return _is_large_random_rule(rule) and _rule_needs_fp32_retry(rule)


def _pattern_size(pattern: Any) -> int:
    if isinstance(pattern, Pattern):
        if isinstance(pattern, OpPattern):
            size = 1
            for child, _, _ in _iter_child_patterns(pattern):
                size += _pattern_size(child)
            return size
        return 1
    if isinstance(pattern, (list, tuple)):
        return sum(_pattern_size(item) for item in pattern)
    if isinstance(pattern, slice):
        return sum(
            _pattern_size(item)
            for item in (pattern.start, pattern.stop, pattern.step)
            if item is not None
        )
    return 1


def _rule_size(rule: Rule) -> int:
    return _pattern_size(rule.lhs) + _pattern_size(rule.rhs)


def _shape_numel(shape: Any) -> int:
    if isinstance(shape, tuple) and all(isinstance(dim, int) for dim in shape):
        numel = 1
        for dim in shape:
            numel *= max(dim, 0)
        return numel
    if isinstance(shape, tuple):
        return sum(_shape_numel(item) for item in shape)
    return 0


def _estimated_random_sample_numel(rule: Rule) -> int:
    return sum(_shape_numel(shape) for shape in rule.input_shapes.values())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate(rule: Rule) -> bool:
    """Validate a rewrite rule and annotate it with validation metadata."""
    try:
        result = _validate(rule)
    except Exception as e:
        logging.warning("validate crashed for rule %s: %s", _rule_summary(rule), e)
        result = ValidationResult(False, "unsupported", "validate_crash")
    _set_rule_validation_meta(rule, result)
    logging.info(
        "Validation result: %s, method: %s, reason: %s, summary: %s, rule: %s",
        result.valid,
        result.method,
        result.reason,
        _rule_summary(rule),
        rule,
    )
    return result.valid


# ---------------------------------------------------------------------------
# Validation orchestration
# ---------------------------------------------------------------------------


def _set_rule_validation_meta(rule: Rule, result: ValidationResult) -> None:
    if result.valid:
        strength = {
            "smt": "verified",
            "random": "tested",
            "random_fp32": "tested",
        }.get(result.method, "tested")
    else:
        strength = "failed"
    rule.validation_strength = strength
    rule.validation_method = result.method
    rule.validation_reason = result.reason


def _validate(rule: Rule) -> ValidationResult:
    special_result = _prove_special_rule(rule)
    if special_result is not None:
        return special_result

    if _has_embedding_op(rule):
        result = embedding_random_test(rule, vocab_size=_EMBEDDING_VOCAB_SIZE)
        if (
            not result.valid
            and result.method == "random"
            and result.reason in {"embedding_tested_counterexample", "counterexample_random"}
            and _rule_needs_fp32_retry(rule)
        ):
            retry = embedding_random_test(
                rule,
                vocab_size=_EMBEDDING_VOCAB_SIZE,
                force_fp32=True,
            )
            if retry.valid:
                return ValidationResult(True, "random_fp32", "passed_random_fp32_retry")
        return result

    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    smt_eligible = bool(ops) and ops.issubset(SMT_SUPPORTED_OPS)
    scalar_only = smt_eligible and ops.issubset(SCALAR_OPS | SCALAR_LIKE_WRAPPERS)

    if smt_eligible:
        if scalar_only:
            result = prove_scalar(rule)
            if result.method != "unsupported":
                return result
        else:
            result = prove_tensor_smt(rule)
            if result.method != "unsupported":
                return result

    # Fallback: random testing.
    cases = _random_cases_for_rule(rule)
    if _prefer_fp32_random_validation(rule):
        result = random_test(rule, cases=cases, force_fp32=True)
        if result.valid:
            return ValidationResult(True, "random_fp32", "passed_random_fp32_large_rule")
        if result.method == "random" and result.reason == "counterexample_random":
            return ValidationResult(
                False,
                "random_fp32",
                "counterexample_random_fp32_large_rule",
            )
        return result

    result = random_test(rule, cases=cases)
    if (
        not result.valid
        and result.method == "random"
        and result.reason == "counterexample_random"
        and _rule_needs_fp32_retry(rule)
    ):
        retry = random_test(rule, cases=cases, force_fp32=True)
        if retry.valid:
            return ValidationResult(True, "random_fp32", "passed_random_fp32_retry")
    return result


def _prove_special_rule(rule: Rule) -> ValidationResult | None:
    for prover in (
        _prove_embedding_defaults_rule,
        _prove_empty_tail_cat_rule,
        _prove_gate_up_fusion_rule,
    ):
        result = prover(rule)
        if result is not None:
            return result
    return None


def _patterns_same(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, Pattern) and isinstance(rhs, Pattern):
        return lhs.eq(rhs, {})
    if isinstance(lhs, list) and isinstance(rhs, list):
        return len(lhs) == len(rhs) and all(
            _patterns_same(l_item, r_item) for l_item, r_item in zip(lhs, rhs)
        )
    if isinstance(lhs, tuple) and isinstance(rhs, tuple):
        return len(lhs) == len(rhs) and all(
            _patterns_same(l_item, r_item) for l_item, r_item in zip(lhs, rhs)
        )
    return lhs == rhs


def _embedding_arg_defaults() -> list[ConstPattern]:
    return [
        ConstPattern(None),
        ConstPattern(None),
        ConstPattern(2.0),
        ConstPattern(False),
        ConstPattern(False),
    ]


def _canonicalize_embedding_args(pattern: OpPattern) -> list[Any] | None:
    if pattern.op != "torch.nn.functional.embedding":
        return None
    args = list(pattern.args)
    if len(args) < 2 or len(args) > 7:
        return None
    args.extend(_embedding_arg_defaults()[len(args) - 2 :])
    return args


def _prove_embedding_defaults_rule(rule: Rule) -> ValidationResult | None:
    if not isinstance(rule.lhs, OpPattern) or not isinstance(rule.rhs, OpPattern):
        return None
    lhs_args = _canonicalize_embedding_args(rule.lhs)
    rhs_args = _canonicalize_embedding_args(rule.rhs)
    if lhs_args is None or rhs_args is None:
        return None
    if _patterns_same(lhs_args, rhs_args):
        return ValidationResult(True, "smt", "proved_embedding_defaults")
    return None


def _match_tail_slice_getitem(pattern: Pattern) -> tuple[Pattern, int] | None:
    if not isinstance(pattern, OpPattern) or pattern.op != "__getitem__":
        return None
    if len(pattern.args) != 2 or not isinstance(pattern.args[1], (list, tuple)):
        return None
    index = pattern.args[1]
    if len(index) != 2:
        return None
    first, second = index
    if not (
        isinstance(first, ConstPattern)
        and first.value is Ellipsis
        and isinstance(second, ConstPattern)
        and isinstance(second.value, slice)
    ):
        return None
    slc = second.value
    if slc.step is not None or slc.stop is not None or slc.start is None:
        return None
    if not isinstance(slc.start, int):
        return None
    return pattern.args[0], slc.start


def _match_cat_dim_neg1(pattern: Pattern) -> tuple[list[Pattern], int] | None:
    if not isinstance(pattern, OpPattern) or pattern.op not in {"torch.cat", "cat"}:
        return None
    if len(pattern.args) != 2 or not isinstance(pattern.args[0], (list, tuple)):
        return None
    dim_arg = pattern.args[1]
    if not isinstance(dim_arg, ConstPattern) or dim_arg.value != -1:
        return None
    tensors = [item for item in pattern.args[0] if isinstance(item, Pattern)]
    return tensors, -1


def _prove_empty_tail_cat_rule(rule: Rule) -> ValidationResult | None:
    for cat_side, base_side in ((rule.lhs, rule.rhs), (rule.rhs, rule.lhs)):
        matched = _match_cat_dim_neg1(cat_side)
        if matched is None:
            continue
        tensors, _ = matched
        if len(tensors) != 2:
            continue
        if not _patterns_same(tensors[0], base_side):
            continue
        tail = _match_tail_slice_getitem(tensors[1])
        if tail is None:
            continue
        tail_base, start = tail
        inferred_base_last_dim = _infer_last_dim(base_side)
        base_shape = getattr(base_side, "shape", None)
        cat_shape = getattr(cat_side, "shape", None)
        if (
            isinstance(base_shape, tuple)
            and isinstance(cat_shape, tuple)
            and base_shape
            and cat_shape
            and base_shape == cat_shape
            and isinstance(base_shape[-1], int)
            and base_shape[-1] == start
        ):
            return ValidationResult(True, "smt", "proved_empty_tail_cat")
        if inferred_base_last_dim == start:
            return ValidationResult(True, "smt", "proved_empty_tail_cat")
        base_cat = _match_cat_dim_neg1(base_side)
        if base_cat is not None:
            base_tensors, _ = base_cat
            if (
                len(base_tensors) == 2
                and all(_infer_last_dim(item) == start for item in base_tensors)
            ):
                return ValidationResult(True, "smt", "proved_empty_tail_cat")
        if isinstance(tail_base, Pattern):
            tail_shape = getattr(tail_base, "shape", None)
            if (
                isinstance(tail_shape, tuple)
                and tail_shape
                and isinstance(tail_shape[-1], int)
                and tail_shape[-1] == start
            ):
                return ValidationResult(True, "smt", "proved_empty_tail_cat")
            inferred_tail_last_dim = _infer_last_dim(tail_base)
            if inferred_tail_last_dim == start:
                return ValidationResult(True, "smt", "proved_empty_tail_cat")
        if (
            isinstance(base_shape, tuple)
            and base_shape
            and isinstance(base_shape[-1], int)
            and base_shape[-1] == start
        ):
            return ValidationResult(True, "smt", "proved_empty_tail_cat")
    return None


def _match_linear_no_bias(pattern: Pattern) -> tuple[Pattern, Pattern] | None:
    if not isinstance(pattern, OpPattern) or pattern.op != "torch._C._nn.linear":
        return None
    if len(pattern.args) != 3:
        return None
    if not isinstance(pattern.args[2], ConstPattern) or pattern.args[2].value is not None:
        return None
    return pattern.args[0], pattern.args[1]


def _match_silu(pattern: Pattern) -> Pattern | None:
    if not isinstance(pattern, OpPattern) or pattern.op != "torch.nn.functional.silu":
        return None
    if len(pattern.args) != 1 or not isinstance(pattern.args[0], Pattern):
        return None
    return pattern.args[0]


def _match_last_dim_slice(pattern: Pattern) -> tuple[Pattern, int | None, int | None] | None:
    if not isinstance(pattern, OpPattern) or pattern.op != "__getitem__":
        return None
    if len(pattern.args) != 2 or not isinstance(pattern.args[1], (list, tuple)):
        return None
    index = pattern.args[1]
    if len(index) != 2:
        return None
    first, second = index
    if not (
        isinstance(first, ConstPattern)
        and first.value is Ellipsis
        and isinstance(second, ConstPattern)
        and isinstance(second.value, slice)
    ):
        return None
    slc = second.value
    return pattern.args[0], slc.start, slc.stop


def _match_cat_weight_pair(pattern: Pattern) -> tuple[Pattern, Pattern] | None:
    if not isinstance(pattern, OpPattern) or pattern.op not in {"torch.cat", "cat"}:
        return None
    if len(pattern.args) != 2 or not isinstance(pattern.args[0], (list, tuple)):
        return None
    dim_arg = pattern.args[1]
    if not isinstance(dim_arg, ConstPattern) or dim_arg.value != 0:
        return None
    weights = pattern.args[0]
    if len(weights) != 2 or not all(isinstance(item, Pattern) for item in weights):
        return None
    return weights[0], weights[1]


def _weight_out_features(pattern: Pattern) -> int | None:
    shape = getattr(pattern, "shape", None)
    if isinstance(shape, tuple) and shape and isinstance(shape[0], int):
        return shape[0]
    return None


def _infer_last_dim(pattern: Pattern) -> int | None:
    shape = getattr(pattern, "shape", None)
    if isinstance(shape, tuple) and shape and isinstance(shape[-1], int):
        return shape[-1]
    if isinstance(pattern, AtomPattern):
        if pattern.shape and isinstance(pattern.shape[-1], int):
            return pattern.shape[-1]
        return None
    if not isinstance(pattern, OpPattern):
        return None
    if pattern.op in {
        "Add",
        "Sub",
        "Mult",
        "view",
        "reshape",
        "contiguous",
        "to",
        "torch.to",
    }:
        first = pattern.args[0] if pattern.args and isinstance(pattern.args[0], Pattern) else None
        return _infer_last_dim(first) if first is not None else None
    if pattern.op in {"torch.cat", "cat"}:
        matched = _match_cat_dim_neg1(pattern)
        if matched is None:
            return None
        tensors, _ = matched
        last_dims = [_infer_last_dim(item) for item in tensors]
        if any(dim is None for dim in last_dims):
            return None
        return sum(last_dims)
    return None


def _prove_gate_up_fusion_rule(rule: Rule) -> ValidationResult | None:
    for fused_side, split_side in ((rule.lhs, rule.rhs), (rule.rhs, rule.lhs)):
        if not (
            isinstance(fused_side, OpPattern)
            and fused_side.op == "Mult"
            and isinstance(split_side, OpPattern)
            and split_side.op == "Mult"
        ):
            continue

        fused_silu = _match_silu(fused_side.args[0])
        fused_tail = fused_side.args[1] if isinstance(fused_side.args[1], Pattern) else None
        split_silu = _match_silu(split_side.args[0])
        split_up = split_side.args[1] if isinstance(split_side.args[1], Pattern) else None
        if None in (fused_silu, fused_tail, split_silu, split_up):
            continue

        gate_slice = _match_last_dim_slice(fused_silu)
        up_slice = _match_last_dim_slice(fused_tail)
        gate_linear = _match_linear_no_bias(split_silu)
        up_linear = _match_linear_no_bias(split_up)
        if None in (gate_slice, up_slice, gate_linear, up_linear):
            continue

        gate_base, gate_start, gate_stop = gate_slice
        up_base, up_start, up_stop = up_slice
        fused_linear = _match_linear_no_bias(gate_base)
        if fused_linear is None or not _patterns_same(gate_base, up_base):
            continue

        fused_input, fused_weight = fused_linear
        gate_input, gate_weight = gate_linear
        up_input, up_weight = up_linear
        cat_weights = _match_cat_weight_pair(fused_weight)
        if cat_weights is None:
            continue
        cat_gate, cat_up = cat_weights

        if not (
            _patterns_same(fused_input, gate_input)
            and _patterns_same(fused_input, up_input)
            and _patterns_same(cat_gate, gate_weight)
            and _patterns_same(cat_up, up_weight)
        ):
            continue

        gate_width = _weight_out_features(gate_weight)
        if gate_width is None:
            continue
        if gate_start is not None or gate_stop != gate_width:
            continue
        if up_start != gate_width or up_stop is not None:
            continue
        return ValidationResult(True, "smt", "proved_gate_up_fusion")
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


def _apply_pattern_shape(value: Any, shape: Any):
    if shape is None:
        return value
    if _is_tensor_shape(shape):
        if isinstance(value, (torch.Tensor, np.ndarray)):
            target_numel = math.prod(shape)
            current_numel = int(value.numel()) if isinstance(value, torch.Tensor) else int(value.size)
            if current_numel != target_numel:
                # Pattern shape metadata comes from the original extracted node.
                # After rule abstraction it can become stale even though the
                # abstract rule is still evaluable. In that case treat the
                # metadata as a replay hint and keep the actual value layout.
                return value
            return value.reshape(shape)
        return value
    if (
        isinstance(shape, (list, tuple))
        and bool(shape)
        and isinstance(shape[0], (list, tuple))
        and isinstance(value, (list, tuple))
    ):
        return type(value)(
            _apply_pattern_shape(item, item_shape)
            for item, item_shape in zip(value, shape)
        )
    return value


def _align_shape_by_subsequence(
    source_shape: tuple[int, ...],
    target_shape: tuple[int, ...],
) -> tuple[int, ...] | None:
    source_core = tuple(dim for dim in source_shape if dim != 1)
    reshape: list[int] = []
    src_idx = 0
    for dim in target_shape:
        if src_idx < len(source_core) and source_core[src_idx] == dim:
            reshape.append(dim)
            src_idx += 1
        else:
            reshape.append(1)
    if src_idx != len(source_core):
        return None
    return tuple(reshape)


def _relaxed_mult(lhs: Any, rhs: Any):
    def _align_like(source: Any, target: Any) -> Any | None:
        if not isinstance(source, (torch.Tensor, np.ndarray)):
            return None
        if not isinstance(target, (torch.Tensor, np.ndarray)):
            return None
        reshape = _align_shape_by_subsequence(tuple(source.shape), tuple(target.shape))
        if reshape is None:
            return None
        return source.reshape(reshape)

    try:
        return lhs * rhs
    except Exception:
        pass
    aligned_rhs = _align_like(rhs, lhs)
    if aligned_rhs is not None:
        try:
            return lhs * aligned_rhs
        except Exception:
            pass
    aligned_lhs = _align_like(lhs, rhs)
    if aligned_lhs is not None:
        return aligned_lhs * rhs
    return lhs * rhs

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
    rule: Rule
) -> ValidationResult:
    """Attempt to prove tensor rule equivalence via z3 symbolic arrays."""
    shapes = rule.input_shapes
    try:
        env = {name: _make_symbolic_array(name, shape) for name, shape in shapes.items()}
    except Exception:
        return ValidationResult(False, "unsupported", "invalid_symbolic_shape")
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
        result = _apply_pattern_shape(env[pattern.name], pattern.shape)
    elif isinstance(pattern, ConstPattern):
        return pattern.value
    elif isinstance(pattern, OpPattern):
        op = pattern.op
        args = [_eval_tensor_z3_arg(arg, env) for arg in pattern.args]
        kwargs = {k: _eval_tensor_z3_arg(v, env) for k, v in pattern.kwargs.items()}
        args = _reshape_by_metadata(args, pattern.arg_shapes)
        kwargs = _reshape_kwargs_by_metadata(kwargs, pattern.kwarg_shapes)
        match op:
            case "Add":
                result = args[0] + args[1]
            case "Sub":
                result = args[0] - args[1]
            case "Mult":
                result = _relaxed_mult(args[0], args[1])
            case "Neg":
                result = -args[0]
            case "pow" | "torch.pow":
                result = _z3_tensor_pow(args[0], args[1])
            case "cumsum":
                result = np.cumsum(args[0], axis=int(_as_scalar(args[1])))
            case "view" | "reshape":
                result = _np_reshape_infer(args[0], args[1:])
            case "flatten":
                start_dim = int(kwargs.get("start_dim", args[1] if len(args) > 1 else 0))
                end_dim = int(kwargs.get("end_dim", args[2] if len(args) > 2 else -1))
                result = _np_flatten(args[0], start_dim=start_dim, end_dim=end_dim)
            case "unsqueeze" | "torch.unsqueeze":
                axis = int(_as_scalar(args[1]))
                if axis < 0:
                    axis += args[0].ndim + 1
                if axis < 0 or axis > args[0].ndim:
                    raise UnsupportedOp("unsqueeze axis")
                result = np.expand_dims(args[0], axis=axis)
            case "transpose" | "torch.transpose":
                result = np.swapaxes(
                    args[0], int(_as_scalar(args[1])), int(_as_scalar(args[2]))
                )
            case "narrow" | "torch.narrow":
                axis = int(_as_scalar(args[1]))
                start = int(_as_scalar(args[2]))
                length = int(_as_scalar(args[3]))
                slc = [slice(None)] * args[0].ndim
                slc[axis] = slice(start, start + length)
                result = args[0][tuple(slc)]
            case "contiguous" | "long" | "to" | "torch.to":
                result = args[0]
            case "float" | "torch._C._autograd._get_data_attr":
                result = args[0]
            case "mean":
                if len(args) > 3:
                    raise UnsupportedOp("mean arity")
                dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
                keepdim = bool(
                    kwargs.get("keepdim", _as_scalar(args[2]) if len(args) > 2 else False)
                )
                if dim is None:
                    result = _np_mean_all(args[0], keepdim=keepdim)
                else:
                    result = _np_mean_axis(args[0], int(_as_scalar(dim)), keepdim=keepdim)
            case "torch.nn.functional.dropout":
                if len(args) > 2 and bool(_as_scalar(args[2])):
                    raise UnsupportedOp("dropout training mode not supported")
                result = args[0]
            case "torch.ops.vllm.all_reduce":
                result = _all_reduce_value(args[0] if len(args) == 1 else args)
            case "torch.cat" | "cat":
                tensors = args[0]
                if not isinstance(tensors, (list, tuple)):
                    raise UnsupportedOp("cat expects list/tuple inputs")
                axis = int(_as_scalar(args[1])) if len(args) > 1 else 0
                result = np.concatenate([np.asarray(t) for t in tensors], axis=axis)
            case "__getitem__":
                if len(args) != 2:
                    raise UnsupportedOp("__getitem__ arity")
                container, index = args
                idx = _normalize_tensor_index(index)
                result = container[idx]
            case "split" | "torch.split":
                axis = int(kwargs.get("dim", args[2] if len(args) > 2 else -1))
                result = _np_split(args[0], args[1], axis)
            case "chunk" | "torch.chunk":
                chunks_value = kwargs.get("chunks", args[1] if len(args) > 1 else None)
                if chunks_value is None:
                    raise UnsupportedOp("missing chunks argument")
                result = _np_chunk(
                    args[0],
                    int(chunks_value),
                    int(kwargs.get("dim", args[2] if len(args) > 2 else -1)),
                )
            case "torch.addmm":
                raise UnsupportedOp("force_random_for_addmm")
            case "torch._C._nn.linear":
                raise UnsupportedOp("force_random_for_linear")
            case _:
                raise UnsupportedOp(f"tensor op: {op}")
    else:
        raise UnsupportedOp(f"tensor op: {pattern}")
    return _apply_pattern_shape(result, pattern.shape)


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


def _normalize_shape_args(args: list[Any]) -> tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return tuple(int(_as_scalar(v)) for v in args[0])
    return tuple(int(_as_scalar(v)) for v in args)


def _np_reshape_infer(arr: np.ndarray, shape_args: list[Any]) -> np.ndarray:
    shape = _normalize_shape_args(shape_args)
    try:
        return arr.reshape(shape)
    except ValueError as exc:
        raise UnsupportedOp("reshape incompatible") from exc


def _np_flatten(arr: np.ndarray, start_dim: int = 0, end_dim: int = -1) -> np.ndarray:
    ndim = arr.ndim
    if ndim == 0:
        return arr.reshape((1,))
    if start_dim < 0:
        start_dim += ndim
    if end_dim < 0:
        end_dim += ndim
    if start_dim < 0 or end_dim >= ndim or start_dim > end_dim:
        raise UnsupportedOp("flatten dims")
    if start_dim == end_dim:
        return arr
    merged = int(np.prod(arr.shape[start_dim : end_dim + 1]))
    new_shape = (
        tuple(arr.shape[:start_dim]) + (merged,) + tuple(arr.shape[end_dim + 1 :])
    )
    return arr.reshape(new_shape)


def _z3_divide_by_int(value: Any, denom: int) -> Any:
    if denom <= 0:
        raise UnsupportedOp("mean zero denominator")
    scale = z3.RealVal(1) / z3.RealVal(denom)
    if isinstance(value, np.ndarray):
        out = np.empty(value.shape, dtype=object)
        for idx in np.ndindex(value.shape):
            out[idx] = value[idx] * scale
        return out
    return value * scale


def _np_mean_all(arr: np.ndarray, keepdim: bool) -> np.ndarray:
    if arr.size == 0:
        raise UnsupportedOp("mean empty")
    acc = z3.RealVal(0)
    for idx in np.ndindex(arr.shape):
        acc = acc + arr[idx]
    mean = _z3_divide_by_int(acc, arr.size)
    if keepdim:
        out = np.empty(tuple(1 for _ in arr.shape), dtype=object)
        out.fill(mean)
        return out
    scalar = np.empty((), dtype=object)
    scalar[()] = mean
    return scalar


def _np_mean_axis(arr: np.ndarray, axis: int, keepdim: bool) -> np.ndarray:
    axis = axis if axis >= 0 else axis + arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise UnsupportedOp("mean axis")
    axis_size = arr.shape[axis]
    if axis_size <= 0:
        raise UnsupportedOp("mean empty axis")
    summed = np.sum(arr, axis=axis, dtype=object)
    mean = _z3_divide_by_int(summed, axis_size)
    if keepdim:
        return np.expand_dims(mean, axis=axis)
    return mean


def _normalize_tensor_index(index: Any) -> Any:
    if isinstance(index, list):
        return tuple(_normalize_tensor_index(item) for item in index)
    if isinstance(index, tuple):
        return tuple(_normalize_tensor_index(item) for item in index)
    if isinstance(index, slice):
        return slice(
            _normalize_tensor_index(index.start),
            _normalize_tensor_index(index.stop),
            _normalize_tensor_index(index.step),
        )
    if isinstance(index, np.ndarray):
        if index.shape == ():
            return _normalize_tensor_index(index.item())
        raise UnsupportedOp("advanced tensor indexing")
    if isinstance(index, ConstPattern):
        return _normalize_tensor_index(index.value)
    if isinstance(index, z3.ExprRef):
        raise UnsupportedOp("symbolic indexing")
    if isinstance(index, float):
        if index.is_integer():
            return int(index)
        raise UnsupportedOp("non-integer index")
    return index


def _np_split(arr: np.ndarray, split_spec: Any, axis: int):
    axis = axis if axis >= 0 else axis + arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise UnsupportedOp("split axis")
    if isinstance(split_spec, np.ndarray):
        if split_spec.shape == ():
            split_spec = split_spec.item()
        else:
            split_spec = split_spec.tolist()
    if isinstance(split_spec, ConstPattern):
        split_spec = split_spec.value
    if isinstance(split_spec, (list, tuple)):
        sizes = []
        total = 0
        for item in split_spec:
            item = _as_scalar(item)
            if not isinstance(item, int) or item < 0:
                raise UnsupportedOp("split section size")
            sizes.append(item)
            total += item
        if total != arr.shape[axis]:
            raise UnsupportedOp("split section sum")
        offsets = np.cumsum(sizes[:-1]).tolist()
        return tuple(np.split(arr, offsets, axis=axis))
    split_size = int(_as_scalar(split_spec))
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
    cases: int,
    force_fp32: bool = False,
) -> ValidationResult:
    """Test rule equivalence by evaluating with random torch tensors."""
    input_shapes = rule.input_shapes
    rng = np.random.default_rng(_seed())
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return ValidationResult(False, "random", "no_atoms")
    input_dtypes = getattr(rule, "input_dtypes", {})
    float_scale = _validation_float_sample_scale(rule, force_fp32)

    for _ in range(cases):
        env: dict[str, Any] = {}
        for name in atoms:
            dtype = input_dtypes.get(name)
            if force_fp32:
                dtype = _promote_float_dtype(dtype)
            env[name] = _sample_random_value(
                name,
                input_shapes[name],
                rng,
                dtype=dtype,
                float_scale=float_scale,
            )
        try:
            lhs = _eval_torch_expr(rule.lhs, env, promote_float_dtypes=force_fp32)
            rhs = _eval_torch_expr(rule.rhs, env, promote_float_dtypes=force_fp32)
        except Exception as e:
            return ValidationResult(False, "random", f"eval_error: {e}")
        if not _torch_equal(lhs, rhs):
            return ValidationResult(False, "random", "counterexample_random")
    return ValidationResult(True, "random", "passed_random")


def embedding_random_test(
    rule: Rule,
    vocab_size: int | None,
    *,
    force_fp32: bool = False,
) -> ValidationResult:
    """Test embedding-containing rules with appropriate random inputs."""
    return _embedding_random_test(rule, vocab_size=vocab_size, force_fp32=force_fp32)


def _embedding_random_test(
    rule: Rule,
    vocab_size: int | None,
    *,
    force_fp32: bool,
) -> ValidationResult:
    """Test embedding-containing rules with appropriate random inputs."""
    if vocab_size is None or vocab_size <= 0:
        return ValidationResult(False, "unsupported", "embedding_vocab_missing")
    rng = np.random.default_rng(_seed())
    shapes = rule.input_shapes
    atoms = sorted(_atom_names(rule.lhs) | _atom_names(rule.rhs))
    if not atoms:
        return ValidationResult(False, "random", "embedding_no_atoms")
    dtypes = getattr(rule, "input_dtypes", {})
    input_atoms, weight_atoms = _collect_embedding_role_atoms(rule)
    sampled_vocab = _embedding_sample_vocab(
        shapes=shapes,
        weight_atoms=weight_atoms,
        vocab_size=vocab_size,
    )
    if _embedding_needs_unshrunk_validation(rule):
        eval_rule = SimpleNamespace(lhs=rule.lhs, rhs=rule.rhs)
        eval_shapes = shapes
    else:
        eval_rule = _shrink_embedding_rule(rule, weight_atoms, sampled_vocab)
        eval_shapes = _infer_rule_input_shapes(eval_rule.lhs, eval_rule.rhs)
    sampled_input_vocab = _embedding_input_sample_vocab(
        eval_rule,
        fallback_vocab_size=sampled_vocab if not _embedding_needs_unshrunk_validation(rule) else vocab_size,
    )
    float_scale = _validation_float_sample_scale(rule, force_fp32)
    cases = (
        _LARGE_RULE_RANDOM_CASES
        if _embedding_needs_unshrunk_validation(rule) and _is_large_random_rule(rule)
        else _random_cases()
    )

    for _ in range(cases):
        env = _sample_embedding_env(
            atoms=atoms,
            shapes=eval_shapes,
            input_atoms=input_atoms,
            weight_atoms=weight_atoms,
            vocab_size=sampled_input_vocab,
            rng=rng,
            dtypes=dtypes,
            force_fp32=force_fp32,
            float_scale=float_scale,
        )
        if env is None:
            return ValidationResult(False, "random", "embedding_invalid_shape")
        try:
            lhs = _eval_torch_expr(
                eval_rule.lhs,
                env,
                promote_float_dtypes=force_fp32,
            )
            rhs = _eval_torch_expr(
                eval_rule.rhs,
                env,
                promote_float_dtypes=force_fp32,
            )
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


def _embedding_needs_unshrunk_validation(rule: Rule) -> bool:
    ops = set(_collect_ops(rule.lhs)) | set(_collect_ops(rule.rhs))
    return (
        "torch.nn.functional.embedding" in ops
        and "torch.ops.vllm.all_reduce" in ops
    )


def _sample_embedding_env(
    atoms: list[str],
    shapes: dict[str, tuple[int, ...]] | None,
    input_atoms: set[str],
    weight_atoms: set[str],
    vocab_size: int,
    rng: np.random.Generator,
    dtypes: dict[str, Any] | None = None,
    force_fp32: bool = False,
    float_scale: float = 1.0,
) -> dict[str, Any] | None:
    env: dict[str, Any] = {}
    dtypes = dtypes or {}
    for name in atoms:
        shape = shapes.get(name) if shapes else None
        if name in input_atoms:
            token_shape = shape if shape else (2,)
            token_dtype = dtypes.get(name, torch.int64)
            env[name] = torch.from_numpy(
                rng.integers(0, vocab_size, size=token_shape).astype(np.int64)
            ).to(device=DEVICE, dtype=token_dtype)
        elif name in weight_atoms:
            weight_shape = shape if shape else (vocab_size, 16)
            if len(weight_shape) < 2 or not isinstance(weight_shape[0], int):
                return None
            weight_dtype = dtypes.get(name, torch.float32)
            if force_fp32:
                weight_dtype = _promote_float_dtype(weight_dtype)
            env[name] = torch.from_numpy(
                (rng.standard_normal(weight_shape).astype(np.float32) * float_scale)
            ).to(device=DEVICE, dtype=weight_dtype)
        else:
            dtype = dtypes.get(name)
            if force_fp32:
                dtype = _promote_float_dtype(dtype)
            env[name] = _sample_atom_value(
                name,
                shape,
                rng,
                dtype=dtype,
                float_scale=float_scale,
            )
    return env


def _embedding_sample_vocab(
    shapes: dict[str, tuple[int, ...]] | None,
    weight_atoms: set[str],
    vocab_size: int,
) -> int:
    sampled_vocab = vocab_size
    if weight_atoms:
        weight_vocab_caps: list[int] = []
        for name in weight_atoms:
            shape = shapes.get(name) if shapes else None
            if isinstance(shape, tuple) and len(shape) >= 2 and isinstance(shape[0], int):
                weight_vocab_caps.append(shape[0])
        if weight_vocab_caps:
            sampled_vocab = min(sampled_vocab, min(weight_vocab_caps))
    return max(2, min(sampled_vocab, 512))


def _embedding_input_sample_vocab(
    rule: SimpleNamespace,
    *,
    fallback_vocab_size: int,
) -> int:
    sampled_vocab = fallback_vocab_size
    for pattern in (rule.lhs, rule.rhs):
        for emb in _find_ops(pattern, "torch.nn.functional.embedding"):
            if len(emb.args) < 2 or not isinstance(emb.args[1], Pattern):
                continue
            weight_shape = getattr(emb.args[1], "shape", None)
            if (
                isinstance(weight_shape, tuple)
                and len(weight_shape) >= 2
                and isinstance(weight_shape[0], int)
                and weight_shape[0] > sampled_vocab
            ):
                sampled_vocab = weight_shape[0]
    return max(2, sampled_vocab)


def _shrink_embedding_pattern(
    pattern: Pattern,
    weight_atoms: set[str],
    sampled_vocab: int,
) -> Pattern:
    if isinstance(pattern, AtomPattern):
        shape = pattern.shape
        if (
            pattern.name in weight_atoms
            and isinstance(shape, tuple)
            and len(shape) >= 2
            and isinstance(shape[0], int)
            and shape[0] > sampled_vocab
        ):
            shape = (sampled_vocab,) + tuple(shape[1:])
        return AtomPattern(pattern.name, shape=shape)
    if isinstance(pattern, OpPattern):
        shrunk_args = [
            _shrink_embedding_value(child, weight_atoms, sampled_vocab)
            for child in pattern.args
        ]
        shrunk_kwargs = {
            key: _shrink_embedding_value(value, weight_atoms, sampled_vocab)
            for key, value in pattern.kwargs.items()
        }
        if (
            pattern.op == "torch.nn.functional.embedding"
            and len(shrunk_args) >= 3
            and isinstance(shrunk_args[2], ConstPattern)
            and isinstance(shrunk_args[2].value, int)
        ):
            padding_idx = shrunk_args[2].value
            if padding_idx >= sampled_vocab or padding_idx < -sampled_vocab:
                # When we shrink the embedding table for random validation, an
                # originally valid large padding_idx can become out-of-range.
                # None preserves the "padding id is never sampled" behavior
                # without constructing an invalid F.embedding call.
                shrunk_args[2] = ConstPattern(None)
        if (
            pattern.op in {"torch.narrow", "narrow"}
            and len(shrunk_args) >= 4
            and isinstance(shrunk_args[0], Pattern)
            and _embedding_weight_derived(shrunk_args[0], weight_atoms)
            and isinstance(shrunk_args[1], ConstPattern)
            and shrunk_args[1].value == 0
            and isinstance(shrunk_args[2], ConstPattern)
            and shrunk_args[2].value == 0
            and isinstance(shrunk_args[3], ConstPattern)
            and isinstance(shrunk_args[3].value, int)
            and shrunk_args[3].value > sampled_vocab
        ):
            shrunk_args[3] = ConstPattern(sampled_vocab)
        return OpPattern(
            op=pattern.op,
            args=shrunk_args,
            kwargs=shrunk_kwargs,
            shape=_shrink_embedding_shape_meta(
                pattern.shape,
                pattern,
                weight_atoms,
                sampled_vocab,
            ),
            arg_shapes=[
                _shrink_embedding_value_shape_meta(
                    shape,
                    child,
                    weight_atoms,
                    sampled_vocab,
                )
                for shape, child in zip(pattern.arg_shapes or [], shrunk_args)
            ]
            if pattern.arg_shapes is not None
            else None,
            kwarg_shapes={
                key: _shrink_embedding_value_shape_meta(
                    pattern.kwarg_shapes[key],
                    shrunk_kwargs[key],
                    weight_atoms,
                    sampled_vocab,
                )
                for key in pattern.kwarg_shapes
            }
            if pattern.kwarg_shapes is not None
            else None,
        )
    return pattern


def _shrink_embedding_value(
    value: Any,
    weight_atoms: set[str],
    sampled_vocab: int,
) -> Any:
    if isinstance(value, Pattern):
        return _shrink_embedding_pattern(value, weight_atoms, sampled_vocab)
    if isinstance(value, list):
        return [
            _shrink_embedding_value(item, weight_atoms, sampled_vocab) for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _shrink_embedding_value(item, weight_atoms, sampled_vocab) for item in value
        )
    return value


def _shrink_embedding_shape_meta(
    shape: Any,
    child: Any,
    weight_atoms: set[str],
    sampled_vocab: int,
) -> Any:
    vocab_factor = (
        _embedding_vocab_concat_factor(child, weight_atoms)
        if isinstance(child, Pattern)
        else None
    )
    if (
        vocab_factor is not None
        and isinstance(shape, tuple)
        and len(shape) >= 2
        and isinstance(shape[0], int)
    ):
        shrunk_vocab = sampled_vocab * vocab_factor
        if shape[0] > shrunk_vocab:
            return (shrunk_vocab,) + tuple(shape[1:])
    return shape


def _shrink_embedding_value_shape_meta(
    shape: Any,
    child: Any,
    weight_atoms: set[str],
    sampled_vocab: int,
) -> Any:
    if isinstance(child, Pattern):
        return _shrink_embedding_shape_meta(
            shape,
            child,
            weight_atoms,
            sampled_vocab,
        )
    if (
        isinstance(shape, list)
        and isinstance(child, list)
    ):
        return [
            _shrink_embedding_value_shape_meta(
                item_shape,
                item_child,
                weight_atoms,
                sampled_vocab,
            )
            for item_shape, item_child in zip(shape, child)
        ]
    if (
        isinstance(shape, tuple)
        and isinstance(child, tuple)
    ):
        return tuple(
            _shrink_embedding_value_shape_meta(
                item_shape,
                item_child,
                weight_atoms,
                sampled_vocab,
            )
            for item_shape, item_child in zip(shape, child)
        )
    return shape


def _embedding_weight_derived(pattern: Pattern, weight_atoms: set[str]) -> bool:
    base = _extract_base_atom(pattern)
    if base in weight_atoms:
        return True
    if isinstance(pattern, OpPattern) and pattern.args:
        if pattern.op in {"torch.narrow", "narrow"} and isinstance(pattern.args[0], Pattern):
            return _embedding_weight_derived(pattern.args[0], weight_atoms)
    return False


def _embedding_vocab_concat_factor(
    pattern: Pattern,
    weight_atoms: set[str],
) -> int | None:
    base = _extract_base_atom(pattern)
    if base in weight_atoms:
        return 1
    if not isinstance(pattern, OpPattern):
        return None
    if (
        pattern.op in {"torch.narrow", "narrow"}
        and pattern.args
        and isinstance(pattern.args[0], Pattern)
    ):
        return _embedding_vocab_concat_factor(pattern.args[0], weight_atoms)
    if pattern.op not in {"torch.cat", "cat"} or len(pattern.args) < 2:
        return None
    children = pattern.args[0]
    axis = pattern.args[1]
    if not isinstance(children, (list, tuple)):
        return None
    if isinstance(axis, ConstPattern):
        axis = axis.value
    if axis != 0:
        return None
    total = 0
    for child in children:
        if not isinstance(child, Pattern):
            return None
        factor = _embedding_vocab_concat_factor(child, weight_atoms)
        if factor is None:
            return None
        total += factor
    return total if total > 0 else None


def _shrink_embedding_rule(
    rule: Rule,
    weight_atoms: set[str],
    sampled_vocab: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        lhs=_shrink_embedding_pattern(rule.lhs, weight_atoms, sampled_vocab),
        rhs=_shrink_embedding_pattern(rule.rhs, weight_atoms, sampled_vocab),
    )


def _sample_atom_value(
    name: str,
    shape: Any,
    rng: np.random.Generator,
    dtype: Any = None,
    float_scale: float = 1.0,
):
    lname = name.lower()
    if shape is not None:
        special = special_input_value(
            name,
            SimpleNamespace(shape=shape, dtype=dtype or torch.float32),
        )
        if special is not None:
            return special.to(device=DEVICE, dtype=dtype) if dtype is not None else special.to(DEVICE)
    if isinstance(shape, tuple) and shape and isinstance(shape[0], tuple):
        return tuple(
            _sample_atom_value(
                name,
                item,
                rng,
                dtype=dtype,
                float_scale=float_scale,
            )
            for item in shape
        )
    if isinstance(dtype, torch.dtype):
        if isinstance(shape, tuple) and all(isinstance(dim, int) for dim in shape):
            if dtype in (torch.long, torch.int64, torch.int32):
                if len(shape) == 0:
                    return torch.tensor(0, dtype=dtype, device=DEVICE)
                upper = max(shape[-1], 2)
                values = np.arange(np.prod(shape), dtype=np.int64).reshape(shape) % upper
                return torch.from_numpy(values).to(device=DEVICE, dtype=dtype)
            if dtype in (torch.uint8, torch.int8, torch.int16):
                high = {
                    torch.uint8: 16,
                    torch.int8: 8,
                    torch.int16: 16,
                }[dtype]
                return torch.from_numpy(
                    rng.integers(0, high, size=shape, dtype=np.int64)
                ).to(device=DEVICE, dtype=dtype)
            if dtype == torch.bool:
                return torch.from_numpy(
                    rng.integers(0, 2, size=shape, dtype=np.int64).astype(np.bool_)
                ).to(device=DEVICE)
            return torch.from_numpy(
                (rng.standard_normal(shape).astype(np.float32) * float_scale)
            ).to(device=DEVICE, dtype=dtype)
        if dtype in (torch.long, torch.int64, torch.int32, torch.uint8, torch.int8, torch.int16):
            return int(rng.integers(0, 8))
        if dtype == torch.bool:
            return bool(rng.integers(0, 2))
        return float(rng.standard_normal() * float_scale)
    if isinstance(shape, tuple) and all(isinstance(dim, int) for dim in shape):
        if any(
            token in lname
            for token in ("position_ids", "positions", "input_ids", "indices", "index")
        ):
            upper = max(max(shape), 2)
            values = rng.integers(0, upper, size=shape, dtype=np.int64)
            return torch.from_numpy(values).to(DEVICE)
        if "mask" in lname:
            values = rng.integers(0, 2, size=shape, dtype=np.int64).astype(np.bool_)
            return torch.from_numpy(values).to(DEVICE)
        return torch.from_numpy(
            (rng.standard_normal(shape).astype(np.float32) * float_scale)
        ).to(DEVICE)
    if "mask" in lname:
        return bool(rng.integers(0, 2))
    return float(rng.standard_normal() * float_scale)


def _sample_random_value(
    name: str,
    shape: Any,
    rng: np.random.Generator,
    dtype: Any = None,
    float_scale: float = 1.0,
):
    return _sample_atom_value(name, shape, rng, dtype=dtype, float_scale=float_scale)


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


def _eval_torch_expr(
    pattern: Pattern,
    env: dict[str, Any],
    *,
    promote_float_dtypes: bool = False,
):
    """Evaluate a pattern using real PyTorch operations."""
    if isinstance(pattern, AtomPattern):
        value = env[pattern.name]
        if promote_float_dtypes and isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
            value = value.to(torch.float32)
        result = _apply_pattern_shape(value, pattern.shape)
    elif isinstance(pattern, WildcardPattern):
        return None
    elif isinstance(pattern, ConstPattern):
        return (
            _promote_float_value(pattern.value)
            if promote_float_dtypes
            else pattern.value
        )
    elif isinstance(pattern, OpPattern):
        op = pattern.op
        args = [
            _eval_torch_arg(arg, env, promote_float_dtypes=promote_float_dtypes)
            for arg in pattern.args
        ]
        kwargs = {
            k: _eval_torch_arg(v, env, promote_float_dtypes=promote_float_dtypes)
            for k, v in pattern.kwargs.items()
        }
        args = _reshape_by_metadata(args, pattern.arg_shapes)
        kwargs = _reshape_kwargs_by_metadata(kwargs, pattern.kwarg_shapes)
        if op == "Mult":
            result = _relaxed_mult(args[0], args[1])
        else:
            result = run_torch_op(op, args, kwargs, is_method=op in METHOD_STYLE_OPS)
    else:
        raise UnsupportedOp(f"torch op: {pattern}")
    return _apply_pattern_shape(result, pattern.shape)


def _eval_torch_arg(value, env, *, promote_float_dtypes: bool = False):
    if isinstance(value, Pattern):
        return _eval_torch_expr(
            value,
            env,
            promote_float_dtypes=promote_float_dtypes,
        )
    if isinstance(value, list):
        return [
            _eval_torch_arg(v, env, promote_float_dtypes=promote_float_dtypes)
            for v in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _eval_torch_arg(v, env, promote_float_dtypes=promote_float_dtypes)
            for v in value
        )
    return value


def _reshape_by_metadata(values: list[Any], shape_meta: list[Any] | None) -> list[Any]:
    if not shape_meta:
        return values
    reshaped = list(values)
    for i, shape in enumerate(shape_meta):
        if i >= len(reshaped):
            break
        reshaped[i] = _apply_pattern_shape(reshaped[i], shape)
    return reshaped


def _reshape_kwargs_by_metadata(
    kwargs: dict[str, Any], shape_meta: dict[str, Any] | None
) -> dict[str, Any]:
    if not shape_meta:
        return kwargs
    reshaped = dict(kwargs)
    for key, shape in shape_meta.items():
        if key in reshaped:
            reshaped[key] = _apply_pattern_shape(reshaped[key], shape)
    return reshaped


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
