from __future__ import annotations
from collections.abc import Iterable
from typing import Any
from utils import hf_to_vllm_qkv_bias, hf_to_vllm_qkv, rotary_cos_sin_cache_from_inv

import torch
import operator


# Ops commonly emitted as method-style calls in traced graphs.
METHOD_STYLE_OPS: set[str] = {
	"view",
	"reshape",
	"transpose",
	"unsqueeze",
	"narrow",
	"split",
	"chunk",
	"contiguous",
	"expand",
	"flatten",
	"long",
	"float",
	"mean",
	"cos",
	"sin",
	"to",
	"size",
}


_SCALAR_OPS = {
	"Add": operator.add,
	"Sub": operator.sub,
	"Div": operator.truediv,
	"Mult": operator.mul,
	"Pow": torch.pow,
	"Neg": operator.neg,
	"MatMult": operator.matmul,
	"Gt": operator.gt,
	"Lt": operator.lt,
	"GtE": operator.ge,
	"NotEq": operator.ne,
	"BitAnd": operator.and_,
	"BitOr": operator.or_,
	"Invert": operator.invert,
}


_EXEC_GLOBALS: dict[str, Any] = {
	"torch": torch,
	"Add": operator.add,
	"Sub": operator.sub,
	"Div": operator.truediv,
	"Mult": operator.mul,
	"Pow": torch.pow,
	"Neg": operator.neg,
	"MatMult": operator.matmul,
	"Gt": operator.gt,
	"Lt": operator.lt,
	"GtE": operator.ge,
	"NotEq": operator.ne,
	"BitAnd": operator.and_,
	"BitOr": operator.or_,
	"Invert": operator.invert,
	"cat": torch.cat,
	"pow": torch.pow,
	"__getitem__": operator.getitem,
	"hf_to_vllm_qkv_bias": hf_to_vllm_qkv_bias,
	"hf_to_vllm_qkv": hf_to_vllm_qkv,
	"rotary_cos_sin_cache_from_inv": rotary_cos_sin_cache_from_inv,
}


def _normalize_index(value: Any) -> Any:
	if isinstance(value, list):
		return tuple(_normalize_index(item) for item in value)
	if isinstance(value, tuple):
		return tuple(_normalize_index(item) for item in value)
	if isinstance(value, slice):
		return slice(
			_normalize_index(value.start),
			_normalize_index(value.stop),
			_normalize_index(value.step),
		)
	return value


def _method_name(op: str) -> str:
	if op.startswith("torch."):
		return op.split(".")[-1]
	return op


def run_torch_op(
	op: str,
	args: list[Any],
	kwargs: dict[str, Any],
	*,
	is_method: bool,
) -> Any:
	"""Execute one graph op against torch using shared semantics."""
	if op == "__getitem__" and len(args) == 2:
		return args[0][_normalize_index(args[1])]
	if is_method:
		obj = args[0]
		method = getattr(obj, _method_name(op))
		value = method(*args[1:], **kwargs)
	else:
		try:
			f = eval(op, _EXEC_GLOBALS)
		except NameError:
			if not args or not hasattr(args[0], _method_name(op)):
				raise
			obj = args[0]
			method = getattr(obj, _method_name(op))
			value = method(*args[1:], **kwargs)
		else:
			value = f(*args, **kwargs)
	return value
