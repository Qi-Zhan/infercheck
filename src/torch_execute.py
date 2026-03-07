from __future__ import annotations
from collections.abc import Iterable
from typing import Any
from utils import hf_to_vllm_qkv_bias, hf_to_vllm_qkv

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
	"long",
	"to",
	"size",
}


_SCALAR_OPS = {
	"Add": operator.add,
	"Sub": operator.sub,
	"Mult": operator.mul,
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
	"Mult": operator.mul,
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
}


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
	if is_method:
		obj = args[0]
		method = getattr(obj, op)
		value = method(*args[1:], **kwargs)
	else:
		f = eval(op, _EXEC_GLOBALS)
		value = f(*args, **kwargs)
	return value
