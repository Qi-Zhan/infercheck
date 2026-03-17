from __future__ import annotations
from collections.abc import Iterable
from typing import Any
from utils import hf_to_vllm_qkv_bias, hf_to_vllm_qkv, rotary_cos_sin_cache_from_inv

import torch
import operator


def _einops_einops_rearrange(x, pattern: str, **kwargs):
	if pattern == "n d -> 1 n 1 d":
		return x.unsqueeze(0).unsqueeze(2)
	if pattern == "... (j d) -> ... j d":
		j = kwargs.get("j", 2)
		last = x.shape[-1]
		if last % j != 0:
			raise ValueError(f"Last dim {last} is not divisible by j={j}")
		return x.reshape(*x.shape[:-1], j, last // j)
	raise NotImplementedError(f"Unsupported rearrange pattern: {pattern}")


def _vllm_all_gather(*args, **kwargs):
	if len(args) < 4:
		raise ValueError(f"all_gather expects at least 4 args, got {len(args)}")
	left, right, dim, world_size = args[:4]
	if world_size != 2:
		raise NotImplementedError(f"all_gather only supports world_size=2, got {world_size}")
	return torch.cat([left, right], dim=dim)


def _vllm_apply_gguf_embedding(*args, **kwargs):
	if len(args) < 4:
		raise ValueError(
			f"_apply_gguf_embedding expects at least 4 args, got {len(args)}"
		)
	indices, qweight, _qweight_type, hidden_size = args[:4]
	dtype = kwargs.get("dtype", torch.float32)
	rows = qweight.to(torch.float32)
	if rows.numel() == 0:
		shape = tuple(indices.shape) + (hidden_size,)
		return torch.empty(shape, dtype=dtype, device=rows.device)
	repeats = (hidden_size + rows.shape[1] - 1) // rows.shape[1]
	dequant = rows.repeat(1, repeats)[:, :hidden_size] / 255.0
	flat = indices.reshape(-1).to(torch.long)
	result = dequant.index_select(0, flat)
	return result.reshape(*indices.shape, hidden_size).to(dtype)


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
	"type",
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
	"einops_einops_rearrange": _einops_einops_rearrange,
	"torch.ops.vllm.all_gather": _vllm_all_gather,
	"torch.ops.vllm._apply_gguf_embedding": _vllm_apply_gguf_embedding,
}

_INFERCHECK_OP_ANNOTATION = "|infercheck:"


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


def _strip_infercheck_annotation(op: str) -> str:
	return op.split(_INFERCHECK_OP_ANNOTATION, 1)[0]


def run_torch_op(
	op: str,
	args: list[Any],
	kwargs: dict[str, Any],
	*,
	is_method: bool,
) -> Any:
	"""Execute one graph op against torch using shared semantics."""
	op = _strip_infercheck_annotation(op)
	if op == "torch.ops.vllm.all_gather":
		return _vllm_all_gather(*args, **kwargs)
	if op == "torch.ops.vllm._apply_gguf_embedding":
		return _vllm_apply_gguf_embedding(*args, **kwargs)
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
