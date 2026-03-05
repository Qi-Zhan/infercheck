from __future__ import annotations

from collections.abc import Iterable
import operator
from typing import Any

import torch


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
}


def _method_name(op: str) -> str:
	if op.startswith("torch."):
		return op.split(".")[-1]
	return op


def _drop_kwargs(kwargs: dict[str, Any], drop: Iterable[str] | None) -> dict[str, Any]:
	if not drop:
		return kwargs
	blocked = set(drop)
	return {k: v for k, v in kwargs.items() if k not in blocked}


def run_torch_op(
	op: str,
	args: list[Any],
	kwargs: dict[str, Any],
	*,
	is_method: bool,
	drop_kwargs: Iterable[str] | None = None,
) -> Any:
	"""Execute one graph op against torch using shared semantics."""
	kwargs = dict(kwargs)
	# Keep execution behavior aligned with historical main.execute implementation.
	kwargs.pop("attn_mask", None)
	kwargs.pop("scale", None)
	kwargs = _drop_kwargs(kwargs, drop_kwargs)

	if op in _SCALAR_OPS:
		return _SCALAR_OPS[op](*args)

	if is_method:
		if len(args) == 0:
			raise ValueError(f"Method op expects receiver argument: {op}")
		recv, method_args = args[0], args[1:]
		method = getattr(recv, _method_name(op))
		return method(*method_args, **kwargs)

	try:
		fn = eval(op, _EXEC_GLOBALS)
		return fn(*args, **kwargs)
	except NameError:
		# Fallback for ops like "add" / "tanh" that are attrs on torch.
		if hasattr(torch, op):
			fn = getattr(torch, op)
			if callable(fn):
				return fn(*args, **kwargs)
		raise ValueError(f"Unsupported torch op: {op}")

