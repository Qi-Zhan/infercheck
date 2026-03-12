from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import torch

from graph import Graph, Node
from torch_execute import run_torch_op
from utils import special_input_value


@dataclass
class IndexPrecheckFailure:
    graph_path: str
    node_name: str
    node_src: str
    op: str
    indexed_dim: int
    index_min: int
    index_max: int
    dim_size: int
    reason: str


def _load_index_config_context(config_json: str | None) -> dict[str, Any]:
    if not config_json:
        return {}
    try:
        with open(config_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return {}
    keys = (
        "vocab_size",
        "max_position_embeddings",
        "original_max_position_embeddings",
        "model_max_length",
        "sliding_window",
    )
    return {k: payload[k] for k in keys if isinstance(payload.get(k), int)}


def _node_value(
    node: Node,
    cache: dict[int, Any],
    context: dict[str, Any],
):
    if node.id in cache:
        return cache[node.id]
    if node.op == "input":
        type_obj = node.type.clone() if hasattr(node.type, "clone") else node.type
        special = special_input_value(node.name, type_obj)
        value = special if special is not None else type_obj.materialize()
        cache[node.id] = value
        return value

    def convert(parameter):
        if isinstance(parameter, Node):
            return _node_value(parameter, cache, context)
        if isinstance(parameter, (list, tuple)):
            return parameter.__class__(convert(p) for p in parameter)
        if isinstance(parameter, slice):
            return slice(
                convert(parameter.start),
                convert(parameter.stop),
                convert(parameter.step),
            )
        return parameter

    args = [convert(arg) for arg in node.args]
    kwargs = {k: convert(v) for k, v in node.kwargs.items()}
    value = run_torch_op(node.op, args, kwargs, is_method=node.is_method)
    cache[node.id] = value
    return value


def _shape_dim_from_value_or_node(value, node: Node, dim: int) -> int | None:
    if isinstance(value, torch.Tensor) and value.dim() > dim:
        size = value.shape[dim]
        if isinstance(size, int):
            return size
    shape = getattr(getattr(node, "type", None), "shape", None)
    if isinstance(shape, tuple) and len(shape) > dim and isinstance(shape[dim], int):
        return shape[dim]
    return None


def _extract_int_range(value) -> tuple[int, int] | None:
    if isinstance(value, bool):
        return int(value), int(value)
    if isinstance(value, int):
        return value, value
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        if value.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
            torch.bool,
        ):
            return int(value.min().item()), int(value.max().item())
    return None


def _as_int(value) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        scalar = value.item()
        if isinstance(scalar, (bool, int)):
            return int(scalar)
    return None


def _make_failure(
    graph: Graph,
    node: Node,
    *,
    indexed_dim: int,
    index_min: int,
    index_max: int,
    dim_size: int,
    reason: str,
) -> IndexPrecheckFailure:
    return IndexPrecheckFailure(
        graph_path=graph.path,
        node_name=node.name,
        node_src=node.src,
        op=node.op,
        indexed_dim=indexed_dim,
        index_min=index_min,
        index_max=index_max,
        dim_size=dim_size,
        reason=reason,
    )


def _is_position_bound_cache_name(name: str) -> bool:
    lname = name.lower()
    return (
        "cos_sin_cache" in lname
        or "rotary_cache" in lname
        or ("cache" in lname and "position" in lname)
        or "embed_positions" in lname
        or "position_embeddings" in lname
        or "position_embedding" in lname
    )


def _declared_position_bound(context: dict[str, Any]) -> int | None:
    candidates = [
        context.get("model_max_length"),
        context.get("max_position_embeddings"),
        context.get("original_max_position_embeddings"),
    ]
    candidates = [v for v in candidates if isinstance(v, int) and v > 0]
    if not candidates:
        return None
    return max(candidates)


def _check_declared_position_bound(
    graph: Graph,
    node: Node,
    context: dict[str, Any],
) -> IndexPrecheckFailure | None:
    if node.op != "input" or not _is_position_bound_cache_name(node.name):
        return None
    shape = getattr(getattr(node, "type", None), "shape", None)
    if not (isinstance(shape, tuple) and len(shape) >= 1 and isinstance(shape[0], int)):
        return None
    dim_size = shape[0]
    declared = _declared_position_bound(context)
    if not isinstance(declared, int) or declared <= dim_size:
        return None
    return _make_failure(
        graph,
        node,
        indexed_dim=0,
        index_min=0,
        index_max=declared - 1,
        dim_size=dim_size,
        reason="declared position bound exceeds materialized cache size",
    )


def _check_embedding(
    graph: Graph,
    node: Node,
    cache: dict[int, Any],
    context: dict[str, Any],
) -> IndexPrecheckFailure | None:
    if len(node.args) < 2:
        return None
    index_arg, weight_arg = node.args[0], node.args[1]
    if not isinstance(index_arg, Node) or not isinstance(weight_arg, Node):
        return None
    index_range = _extract_int_range(_node_value(index_arg, cache, context))
    if index_range is None:
        return None
    dim_size = _shape_dim_from_value_or_node(None, weight_arg, 0)
    if dim_size is None:
        dim_size = context.get("vocab_size")
    if not isinstance(dim_size, int) or dim_size <= 0:
        return None
    index_min, index_max = index_range
    if index_min < 0 or index_max >= dim_size:
        return _make_failure(
            graph,
            node,
            indexed_dim=0,
            index_min=index_min,
            index_max=index_max,
            dim_size=dim_size,
            reason="embedding index out of range",
        )
    return None


def _check_index_select(
    graph: Graph,
    node: Node,
    cache: dict[int, Any],
    context: dict[str, Any],
) -> IndexPrecheckFailure | None:
    if len(node.args) < 3:
        return None
    source_arg, dim_arg, index_arg = node.args[0], node.args[1], node.args[2]
    if not isinstance(source_arg, Node):
        return None
    dim = _as_int(dim_arg)
    if dim is None:
        return None
    index_value = (
        _node_value(index_arg, cache, context) if isinstance(index_arg, Node) else index_arg
    )
    index_range = _extract_int_range(index_value)
    if index_range is None:
        return None
    source_value = None
    shape = getattr(getattr(source_arg, "type", None), "shape", None)
    source_rank = len(shape) if isinstance(shape, tuple) else None
    if source_rank is None:
        return None
    if dim < 0:
        dim += source_rank
    if dim < 0 or dim >= source_rank:
        return None
    dim_size = _shape_dim_from_value_or_node(source_value, source_arg, dim)
    if dim_size is None:
        return None
    index_min, index_max = index_range
    if index_min < 0 or index_max >= dim_size:
        return _make_failure(
            graph,
            node,
            indexed_dim=dim,
            index_min=index_min,
            index_max=index_max,
            dim_size=dim_size,
            reason="index_select index out of range",
        )
    return None


def _check_gather(
    graph: Graph,
    node: Node,
    cache: dict[int, Any],
    context: dict[str, Any],
) -> IndexPrecheckFailure | None:
    if len(node.args) < 3:
        return None
    source_arg, dim_arg, index_arg = node.args[0], node.args[1], node.args[2]
    if not isinstance(source_arg, Node):
        return None
    dim = _as_int(dim_arg)
    if dim is None:
        return None
    index_value = (
        _node_value(index_arg, cache, context) if isinstance(index_arg, Node) else index_arg
    )
    index_range = _extract_int_range(index_value)
    if index_range is None:
        return None
    source_value = None
    shape = getattr(getattr(source_arg, "type", None), "shape", None)
    source_rank = len(shape) if isinstance(shape, tuple) else None
    if source_rank is None:
        return None
    if dim < 0:
        dim += source_rank
    if dim < 0 or dim >= source_rank:
        return None
    dim_size = _shape_dim_from_value_or_node(source_value, source_arg, dim)
    if dim_size is None:
        return None
    index_min, index_max = index_range
    if index_min < 0 or index_max >= dim_size:
        return _make_failure(
            graph,
            node,
            indexed_dim=dim,
            index_min=index_min,
            index_max=index_max,
            dim_size=dim_size,
            reason="gather index out of range",
        )
    return None


def run_index_precheck(
    graphs: list[Graph],
    config_json: str | None,
    special_input_context: dict[str, Any] | None = None,
) -> IndexPrecheckFailure | None:
    context = _load_index_config_context(config_json)
    if special_input_context:
        context.update(special_input_context)

    for graph_index, graph in enumerate(graphs):
        cache: dict[int, Any] = {}
        for node in graph.nodes:
            failure = _check_declared_position_bound(graph, node, context)
            if failure is not None:
                return failure
            if node.op == "torch.nn.functional.embedding":
                failure = _check_embedding(graph, node, cache, context)
            elif node.op == "index_select":
                failure = _check_index_select(graph, node, cache, context)
            elif node.op == "gather":
                failure = _check_gather(graph, node, cache, context)
            else:
                failure = None
            if failure is not None:
                return failure
    return None
