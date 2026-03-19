import argparse
import gc
import json
import logging
from collections.abc import Sequence

from gpu_select import auto_select_visible_gpu


_AUTO_SELECTED_GPU = auto_select_visible_gpu()

from config import setup_logging
from convert import Converter
from graph import Graph, Node
from infer_input import InputRelation, load_relations_from_json
from relation import Concat
from torch_execute import run_torch_op
from utils import (
    configure_unified_attention_from_config_dict,
    reset_unified_attention_config,
    special_input_value,
)
from config import DEVICE

import torch


setup_logging()

logger = logging.getLogger(__name__)

if _AUTO_SELECTED_GPU is not None:
    logger.info("Auto-selected GPU %s via CUDA_VISIBLE_DEVICES", _AUTO_SELECTED_GPU)

# Match main.py so graph execution stays deterministic.
torch.empty = torch.zeros
torch.manual_seed(1000)


_FLOAT_DTYPES = {
    "none": None,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _normalize_dtype_spec(value, float_dtype: torch.dtype | None):
    if float_dtype is None:
        return value
    if isinstance(value, torch.dtype):
        if value.is_floating_point:
            return float_dtype
        return value
    return value


def _promote_value(value, float_dtype: torch.dtype | None):
    if float_dtype is None:
        return value
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and value.dtype != float_dtype:
            return value.to(float_dtype)
        return value
    if isinstance(value, list):
        return [_promote_value(v, float_dtype) for v in value]
    if isinstance(value, tuple):
        return tuple(_promote_value(v, float_dtype) for v in value)
    if isinstance(value, dict):
        return {k: _promote_value(v, float_dtype) for k, v in value.items()}
    value = _normalize_dtype_spec(value, float_dtype)
    return value


def _materialize_input(node: Node, float_dtype: torch.dtype | None):
    dtype_obj = node.type.clone() if hasattr(node.type, "clone") else node.type
    value = special_input_value(node.name, dtype_obj)
    if value is None:
        value = dtype_obj.materialize()
    return value


def _to_host_value(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, list):
        return [_to_host_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_host_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _to_host_value(v) for k, v in value.items()}
    cpu_method = getattr(value, "cpu", None)
    device = getattr(value, "device", None)
    if callable(cpu_method) and getattr(device, "type", None) != "cpu":
        return cpu_method()
    return value


def _to_execution_value(value):
    if isinstance(value, torch.Tensor):
        return value.to(DEVICE)
    if isinstance(value, list):
        return [_to_execution_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_execution_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _to_execution_value(v) for k, v in value.items()}
    return value


def _apply_ops(current, relation: InputRelation):
    value = current
    for op in relation.kind:
        if isinstance(op, Concat):
            assert isinstance(value, list), "Concat expects multiple source tensors"
            value = op.apply(value)
            continue
        if isinstance(value, list):
            value = [op.apply(item) for item in value]
            continue
        value = op.apply(value)
    if isinstance(value, list):
        assert len(value) == 1, "Relation resolution must end in a single value"
        value = value[0]
    return value


def _align_inputs(
    left_graph: Graph,
    right_graph: Graph,
    relations: list[InputRelation],
    float_dtype: torch.dtype | None,
):
    left_values = {
        node.name: _to_host_value(_materialize_input(node, float_dtype))
        for node in left_graph.inputs
    }
    right_values = {
        node.name: _to_host_value(_materialize_input(node, float_dtype))
        for node in right_graph.inputs
    }

    left_names = {node.name for node in left_graph.inputs}
    right_names = {node.name for node in right_graph.inputs}
    missing_left: set[str] = set()
    missing_right: set[str] = set()

    for relation in relations:
        if not all(name in left_values for name in relation.left):
            missing_left.update(name for name in relation.left if name not in left_values)
            continue
        if not all(name in right_values for name in relation.right):
            missing_right.update(
                name for name in relation.right if name not in right_values
            )
            continue

        if relation.reverse:
            source_values = [right_values[name] for name in relation.right]
            target_names = relation.left
            target_values = left_values
        else:
            source_values = [left_values[name] for name in relation.left]
            target_names = relation.right
            target_values = right_values

        current = source_values if len(source_values) > 1 else source_values[0]
        target = _to_host_value(_apply_ops(current, relation))
        if len(target_names) != 1:
            raise NotImplementedError(
                "run.py only supports relations that resolve to a single target input"
            )
        target_values[target_names[0]] = target

    if missing_left or missing_right:
        logger.warning(
            "Skipped relations with missing inputs. Left missing: %s, Right missing: %s",
            sorted(missing_left),
            sorted(missing_right),
        )

    return left_values, right_values


def _resolve_arg(arg, env):
    if isinstance(arg, Node):
        return env[arg.id]
    if isinstance(arg, list):
        return [_resolve_arg(item, env) for item in arg]
    if isinstance(arg, tuple):
        return tuple(_resolve_arg(item, env) for item in arg)
    if isinstance(arg, slice):
        return slice(
            _resolve_arg(arg.start, env),
            _resolve_arg(arg.stop, env),
            _resolve_arg(arg.step, env),
        )
    return arg


def _normalize_value(value):
    if isinstance(value, torch.Tensor):
        return value.contiguous()
    if isinstance(value, list):
        return [_normalize_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalize_value(v) for v in value)
    return value


@torch.no_grad()
def _run_graph(graph: Graph, inputs: dict[str, object], float_dtype: torch.dtype | None):
    env: dict[int, object] = {}
    for node in graph.nodes:
        if node.op == "input":
            env[node.id] = inputs[node.name]
            continue
        args = [_promote_value(_resolve_arg(arg, env), float_dtype) for arg in node.args]
        kwargs = {
            key: _promote_value(_resolve_arg(value, env), float_dtype)
            for key, value in node.kwargs.items()
        }
        env[node.id] = _normalize_value(
            _promote_value(
                run_torch_op(node.op, args, kwargs, is_method=node.is_method),
                float_dtype,
            )
        )
    return [_resolve_arg(output, env) for output in graph.outputs]


def _flatten_outputs(value, prefix="output"):
    if isinstance(value, torch.Tensor):
        return [(prefix, value)]
    if isinstance(value, (list, tuple)):
        flat = []
        for index, item in enumerate(value):
            flat.extend(_flatten_outputs(item, f"{prefix}[{index}]"))
        return flat
    return [(prefix, value)]


def _compare_leaf(path: str, left, right, atol: float, rtol: float):
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        compared_shape = tuple(left.shape)
        flattened = False
        if left.shape != right.shape:
            if left.numel() != right.numel():
                return False, f"{path}: shape mismatch {tuple(left.shape)} vs {tuple(right.shape)}"
            left = left.reshape(-1)
            right = right.reshape(-1)
            compared_shape = ("flattened", left.numel())
            flattened = True
        if left.dtype != right.dtype and left.is_floating_point() and right.is_floating_point():
            left = left.to(torch.float64)
            right = right.to(torch.float64)
        if left.is_floating_point() or right.is_floating_point():
            left_cmp = left.to(torch.float64)
            right_cmp = right.to(torch.float64)
            result = torch.allclose(left_cmp, right_cmp, atol=atol, rtol=rtol)
            diff = (left_cmp - right_cmp).abs()
            max_abs = diff.max().item() if diff.numel() else 0.0
            shape_desc = f"shape={compared_shape}"
            if flattened:
                shape_desc += " flattened_from_mismatch=True"
            return (
                result,
                f"{path}: allclose={result} {shape_desc} max_abs_diff={max_abs:.6g}",
            )
        result = torch.equal(left, right)
        shape_desc = f"shape={compared_shape}"
        if flattened:
            shape_desc += " flattened_from_mismatch=True"
        return result, f"{path}: equal={result} {shape_desc}"

    if isinstance(left, Sequence) or isinstance(right, Sequence):
        return False, f"{path}: unsupported nested comparison at leaf"

    result = left == right
    return result, f"{path}: equal={result} left={left!r} right={right!r}"


def run(
    f_path: str,
    g_paths: list[str],
    relations_path: str,
    *,
    config_path: str | None,
    float_dtype: torch.dtype | None,
    atol: float,
    rtol: float,
) -> bool:
    if config_path:
        with open(config_path, "r", encoding="utf-8") as handle:
            configure_unified_attention_from_config_dict(json.load(handle))
    else:
        reset_unified_attention_config()

    left_graph = Converter.convert(f_path)
    if len(g_paths) == 1:
        right_graph = Converter.convert(g_paths[0])
    else:
        right_parts = [Converter.convert(path, suffix=f"_{i}") for i, path in enumerate(g_paths)]
        assert len(right_parts) == 2, "Currently only support merging two graphs."
        right_graph = Graph.union_parallel(right_parts[0], right_parts[1])

    relations = load_relations_from_json(relations_path)
    left_host_inputs, right_host_inputs = _align_inputs(
        left_graph,
        right_graph,
        relations,
        float_dtype=float_dtype,
    )

    logger.info("Running %s", left_graph.path)
    left_outputs = _to_host_value(
        _run_graph(
            left_graph,
            {name: _to_execution_value(value) for name, value in left_host_inputs.items()},
            float_dtype,
        )
    )
    del left_host_inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Running %s", right_graph.path)
    right_outputs = _to_host_value(
        _run_graph(
            right_graph,
            {name: _to_execution_value(value) for name, value in right_host_inputs.items()},
            float_dtype,
        )
    )
    del right_host_inputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    left_flat = []
    for index, output in enumerate(left_outputs):
        left_flat.extend(_flatten_outputs(output, f"left[{index}]"))
    right_flat = []
    for index, output in enumerate(right_outputs):
        right_flat.extend(_flatten_outputs(output, f"right[{index}]"))

    if len(left_flat) != len(right_flat):
        logger.error(
            "Output arity mismatch: %d leaves vs %d leaves",
            len(left_flat),
            len(right_flat),
        )
        return False

    ok = True
    for (left_path, left_value), (right_path, right_value) in zip(left_flat, right_flat):
        result, message = _compare_leaf(left_path.replace("left", "output"), left_value, right_value, atol, rtol)
        logger.info("%s | peer=%s", message, right_path)
        ok = ok and result

    if ok:
        logger.info("All final outputs are allclose.")
    else:
        logger.error("Final outputs are not allclose.")

    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run two computation graphs with aligned inputs and compare final outputs"
    )
    parser.add_argument(
        "--f_path", help="Path to the first traced model graph", required=True
    )
    parser.add_argument(
        "--g_path",
        help="Path to the second traced model graph",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--relations",
        help="Path to a JSON file describing input relations generated by infer_input",
        required=True,
    )
    parser.add_argument(
        "--config",
        help="Optional model config used to specialize run.py-only execution helpers",
        required=False,
    )
    parser.add_argument(
        "--float_dtype",
        choices=sorted(_FLOAT_DTYPES.keys()),
        default="float32",
        help="Force all floating-point tensors and dtype arguments in execution to this dtype",
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()

    result = run(
        args.f_path,
        args.g_path,
        args.relations,
        config_path=args.config,
        float_dtype=_FLOAT_DTYPES[args.float_dtype],
        atol=args.atol,
        rtol=args.rtol,
    )
    if not result:
        raise SystemExit(1)
