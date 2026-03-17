import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util import clear_vllm_compile_cache, copy_triton_computation_graphs_to
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models import olmo as olmo_mod
from vllm.model_executor.models.utils import is_pp_missing_parameter
from vllm_save_dict import save_model


class BuggyOlmoMLP(nn.Module):
    """Recreate the old TP bug by sharding fused gate/up contiguously."""

    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_up_proj = ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act_fn = SiluAndMul()
        self.down_proj = RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


def buggy_load_weights(self, weights):
    stacked_params_mapping = [
        ("qkv_proj", "q_proj", "q"),
        ("qkv_proj", "k_proj", "k"),
        ("qkv_proj", "v_proj", "v"),
    ]
    params_dict = dict(self.named_parameters(remove_duplicate=False))
    loaded_params: set[str] = set()
    pending_gate_up: dict[str, dict[str, torch.Tensor]] = {}

    for name, loaded_weight in weights:
        handled = False
        for param_name, weight_name, shard_id in stacked_params_mapping:
            if weight_name not in name:
                continue
            handled = True
            name = name.replace(weight_name, param_name)
            if name.endswith(".bias") and name not in params_dict:
                break
            if is_pp_missing_parameter(name, self):
                break
            param = params_dict[name]
            param.weight_loader(param, loaded_weight, shard_id)
            loaded_params.add(name)
            break
        if handled:
            continue

        if ".gate_proj." in name or ".up_proj." in name:
            target_name = name.replace(".gate_proj.", ".gate_up_proj.")
            target_name = target_name.replace(".up_proj.", ".gate_up_proj.")
            if target_name.endswith(".bias") and target_name not in params_dict:
                continue
            if is_pp_missing_parameter(target_name, self):
                continue
            slot = "gate" if ".gate_proj." in name else "up"
            entry = pending_gate_up.setdefault(target_name, {})
            entry[slot] = loaded_weight
            if "gate" in entry and "up" in entry:
                fused = torch.cat([entry["gate"], entry["up"]], dim=0)
                param = params_dict[target_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, fused)
                loaded_params.add(target_name)
                del pending_gate_up[target_name]
            continue

        if name.endswith(".bias") and name not in params_dict:
            continue
        if is_pp_missing_parameter(name, self):
            continue
        param = params_dict[name]
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, loaded_weight)
        loaded_params.add(name)

    if pending_gate_up:
        raise RuntimeError(f"Incomplete gate/up pairs: {sorted(pending_gate_up)}")
    return loaded_params


def apply_buggy_patch():
    olmo_mod.OlmoMLP = BuggyOlmoMLP
    olmo_mod.OlmoModel.load_weights = buggy_load_weights


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.05)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=16)
    parser.add_argument("--prompt", default="Hello, my name is")
    parser.add_argument(
        "--file-pattern",
        default=ShardedStateLoader.DEFAULT_PATTERN,
    )
    parser.add_argument("--max-file-size", type=int, default=50 * 1024**3)
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    apply_buggy_patch()
    ShardedStateLoader.save_model = staticmethod(save_model)
    clear_vllm_compile_cache()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        dtype="float32",
    )
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
    try:
        llm.generate([args.prompt], sampling_params)
    finally:
        copied = copy_triton_computation_graphs_to(args.output)
        print(f"copied_graphs={copied}")

    llm.llm_engine.engine_core.save_sharded_state(
        path=args.output,
        pattern=args.file_pattern,
        max_size=args.max_file_size,
    )
    print(f"saved_state={args.output}")


if __name__ == "__main__":
    main()
