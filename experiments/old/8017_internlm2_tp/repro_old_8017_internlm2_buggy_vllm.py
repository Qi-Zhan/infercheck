import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util import clear_vllm_compile_cache, copy_triton_computation_graphs_to
from vllm import LLM, SamplingParams
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm.model_executor.models import internlm2 as internlm2_mod
from vllm_save_dict import save_model


def buggy_split_qkv(self, qkv: torch.Tensor):
    # Historical bug: TP shards were interpreted locally as if each shard
    # already contained the final [q, k, v] layout, skipping the all-gather
    # + interleaved regrouping required by InternLM2.
    qkv = qkv.view(-1, self.num_kv_heads, self.key_value_groups + 2, self.head_dim)
    q, k, v = torch.split(qkv, [self.key_value_groups, 1, 1], dim=2)
    q = q.reshape(-1, self.q_size)
    k = k.reshape(-1, self.kv_size)
    v = v.reshape(-1, self.kv_size)
    return q, k, v


def apply_buggy_patch():
    internlm2_mod.InternLM2Attention.split_qkv = buggy_split_qkv


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.08)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=16)
    parser.add_argument("--prompt", default="Hello, my name is")
    parser.add_argument(
        "--file-pattern",
        default=ShardedStateLoader.DEFAULT_PATTERN,
    )
    parser.add_argument("--max-file-size", type=int, default=50 * 1024**3)
    parser.add_argument("--buggy", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    if args.buggy:
        apply_buggy_patch()
    ShardedStateLoader.save_model = staticmethod(save_model)
    clear_vllm_compile_cache()

    os.environ["VLLM_TP"] = str(args.tensor_parallel_size)
    os.environ["VLLM_PP"] = "1"

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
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
