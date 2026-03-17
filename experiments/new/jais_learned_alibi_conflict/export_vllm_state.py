import os
from pathlib import Path
import sys

from vllm import LLM, SamplingParams
from vllm.model_executor.model_loader import ShardedStateLoader

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util import clear_vllm_compile_cache, copy_triton_computation_graphs_to
from vllm_save_dict import save_model


def main():
    out_dir = Path("experiments/new/jais_learned_alibi_conflict/vllm")
    out_dir.mkdir(parents=True, exist_ok=True)

    ShardedStateLoader.save_model = staticmethod(save_model)
    clear_vllm_compile_cache()

    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    llm = LLM(
        model="local_models/jais_learned_model",
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.08,
        max_model_len=16,
        max_num_seqs=4,
        dtype="float32",
    )
    try:
        llm.generate(["Hello"], SamplingParams(max_tokens=1, temperature=0.0))
    finally:
        copied = copy_triton_computation_graphs_to(str(out_dir))
        print(f"copied_graphs={copied}")

    llm.llm_engine.engine_core.save_sharded_state(
        path=str(out_dir),
        pattern=ShardedStateLoader.DEFAULT_PATTERN,
        max_size=50 * 1024**3,
    )
    print(out_dir)


if __name__ == "__main__":
    main()
