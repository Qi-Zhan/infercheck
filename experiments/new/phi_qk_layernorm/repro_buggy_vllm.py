import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vllm import LLM
from vllm.inputs import TokensPrompt
from vllm.model_executor.models import phi as phi_mod
from vllm.model_executor.model_loader import ShardedStateLoader

from util import clear_vllm_compile_cache, copy_triton_computation_graphs_to


CASE_DIR = Path("experiments/new/phi_qk_layernorm").resolve()
MODEL = str(CASE_DIR / "model")
OUT_DIR = CASE_DIR / "vllm"


def _patched_load_weights(self, weights):
    filtered = []
    for name, tensor in weights:
        if ".self_attn.q_layernorm." in name or ".self_attn.k_layernorm." in name:
            continue
        filtered.append((name, tensor))
    loader = phi_mod.AutoWeightsLoader(self)
    return loader.load_weights(filtered)


def save_model(model, path: str, pattern: str | None = None, max_size: int | None = None):
    from safetensors.torch import save_model as save_safetensors_model

    if pattern is None:
        pattern = ShardedStateLoader.DEFAULT_PATTERN
    filename = pattern.format(rank=0, part=0)
    save_safetensors_model(model, os.path.join(path, filename))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ShardedStateLoader.save_model = staticmethod(save_model)
    phi_mod.PhiForCausalLM.load_weights = _patched_load_weights
    clear_vllm_compile_cache()

    llm = LLM(
        model=MODEL,
        tokenizer=MODEL,
        trust_remote_code=False,
        skip_tokenizer_init=True,
        gpu_memory_utilization=0.2,
        max_model_len=64,
    )
    try:
        llm.generate(
            [TokensPrompt(prompt_token_ids=[1, 2, 3, 4, 5])],
            use_tqdm=False,
        )
    finally:
        copied = copy_triton_computation_graphs_to(str(OUT_DIR))
        print(f"copied_graphs={copied}")
    llm.llm_engine.engine_core.save_sharded_state(path=str(OUT_DIR))


if __name__ == "__main__":
    main()
