from pathlib import Path
import sys

from safetensors.torch import save_model
from transformers import AutoModelForCausalLM


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    model_dir = Path("local_models/jais_learned_model")
    out_dir = Path("experiments/new/jais_learned_alibi_conflict/transformers")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True)
    save_model(model, out_dir / "model_rank-0-part-0.safetensors")
    print(out_dir / "model_rank-0-part-0.safetensors")


if __name__ == "__main__":
    main()
