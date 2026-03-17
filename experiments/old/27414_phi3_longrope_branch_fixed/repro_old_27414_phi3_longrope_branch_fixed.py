import contextlib
import io
import json
import os
from pathlib import Path
from types import MethodType

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM


ROOT = Path("scratch/phi27414_branch_fixed")
MODEL_DIR = Path("local_models/phi27414_model")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


def capture_graph(module: torch.nn.Module, **kwargs) -> str:
    module.eval()
    compiled = torch.compile(module, backend=my_compiler, fullgraph=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        compiled(**kwargs)
    return buf.getvalue()


def to_safetensors(state_dict: dict[str, torch.Tensor], path: Path) -> None:
    save_file({k: v.detach().cpu().contiguous() for k, v in state_dict.items()}, str(path))


def _bind_fixed_rope(module: torch.nn.Module, branch: str) -> None:
    assert branch in {"short", "long"}
    rotary = module.model.rotary_emb

    def fixed_forward(self, x, position_ids, *, _branch=branch):
        target_seq_len = (
            self.config.original_max_position_embeddings + 1
            if _branch == "long"
            else self.config.original_max_position_embeddings
        )
        inv_freq, attention_scaling = self.rope_init_fn(
            self.config,
            x.device,
            seq_len=target_seq_len,
        )
        inv_freq_expanded = (
            inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * attention_scaling
            sin = emb.sin() * attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    rotary.forward = MethodType(fixed_forward, rotary)


def build_graph(branch: str) -> None:
    out_dir = ROOT / branch
    ensure_dir(out_dir)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    _bind_fixed_rope(model, branch)

    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)

    graph = capture_graph(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )
    (out_dir / "computation_graph.py").write_text(graph, encoding="utf-8")
    to_safetensors(model.state_dict(), out_dir / "model_rank-0-part-0.safetensors")

    config = model.config.to_dict()
    config["infercheck_fixed_longrope_branch"] = branch
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dir(ROOT)
    build_graph("short")
    build_graph("long")
    print(ROOT)


if __name__ == "__main__":
    main()
