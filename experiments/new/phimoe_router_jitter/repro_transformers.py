import contextlib
import io
import os
from pathlib import Path

import torch
from safetensors.torch import save_model as save_safetensors_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers.models.phimoe.modeling_phimoe import sparsemixer


CASE_DIR = Path("experiments/new/phimoe_router_jitter").resolve()
OUT_DIR = CASE_DIR / "transformers"

ROUTER_LOGITS = torch.tensor(
    [
        [1.0, 0.92, 0.10, -0.20],
        [0.50, 0.45, 0.44, -0.20],
    ],
    dtype=torch.float32,
)


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


class RouterOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.router_logits = nn.Parameter(ROUTER_LOGITS.clone(), requires_grad=False)

    def forward(self):
        return sparsemixer(
            self.router_logits,
            jitter_eps=0.2,
            training=False,
            top_k=2,
        )


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = RouterOnly().eval()
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = RouterOnly().eval()
        compiled = torch.compile(fake, backend=my_compiler, fullgraph=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compiled()
        readable = buf.getvalue().replace("-inf", "-1000000000.0")

    (OUT_DIR / "computation_graph.py").write_text(readable, encoding="utf-8")
    save_safetensors_model(model, str(OUT_DIR / "model_rank-0-part-0.safetensors"))


if __name__ == "__main__":
    main()
