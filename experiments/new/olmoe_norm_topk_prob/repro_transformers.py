import contextlib
import io
from pathlib import Path

import torch
from safetensors.torch import save_model as save_safetensors_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


CASE_DIR = Path("experiments/new/olmoe_norm_topk_prob").resolve()
OUT_DIR = CASE_DIR / "transformers"

HIDDEN_STATES = torch.tensor(
    [[[0.9, -0.5, 0.2, 1.1], [1.3, 0.4, -0.8, 0.6]]],
    dtype=torch.float32,
)
GATE_WEIGHT = torch.tensor(
    [
        [0.8, 0.1, -0.4, 0.3],
        [0.5, -0.2, 0.7, 0.1],
        [-0.3, 0.9, 0.2, -0.6],
        [0.4, 0.6, -0.1, 0.8],
    ],
    dtype=torch.float32,
)


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


class OlmoeNormTopKProbTransformers(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_states = nn.Parameter(HIDDEN_STATES.clone(), requires_grad=False)
        self.gate_weight = nn.Parameter(GATE_WEIGHT.clone(), requires_grad=False)

    def forward(self):
        hidden_states = self.hidden_states.view(-1, self.hidden_states.shape[-1])
        router_logits = torch.nn.functional.linear(hidden_states, self.gate_weight, None)
        routing_weights = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_experts = torch.topk(routing_weights, 2, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        return routing_weights.to(hidden_states.dtype), top_weights.to(hidden_states.dtype), top_experts


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = OlmoeNormTopKProbTransformers().eval()
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = OlmoeNormTopKProbTransformers().eval()
        compiled = torch.compile(fake, backend=my_compiler, fullgraph=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compiled()
        readable = buf.getvalue()

    (OUT_DIR / "computation_graph.py").write_text(readable, encoding="utf-8")
    save_safetensors_model(model, str(OUT_DIR / "model_rank-0-part-0.safetensors"))


if __name__ == "__main__":
    main()
