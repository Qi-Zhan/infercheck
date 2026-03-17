import contextlib
import io
from pathlib import Path

import torch
from safetensors.torch import save_model as save_safetensors_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


CASE_DIR = Path("experiments/new/olmoe_clip_qkv_prefix").resolve()
OUT_DIR = CASE_DIR / "transformers"

HIDDEN_STATES = torch.tensor(
    [[[2.0, -1.0, 0.5, -0.5], [1.5, -2.0, 3.0, -4.0]]],
    dtype=torch.float32,
)
Q_PROJ = torch.eye(4, dtype=torch.float32)
K_PROJ = 2.0 * torch.eye(4, dtype=torch.float32)
V_PROJ = 3.0 * torch.eye(4, dtype=torch.float32)
Q_NORM = torch.ones(4, dtype=torch.float32)
K_NORM = torch.ones(4, dtype=torch.float32)
CLIP_QKV = 0.1


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


class OlmoeClipQKVTransformers(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_states = nn.Parameter(HIDDEN_STATES.clone(), requires_grad=False)
        self.q_proj_weight = nn.Parameter(Q_PROJ.clone(), requires_grad=False)
        self.k_proj_weight = nn.Parameter(K_PROJ.clone(), requires_grad=False)
        self.v_proj_weight = nn.Parameter(V_PROJ.clone(), requires_grad=False)
        self.q_norm_weight = nn.Parameter(Q_NORM.clone(), requires_grad=False)
        self.k_norm_weight = nn.Parameter(K_NORM.clone(), requires_grad=False)

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5):
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        return weight * x

    def forward(self):
        q = torch.nn.functional.linear(self.hidden_states, self.q_proj_weight, None)
        k = torch.nn.functional.linear(self.hidden_states, self.k_proj_weight, None)
        v = torch.nn.functional.linear(self.hidden_states, self.v_proj_weight, None)
        q = self._rms_norm(q, self.q_norm_weight)
        k = self._rms_norm(k, self.k_norm_weight)
        q = q.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        k = k.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        v = v.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        return torch.cat((q, k, v), dim=-1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = OlmoeClipQKVTransformers().eval()
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = OlmoeClipQKVTransformers().eval()
        compiled = torch.compile(fake, backend=my_compiler, fullgraph=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compiled()
        readable = buf.getvalue()

    (OUT_DIR / "computation_graph.py").write_text(readable, encoding="utf-8")
    save_safetensors_model(model, str(OUT_DIR / "model_rank-0-part-0.safetensors"))


if __name__ == "__main__":
    main()
