import contextlib
import io
from pathlib import Path

import torch
from safetensors.torch import save_model as save_safetensors_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


CASE_DIR = Path("experiments/new/olmoe_clip_qkv_prefix").resolve()
OUT_DIR = CASE_DIR / "vllm"

HIDDEN_STATES = torch.tensor(
    [[[2.0, -1.0, 0.5, -0.5], [1.5, -2.0, 3.0, -4.0]]],
    dtype=torch.float32,
)
Q_PROJ = torch.eye(4, dtype=torch.float32)
K_PROJ = 2.0 * torch.eye(4, dtype=torch.float32)
V_PROJ = 3.0 * torch.eye(4, dtype=torch.float32)
QKV_PROJ = torch.cat((Q_PROJ, K_PROJ, V_PROJ), dim=0)
Q_NORM = torch.ones(4, dtype=torch.float32)
K_NORM = torch.ones(4, dtype=torch.float32)


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


class OlmoeClipQKVVllm(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_states = nn.Parameter(HIDDEN_STATES.clone(), requires_grad=False)
        self.qkv_proj_weight = nn.Parameter(QKV_PROJ.clone(), requires_grad=False)
        self.q_norm_weight = nn.Parameter(Q_NORM.clone(), requires_grad=False)
        self.k_norm_weight = nn.Parameter(K_NORM.clone(), requires_grad=False)

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5):
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        return weight * x

    def forward(self):
        qkv = torch.nn.functional.linear(self.hidden_states, self.qkv_proj_weight, None)
        q, k, v = qkv.split([4, 4, 4], dim=-1)
        q = self._rms_norm(q, self.q_norm_weight)
        k = self._rms_norm(k, self.k_norm_weight)
        return torch.cat((q, k, v), dim=-1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = OlmoeClipQKVVllm().eval()
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = OlmoeClipQKVVllm().eval()
        compiled = torch.compile(fake, backend=my_compiler, fullgraph=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compiled()
        readable = buf.getvalue()

    (OUT_DIR / "computation_graph.py").write_text(readable, encoding="utf-8")
    save_safetensors_model(model, str(OUT_DIR / "model_rank-0-part-0.safetensors"))


if __name__ == "__main__":
    main()
