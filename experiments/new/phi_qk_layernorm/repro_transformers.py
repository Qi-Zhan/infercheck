import contextlib
import io
import os
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_model as save_safetensors_model
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers.models.phi.modeling_phi import PhiForCausalLM


CASE_DIR = Path("experiments/new/phi_qk_layernorm").resolve()
MODEL = CASE_DIR / "model"
OUT_DIR = CASE_DIR / "transformers"


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward


class ModelOnly(nn.Module):
    def __init__(self, model: PhiForCausalLM):
        super().__init__()
        self.model = model.model

    def forward(self, input_ids, position_ids):
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
        )[0]


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = PhiForCausalLM.from_pretrained(str(MODEL), trust_remote_code=False).eval()
    graph_model = ModelOnly(model).eval()

    with FakeTensorMode():
        config = transformers.AutoConfig.from_pretrained(str(MODEL), trust_remote_code=False)
        fake = ModelOnly(PhiForCausalLM._from_config(config).eval()).eval()
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        position_ids = torch.tensor([[0, 1, 2, 3, 4]])
        torch._dynamo.mark_dynamic(input_ids, 1)
        torch._dynamo.mark_dynamic(position_ids, 1)
        compiled = torch.compile(fake, backend=my_compiler, fullgraph=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compiled(input_ids, position_ids)
        readable = buf.getvalue()

    (OUT_DIR / "computation_graph.py").write_text(readable, encoding="utf-8")
    save_safetensors_model(model, str(OUT_DIR / "model_rank-0-part-0.safetensors"))


if __name__ == "__main__":
    main()
