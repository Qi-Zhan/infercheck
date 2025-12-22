import torch
from transformers import AutoConfig
from transformers import GPT2Model
from torch._subclasses.fake_tensor import FakeTensorMode


def my_compiler(gm: torch.fx.GraphModule, example_inputs):
    gm.print_readable()
    return gm.forward  # return a python callable


with FakeTensorMode():
    config = AutoConfig.from_pretrained(
        "codelion/gpt-2-70m",
    )
    model = GPT2Model(config)
    model = model.to(torch.bfloat16)
    model = model.eval()  # set to eval mode, dropout=False
    optimized_mod = torch.compile(model, backend=my_compiler, fullgraph=True)
    inputs_ids = torch.tensor([1, 2, 3, 4, 5])
    position_ids = torch.tensor([1, 2, 3, 4, 5])
    torch._dynamo.mark_dynamic(inputs_ids, 0)
    torch._dynamo.mark_dynamic(position_ids, 0)
    optimized_mod(
        input_ids=inputs_ids,
        position_ids=position_ids,
        output_hidden_states=False,
        output_attentions=False,
        use_cache=False,
    )
