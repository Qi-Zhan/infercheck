import torch


class GraphModule(torch.nn.Module):
    def forward(
        self,
        s72: "Sym(s72)",
        L_input_ids_: "i32[s72]",
        L_self_modules_embed_tokens_parameters_qweight_: "u8[32000, 672]",
    ):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_qweight_ = (
            L_self_modules_embed_tokens_parameters_qweight_
        )

        long: "i64[s72]" = l_input_ids_.long()
        _apply_gguf_embedding: "f32[s72, 2048]" = torch.ops.vllm._apply_gguf_embedding(
            long,
            l_self_modules_embed_tokens_parameters_qweight_,
            10,
            2048,
            dtype=torch.float32,
        )
        return (_apply_gguf_embedding,)
