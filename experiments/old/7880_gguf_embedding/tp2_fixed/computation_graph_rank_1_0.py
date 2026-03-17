import torch


class GraphModule(torch.nn.Module):
    def forward(
        self,
        s72: "Sym(s72)",
        L_input_ids_: "i32[s72]",
        L_self_modules_embed_tokens_parameters_qweight_: "u8[16000, 672]",
    ):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_qweight_ = (
            L_self_modules_embed_tokens_parameters_qweight_
        )

        ge: "b8[s72]" = l_input_ids_ >= 16000
        lt: "b8[s72]" = l_input_ids_ < 32000
        and_: "b8[s72]" = ge & lt
        ge_1: "b8[s72]" = l_input_ids_ >= 32000
        lt_1: "b8[s72]" = l_input_ids_ < 32000
        and__1: "b8[s72]" = ge_1 & lt_1
        mul: "i64[s72]" = 16000 * and_
        mul_1: "i64[s72]" = 16000 * and__1
        add: "i64[s72]" = mul + mul_1
        or_: "b8[s72]" = and_ | and__1
        sub: "i64[s72]" = l_input_ids_ - add
        mul_2: "i64[s72]" = or_ * sub
        invert: "b8[s72]" = ~or_
        long: "i64[s72]" = mul_2.long()
        _apply_gguf_embedding: "f32[s72, 2048]" = torch.ops.vllm._apply_gguf_embedding(
            long,
            l_self_modules_embed_tokens_parameters_qweight_,
            10,
            2048,
            dtype=torch.float32,
        )
        unsqueeze: "b8[s72, 1]" = invert.unsqueeze(-1)
        masked_fill_: "f32[s72, 2048]" = _apply_gguf_embedding.masked_fill_(
            unsqueeze, 0
        )
        all_reduce: "f32[s72, 2048]" = torch.ops.vllm.all_reduce(
            _apply_gguf_embedding, group_name="tp:0"
        )
        return (all_reduce,)
