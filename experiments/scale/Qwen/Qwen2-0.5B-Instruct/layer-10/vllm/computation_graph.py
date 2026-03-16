from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_embed_tokens_parameters_weight_: "bf16[151936, 896]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]", s80: "Sym(s72)", L_positions_: "i64[s72]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", L_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", L_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", L_self_modules_norm_parameters_weight_: "bf16[896]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_embed_tokens_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_0 = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem_0, s72, getitem_1, getitem_2, getitem_3);  getitem_0 = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, getitem_4, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = getitem_4 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8);  getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, getitem_9, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_8 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = getitem_9 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_10 = submod_4[0]
        getitem_11 = submod_4[1]
        getitem_12 = submod_4[2]
        getitem_13 = submod_4[3]
        getitem_14 = submod_4[4];  submod_4 = None
        submod_5 = self.submod_5(getitem_10, s72, getitem_11, getitem_12, getitem_13);  getitem_10 = getitem_11 = getitem_12 = submod_5 = None
        submod_6 = self.submod_6(getitem_13, s72, l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_, getitem_14, l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_13 = l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = getitem_14 = l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_15 = submod_6[0]
        getitem_16 = submod_6[1]
        getitem_17 = submod_6[2]
        getitem_18 = submod_6[3]
        getitem_19 = submod_6[4];  submod_6 = None
        submod_7 = self.submod_7(getitem_15, s72, getitem_16, getitem_17, getitem_18);  getitem_15 = getitem_16 = getitem_17 = submod_7 = None
        submod_8 = self.submod_8(getitem_18, s72, l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_, getitem_19, l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_18 = l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = getitem_19 = l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_20 = submod_8[0]
        getitem_21 = submod_8[1]
        getitem_22 = submod_8[2]
        getitem_23 = submod_8[3]
        getitem_24 = submod_8[4];  submod_8 = None
        submod_9 = self.submod_9(getitem_20, s72, getitem_21, getitem_22, getitem_23);  getitem_20 = getitem_21 = getitem_22 = submod_9 = None
        submod_10 = self.submod_10(getitem_23, s72, l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_, getitem_24, l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_23 = l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = getitem_24 = l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_25 = submod_10[0]
        getitem_26 = submod_10[1]
        getitem_27 = submod_10[2]
        getitem_28 = submod_10[3]
        getitem_29 = submod_10[4];  submod_10 = None
        submod_11 = self.submod_11(getitem_25, s72, getitem_26, getitem_27, getitem_28);  getitem_25 = getitem_26 = getitem_27 = submod_11 = None
        submod_12 = self.submod_12(getitem_28, s72, l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_, getitem_29, l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_28 = l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ = getitem_29 = l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_30 = submod_12[0]
        getitem_31 = submod_12[1]
        getitem_32 = submod_12[2]
        getitem_33 = submod_12[3]
        getitem_34 = submod_12[4];  submod_12 = None
        submod_13 = self.submod_13(getitem_30, s72, getitem_31, getitem_32, getitem_33);  getitem_30 = getitem_31 = getitem_32 = submod_13 = None
        submod_14 = self.submod_14(getitem_33, s72, l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_, getitem_34, l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_33 = l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ = getitem_34 = l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_35 = submod_14[0]
        getitem_36 = submod_14[1]
        getitem_37 = submod_14[2]
        getitem_38 = submod_14[3]
        getitem_39 = submod_14[4];  submod_14 = None
        submod_15 = self.submod_15(getitem_35, s72, getitem_36, getitem_37, getitem_38);  getitem_35 = getitem_36 = getitem_37 = submod_15 = None
        submod_16 = self.submod_16(getitem_38, s72, l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_, getitem_39, l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_38 = l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ = getitem_39 = l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_40 = submod_16[0]
        getitem_41 = submod_16[1]
        getitem_42 = submod_16[2]
        getitem_43 = submod_16[3]
        getitem_44 = submod_16[4];  submod_16 = None
        submod_17 = self.submod_17(getitem_40, s72, getitem_41, getitem_42, getitem_43);  getitem_40 = getitem_41 = getitem_42 = submod_17 = None
        submod_18 = self.submod_18(getitem_43, s72, l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_, getitem_44, l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_43 = l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ = getitem_44 = l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem_45 = submod_18[0]
        getitem_46 = submod_18[1]
        getitem_47 = submod_18[2]
        getitem_48 = submod_18[3]
        getitem_49 = submod_18[4];  submod_18 = None
        submod_19 = self.submod_19(getitem_45, s72, getitem_46, getitem_47, getitem_48);  getitem_45 = getitem_46 = getitem_47 = submod_19 = None
        submod_20 = self.submod_20(getitem_48, s72, l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_, getitem_49, l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_norm_parameters_weight_);  getitem_48 = s72 = l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ = getitem_49 = l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_norm_parameters_weight_ = None
        return (submod_20,)

    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_embed_tokens_parameters_weight_: "bf16[151936, 896]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s72, 896]" = torch.nn.functional.embedding(long, l_self_modules_embed_tokens_parameters_weight_);  long = l_self_modules_embed_tokens_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = embedding.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = to.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[s72, 896]" = to * rsqrt;  to = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_1 * _get_data_attr;  to_1 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 1152]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_1 = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([896, 128, 128], dim = -1);  linear = None
            getitem: "bf16[s72, 896]" = split[0]
            getitem_1: "bf16[s72, 128]" = split[1]
            getitem_2: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 32]" = chunk[0]
            getitem_4: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view: "bf16[s72, 14, 64]" = getitem.view(s72, -1, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 14, 64]" = view[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 14, 0]" = view[(Ellipsis, slice(64, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_3.unsqueeze(-2)
            to_2: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_4.unsqueeze(-2)
            to_3: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_8: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_2: "bf16[s72, 14, 32]" = getitem_7 * to_2
            mul_3: "bf16[s72, 14, 32]" = getitem_8 * to_3
            sub: "bf16[s72, 14, 32]" = mul_2 - mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_4: "bf16[s72, 14, 32]" = getitem_8 * to_2;  getitem_8 = to_2 = None
            mul_5: "bf16[s72, 14, 32]" = getitem_7 * to_3;  getitem_7 = to_3 = None
            add_1: "bf16[s72, 14, 32]" = mul_4 + mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_1), dim = -1);  sub = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 2, 64]" = getitem_1.view(s72, -1, 64);  getitem_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 2, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 2, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_4: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_5: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_12: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_6: "bf16[s72, 2, 32]" = getitem_11 * to_4
            mul_7: "bf16[s72, 2, 32]" = getitem_12 * to_5
            sub_1: "bf16[s72, 2, 32]" = mul_6 - mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_8: "bf16[s72, 2, 32]" = getitem_12 * to_4;  getitem_12 = to_4 = None
            mul_9: "bf16[s72, 2, 32]" = getitem_11 * to_5;  getitem_11 = to_5 = None
            add_2: "bf16[s72, 2, 32]" = mul_8 + mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_2), dim = -1);  sub_1 = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = getitem_2.view(-1, 2, 64);  getitem_2 = None
            return (view_2, view_4, view_5, view_3, embedding)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_2: "bf16[s72, 2, 64]", value: "bf16[s72, 2, 64]", output_3: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'model.layers.0.self_attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", output_parallel: "bf16[s72, 896]", l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_3.view(-1, 896);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + output_parallel;  to = output_parallel = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_5: "bf16[s72, 2, 64]", value_1: "bf16[s72, 2, 64]", output_7: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'model.layers.1.self_attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_1: "bf16[s72, 896]", l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_7.view(-1, 896);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_1;  to = residual_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_5(torch.nn.Module):
        def forward(self, query_8: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_8: "bf16[s72, 2, 64]", value_2: "bf16[s72, 2, 64]", output_11: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_8, key_8, value_2, output_11, 'model.layers.2.self_attn.attn');  query_8 = key_8 = value_2 = output_11 = unified_attention_with_output = None
            return ()
            
    class submod_6(torch.nn.Module):
        def forward(self, output_11: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_3: "bf16[s72, 896]", l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_11.view(-1, 896);  output_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_3;  to = residual_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_7(torch.nn.Module):
        def forward(self, query_11: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_11: "bf16[s72, 2, 64]", value_3: "bf16[s72, 2, 64]", output_15: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_11, key_11, value_3, output_15, 'model.layers.3.self_attn.attn');  query_11 = key_11 = value_3 = output_15 = unified_attention_with_output = None
            return ()
            
    class submod_8(torch.nn.Module):
        def forward(self, output_15: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_5: "bf16[s72, 896]", l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_15.view(-1, 896);  output_15 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_5;  to = residual_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_9(torch.nn.Module):
        def forward(self, query_14: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_14: "bf16[s72, 2, 64]", value_4: "bf16[s72, 2, 64]", output_19: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_14, key_14, value_4, output_19, 'model.layers.4.self_attn.attn');  query_14 = key_14 = value_4 = output_19 = unified_attention_with_output = None
            return ()
            
    class submod_10(torch.nn.Module):
        def forward(self, output_19: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_7: "bf16[s72, 896]", l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_19.view(-1, 896);  output_19 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_7;  to = residual_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_11(torch.nn.Module):
        def forward(self, query_17: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_17: "bf16[s72, 2, 64]", value_5: "bf16[s72, 2, 64]", output_23: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_17, key_17, value_5, output_23, 'model.layers.5.self_attn.attn');  query_17 = key_17 = value_5 = output_23 = unified_attention_with_output = None
            return ()
            
    class submod_12(torch.nn.Module):
        def forward(self, output_23: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_9: "bf16[s72, 896]", l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_23.view(-1, 896);  output_23 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_9;  to = residual_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_13(torch.nn.Module):
        def forward(self, query_20: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_20: "bf16[s72, 2, 64]", value_6: "bf16[s72, 2, 64]", output_27: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_20, key_20, value_6, output_27, 'model.layers.6.self_attn.attn');  query_20 = key_20 = value_6 = output_27 = unified_attention_with_output = None
            return ()
            
    class submod_14(torch.nn.Module):
        def forward(self, output_27: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_11: "bf16[s72, 896]", l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_27.view(-1, 896);  output_27 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_11;  to = residual_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_15(torch.nn.Module):
        def forward(self, query_23: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_23: "bf16[s72, 2, 64]", value_7: "bf16[s72, 2, 64]", output_31: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_23, key_23, value_7, output_31, 'model.layers.7.self_attn.attn');  query_23 = key_23 = value_7 = output_31 = unified_attention_with_output = None
            return ()
            
    class submod_16(torch.nn.Module):
        def forward(self, output_31: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_13: "bf16[s72, 896]", l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_31.view(-1, 896);  output_31 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_13;  to = residual_13 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_17(torch.nn.Module):
        def forward(self, query_26: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_26: "bf16[s72, 2, 64]", value_8: "bf16[s72, 2, 64]", output_35: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_26, key_26, value_8, output_35, 'model.layers.8.self_attn.attn');  query_26 = key_26 = value_8 = output_35 = unified_attention_with_output = None
            return ()
            
    class submod_18(torch.nn.Module):
        def forward(self, output_35: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_15: "bf16[s72, 896]", l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "bf16[896]", l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[1152, 896]", l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[1152]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32768, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_35.view(-1, 896);  output_35 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_15;  to = residual_15 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 1152]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([896, 128, 128], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 896]" = split[0]
            getitem_3: "bf16[s72, 128]" = split[1]
            getitem_4: "bf16[s72, 128]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 64]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 32]" = chunk[0]
            getitem_6: "bf16[s72, 32]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 14, 64]" = getitem_2.view(s72, -1, 64);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 14, 64]" = view_1[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 14, 0]" = view_1[(Ellipsis, slice(64, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2)
            to_6: "bf16[s72, 1, 32]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2)
            to_7: "bf16[s72, 1, 32]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 14, 32]" = chunk_1[0]
            getitem_10: "bf16[s72, 14, 32]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[s72, 14, 32]" = getitem_9 * to_6
            mul_6: "bf16[s72, 14, 32]" = getitem_10 * to_7
            sub: "bf16[s72, 14, 32]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[s72, 14, 32]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "bf16[s72, 14, 32]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "bf16[s72, 14, 32]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 14, 64]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 14, 64]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 896]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 64]" = getitem_3.view(s72, -1, 64);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 64]" = view_2[(Ellipsis, slice(None, 64, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(64, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 32]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "bf16[s72, 1, 32]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 32]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "bf16[s72, 1, 32]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 32]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 32]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 2, 32]" = getitem_13 * to_8
            mul_10: "bf16[s72, 2, 32]" = getitem_14 * to_9
            sub_1: "bf16[s72, 2, 32]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 2, 32]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "bf16[s72, 2, 32]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "bf16[s72, 2, 32]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 64]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 64]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 128]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 896]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 14, 64]" = reshape.view(-1, 14, 64);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 14, 64]" = empty.view(-1, 14, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 64]" = reshape_1.view(-1, 2, 64);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 64]" = getitem_4.view(-1, 2, 64);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_19(torch.nn.Module):
        def forward(self, query_29: "bf16[s72, 14, 64]", s72: "Sym(s72)", key_29: "bf16[s72, 2, 64]", value_9: "bf16[s72, 2, 64]", output_39: "bf16[s72, 14, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_29, key_29, value_9, output_39, 'model.layers.9.self_attn.attn');  query_29 = key_29 = value_9 = output_39 = unified_attention_with_output = None
            return ()
            
    class submod_20(torch.nn.Module):
        def forward(self, output_95: "bf16[s72, 14, 64]", s72: "Sym(s72)", l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[896, 896]", l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_: "bf16[896]", residual_45: "bf16[s72, 896]", l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[9728, 896]", l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "bf16[896, 4864]", l_self_modules_norm_parameters_weight_: "bf16[896]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 896]" = output_95.view(-1, 896);  output_95 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 896]" = torch._C._nn.linear(view, l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 896]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 896]" = to + residual_45;  to = residual_45 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[s72, 896]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 896]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 896]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 896]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[s72, 896]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 9728]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(None, 4864, None))]
            silu: "bf16[s72, 4864]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 4864]" = linear_1[(Ellipsis, slice(4864, None, None))];  linear_1 = None
            mul_2: "bf16[s72, 4864]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 896]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[896]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 896]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 896]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[s72, 896]" = add_2.to(torch.bfloat16);  to_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 896]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 896]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[s72, 896]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[s72, 896]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            return mul_4
            