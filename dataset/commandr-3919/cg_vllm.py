class GraphModule(torch.nn.Module):
    def forward(
        self,
        s72: "Sym(s72)",
        L_input_ids_: "i32[s72]",
        L_self_modules_embed_tokens_parameters_weight_: "f16[256000, 8192]",
        L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        s80: "Sym(s72)",
        L_positions_: "i64[s72]",
        L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
        L_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
        L_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_norm_parameters_weight_: "f16[8192]",
    ):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = (
            L_self_modules_embed_tokens_parameters_weight_
        )
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_ = (
            L_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_
        )
        l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(
            l_input_ids_,
            s72,
            l_self_modules_embed_tokens_parameters_weight_,
            l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = (
            l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        getitem_5 = submod_0[5]
        submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3)
        getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(
            getitem_3,
            s72,
            l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_4,
            l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_5,
            l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_3 = (
            l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_4 = (
            l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_5 = (
            l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_6 = submod_2[0]
        getitem_7 = submod_2[1]
        getitem_8 = submod_2[2]
        getitem_9 = submod_2[3]
        getitem_10 = submod_2[4]
        getitem_11 = submod_2[5]
        submod_2 = None
        submod_3 = self.submod_3(getitem_6, s72, getitem_7, getitem_8, getitem_9)
        getitem_6 = getitem_7 = getitem_8 = submod_3 = None
        submod_4 = self.submod_4(
            getitem_9,
            s72,
            l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_10,
            l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_11,
            l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_9 = (
            l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_10 = (
            l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_11 = (
            l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_12 = submod_4[0]
        getitem_13 = submod_4[1]
        getitem_14 = submod_4[2]
        getitem_15 = submod_4[3]
        getitem_16 = submod_4[4]
        getitem_17 = submod_4[5]
        submod_4 = None
        submod_5 = self.submod_5(getitem_12, s72, getitem_13, getitem_14, getitem_15)
        getitem_12 = getitem_13 = getitem_14 = submod_5 = None
        submod_6 = self.submod_6(
            getitem_15,
            s72,
            l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_16,
            l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_17,
            l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_15 = (
            l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_16 = (
            l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_17 = (
            l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_18 = submod_6[0]
        getitem_19 = submod_6[1]
        getitem_20 = submod_6[2]
        getitem_21 = submod_6[3]
        getitem_22 = submod_6[4]
        getitem_23 = submod_6[5]
        submod_6 = None
        submod_7 = self.submod_7(getitem_18, s72, getitem_19, getitem_20, getitem_21)
        getitem_18 = getitem_19 = getitem_20 = submod_7 = None
        submod_8 = self.submod_8(
            getitem_21,
            s72,
            l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_22,
            l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_23,
            l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_21 = (
            l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_22 = (
            l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_23 = (
            l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_24 = submod_8[0]
        getitem_25 = submod_8[1]
        getitem_26 = submod_8[2]
        getitem_27 = submod_8[3]
        getitem_28 = submod_8[4]
        getitem_29 = submod_8[5]
        submod_8 = None
        submod_9 = self.submod_9(getitem_24, s72, getitem_25, getitem_26, getitem_27)
        getitem_24 = getitem_25 = getitem_26 = submod_9 = None
        submod_10 = self.submod_10(
            getitem_27,
            s72,
            l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_28,
            l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_29,
            l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_27 = (
            l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_28 = (
            l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_29 = (
            l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_30 = submod_10[0]
        getitem_31 = submod_10[1]
        getitem_32 = submod_10[2]
        getitem_33 = submod_10[3]
        getitem_34 = submod_10[4]
        getitem_35 = submod_10[5]
        submod_10 = None
        submod_11 = self.submod_11(getitem_30, s72, getitem_31, getitem_32, getitem_33)
        getitem_30 = getitem_31 = getitem_32 = submod_11 = None
        submod_12 = self.submod_12(
            getitem_33,
            s72,
            l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_34,
            l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_35,
            l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_33 = (
            l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_34 = (
            l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_35 = (
            l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_36 = submod_12[0]
        getitem_37 = submod_12[1]
        getitem_38 = submod_12[2]
        getitem_39 = submod_12[3]
        getitem_40 = submod_12[4]
        getitem_41 = submod_12[5]
        submod_12 = None
        submod_13 = self.submod_13(getitem_36, s72, getitem_37, getitem_38, getitem_39)
        getitem_36 = getitem_37 = getitem_38 = submod_13 = None
        submod_14 = self.submod_14(
            getitem_39,
            s72,
            l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_40,
            l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_41,
            l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_39 = (
            l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_40 = (
            l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_41 = (
            l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_42 = submod_14[0]
        getitem_43 = submod_14[1]
        getitem_44 = submod_14[2]
        getitem_45 = submod_14[3]
        getitem_46 = submod_14[4]
        getitem_47 = submod_14[5]
        submod_14 = None
        submod_15 = self.submod_15(getitem_42, s72, getitem_43, getitem_44, getitem_45)
        getitem_42 = getitem_43 = getitem_44 = submod_15 = None
        submod_16 = self.submod_16(
            getitem_45,
            s72,
            l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_46,
            l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_47,
            l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_45 = (
            l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_46 = (
            l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_47 = (
            l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_48 = submod_16[0]
        getitem_49 = submod_16[1]
        getitem_50 = submod_16[2]
        getitem_51 = submod_16[3]
        getitem_52 = submod_16[4]
        getitem_53 = submod_16[5]
        submod_16 = None
        submod_17 = self.submod_17(getitem_48, s72, getitem_49, getitem_50, getitem_51)
        getitem_48 = getitem_49 = getitem_50 = submod_17 = None
        submod_18 = self.submod_18(
            getitem_51,
            s72,
            l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_52,
            l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_53,
            l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_51 = (
            l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_52 = (
            l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_53 = (
            l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_54 = submod_18[0]
        getitem_55 = submod_18[1]
        getitem_56 = submod_18[2]
        getitem_57 = submod_18[3]
        getitem_58 = submod_18[4]
        getitem_59 = submod_18[5]
        submod_18 = None
        submod_19 = self.submod_19(getitem_54, s72, getitem_55, getitem_56, getitem_57)
        getitem_54 = getitem_55 = getitem_56 = submod_19 = None
        submod_20 = self.submod_20(
            getitem_57,
            s72,
            l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_58,
            l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_59,
            l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_57 = (
            l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_58 = (
            l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_59 = (
            l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_60 = submod_20[0]
        getitem_61 = submod_20[1]
        getitem_62 = submod_20[2]
        getitem_63 = submod_20[3]
        getitem_64 = submod_20[4]
        getitem_65 = submod_20[5]
        submod_20 = None
        submod_21 = self.submod_21(getitem_60, s72, getitem_61, getitem_62, getitem_63)
        getitem_60 = getitem_61 = getitem_62 = submod_21 = None
        submod_22 = self.submod_22(
            getitem_63,
            s72,
            l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_64,
            l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_65,
            l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_63 = (
            l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_64 = (
            l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_65 = (
            l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_66 = submod_22[0]
        getitem_67 = submod_22[1]
        getitem_68 = submod_22[2]
        getitem_69 = submod_22[3]
        getitem_70 = submod_22[4]
        getitem_71 = submod_22[5]
        submod_22 = None
        submod_23 = self.submod_23(getitem_66, s72, getitem_67, getitem_68, getitem_69)
        getitem_66 = getitem_67 = getitem_68 = submod_23 = None
        submod_24 = self.submod_24(
            getitem_69,
            s72,
            l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_70,
            l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_71,
            l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_69 = (
            l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_70 = (
            l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_71 = (
            l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_72 = submod_24[0]
        getitem_73 = submod_24[1]
        getitem_74 = submod_24[2]
        getitem_75 = submod_24[3]
        getitem_76 = submod_24[4]
        getitem_77 = submod_24[5]
        submod_24 = None
        submod_25 = self.submod_25(getitem_72, s72, getitem_73, getitem_74, getitem_75)
        getitem_72 = getitem_73 = getitem_74 = submod_25 = None
        submod_26 = self.submod_26(
            getitem_75,
            s72,
            l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_76,
            l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_77,
            l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_75 = (
            l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_76 = (
            l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_77 = (
            l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_78 = submod_26[0]
        getitem_79 = submod_26[1]
        getitem_80 = submod_26[2]
        getitem_81 = submod_26[3]
        getitem_82 = submod_26[4]
        getitem_83 = submod_26[5]
        submod_26 = None
        submod_27 = self.submod_27(getitem_78, s72, getitem_79, getitem_80, getitem_81)
        getitem_78 = getitem_79 = getitem_80 = submod_27 = None
        submod_28 = self.submod_28(
            getitem_81,
            s72,
            l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_82,
            l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_83,
            l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_81 = (
            l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_82 = (
            l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_83 = (
            l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_84 = submod_28[0]
        getitem_85 = submod_28[1]
        getitem_86 = submod_28[2]
        getitem_87 = submod_28[3]
        getitem_88 = submod_28[4]
        getitem_89 = submod_28[5]
        submod_28 = None
        submod_29 = self.submod_29(getitem_84, s72, getitem_85, getitem_86, getitem_87)
        getitem_84 = getitem_85 = getitem_86 = submod_29 = None
        submod_30 = self.submod_30(
            getitem_87,
            s72,
            l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_88,
            l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_89,
            l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_87 = (
            l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_88 = (
            l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_89 = (
            l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_90 = submod_30[0]
        getitem_91 = submod_30[1]
        getitem_92 = submod_30[2]
        getitem_93 = submod_30[3]
        getitem_94 = submod_30[4]
        getitem_95 = submod_30[5]
        submod_30 = None
        submod_31 = self.submod_31(getitem_90, s72, getitem_91, getitem_92, getitem_93)
        getitem_90 = getitem_91 = getitem_92 = submod_31 = None
        submod_32 = self.submod_32(
            getitem_93,
            s72,
            l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_94,
            l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_95,
            l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_93 = (
            l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_94 = (
            l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_95 = (
            l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_96 = submod_32[0]
        getitem_97 = submod_32[1]
        getitem_98 = submod_32[2]
        getitem_99 = submod_32[3]
        getitem_100 = submod_32[4]
        getitem_101 = submod_32[5]
        submod_32 = None
        submod_33 = self.submod_33(getitem_96, s72, getitem_97, getitem_98, getitem_99)
        getitem_96 = getitem_97 = getitem_98 = submod_33 = None
        submod_34 = self.submod_34(
            getitem_99,
            s72,
            l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_100,
            l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_101,
            l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_99 = (
            l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_100 = (
            l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_101 = (
            l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_102 = submod_34[0]
        getitem_103 = submod_34[1]
        getitem_104 = submod_34[2]
        getitem_105 = submod_34[3]
        getitem_106 = submod_34[4]
        getitem_107 = submod_34[5]
        submod_34 = None
        submod_35 = self.submod_35(
            getitem_102, s72, getitem_103, getitem_104, getitem_105
        )
        getitem_102 = getitem_103 = getitem_104 = submod_35 = None
        submod_36 = self.submod_36(
            getitem_105,
            s72,
            l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_106,
            l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_107,
            l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_105 = (
            l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_106 = (
            l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_107 = (
            l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_108 = submod_36[0]
        getitem_109 = submod_36[1]
        getitem_110 = submod_36[2]
        getitem_111 = submod_36[3]
        getitem_112 = submod_36[4]
        getitem_113 = submod_36[5]
        submod_36 = None
        submod_37 = self.submod_37(
            getitem_108, s72, getitem_109, getitem_110, getitem_111
        )
        getitem_108 = getitem_109 = getitem_110 = submod_37 = None
        submod_38 = self.submod_38(
            getitem_111,
            s72,
            l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_112,
            l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_113,
            l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_111 = (
            l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_112 = (
            l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_113 = (
            l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_114 = submod_38[0]
        getitem_115 = submod_38[1]
        getitem_116 = submod_38[2]
        getitem_117 = submod_38[3]
        getitem_118 = submod_38[4]
        getitem_119 = submod_38[5]
        submod_38 = None
        submod_39 = self.submod_39(
            getitem_114, s72, getitem_115, getitem_116, getitem_117
        )
        getitem_114 = getitem_115 = getitem_116 = submod_39 = None
        submod_40 = self.submod_40(
            getitem_117,
            s72,
            l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_118,
            l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_119,
            l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_117 = (
            l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_118 = (
            l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_119 = (
            l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_120 = submod_40[0]
        getitem_121 = submod_40[1]
        getitem_122 = submod_40[2]
        getitem_123 = submod_40[3]
        getitem_124 = submod_40[4]
        getitem_125 = submod_40[5]
        submod_40 = None
        submod_41 = self.submod_41(
            getitem_120, s72, getitem_121, getitem_122, getitem_123
        )
        getitem_120 = getitem_121 = getitem_122 = submod_41 = None
        submod_42 = self.submod_42(
            getitem_123,
            s72,
            l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_124,
            l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_125,
            l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_123 = (
            l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_124 = (
            l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_125 = (
            l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_126 = submod_42[0]
        getitem_127 = submod_42[1]
        getitem_128 = submod_42[2]
        getitem_129 = submod_42[3]
        getitem_130 = submod_42[4]
        getitem_131 = submod_42[5]
        submod_42 = None
        submod_43 = self.submod_43(
            getitem_126, s72, getitem_127, getitem_128, getitem_129
        )
        getitem_126 = getitem_127 = getitem_128 = submod_43 = None
        submod_44 = self.submod_44(
            getitem_129,
            s72,
            l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_130,
            l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_131,
            l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_129 = (
            l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_130 = (
            l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_131 = (
            l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_132 = submod_44[0]
        getitem_133 = submod_44[1]
        getitem_134 = submod_44[2]
        getitem_135 = submod_44[3]
        getitem_136 = submod_44[4]
        getitem_137 = submod_44[5]
        submod_44 = None
        submod_45 = self.submod_45(
            getitem_132, s72, getitem_133, getitem_134, getitem_135
        )
        getitem_132 = getitem_133 = getitem_134 = submod_45 = None
        submod_46 = self.submod_46(
            getitem_135,
            s72,
            l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_136,
            l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_137,
            l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_135 = (
            l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_136 = (
            l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_137 = (
            l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_138 = submod_46[0]
        getitem_139 = submod_46[1]
        getitem_140 = submod_46[2]
        getitem_141 = submod_46[3]
        getitem_142 = submod_46[4]
        getitem_143 = submod_46[5]
        submod_46 = None
        submod_47 = self.submod_47(
            getitem_138, s72, getitem_139, getitem_140, getitem_141
        )
        getitem_138 = getitem_139 = getitem_140 = submod_47 = None
        submod_48 = self.submod_48(
            getitem_141,
            s72,
            l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_142,
            l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_143,
            l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_141 = (
            l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_142 = (
            l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_143 = (
            l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_144 = submod_48[0]
        getitem_145 = submod_48[1]
        getitem_146 = submod_48[2]
        getitem_147 = submod_48[3]
        getitem_148 = submod_48[4]
        getitem_149 = submod_48[5]
        submod_48 = None
        submod_49 = self.submod_49(
            getitem_144, s72, getitem_145, getitem_146, getitem_147
        )
        getitem_144 = getitem_145 = getitem_146 = submod_49 = None
        submod_50 = self.submod_50(
            getitem_147,
            s72,
            l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_148,
            l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_149,
            l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_147 = (
            l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_148 = (
            l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_149 = (
            l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_150 = submod_50[0]
        getitem_151 = submod_50[1]
        getitem_152 = submod_50[2]
        getitem_153 = submod_50[3]
        getitem_154 = submod_50[4]
        getitem_155 = submod_50[5]
        submod_50 = None
        submod_51 = self.submod_51(
            getitem_150, s72, getitem_151, getitem_152, getitem_153
        )
        getitem_150 = getitem_151 = getitem_152 = submod_51 = None
        submod_52 = self.submod_52(
            getitem_153,
            s72,
            l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_154,
            l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_155,
            l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_153 = (
            l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_154 = (
            l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_155 = (
            l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_156 = submod_52[0]
        getitem_157 = submod_52[1]
        getitem_158 = submod_52[2]
        getitem_159 = submod_52[3]
        getitem_160 = submod_52[4]
        getitem_161 = submod_52[5]
        submod_52 = None
        submod_53 = self.submod_53(
            getitem_156, s72, getitem_157, getitem_158, getitem_159
        )
        getitem_156 = getitem_157 = getitem_158 = submod_53 = None
        submod_54 = self.submod_54(
            getitem_159,
            s72,
            l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_160,
            l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_161,
            l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_159 = (
            l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_160 = (
            l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_161 = (
            l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_162 = submod_54[0]
        getitem_163 = submod_54[1]
        getitem_164 = submod_54[2]
        getitem_165 = submod_54[3]
        getitem_166 = submod_54[4]
        getitem_167 = submod_54[5]
        submod_54 = None
        submod_55 = self.submod_55(
            getitem_162, s72, getitem_163, getitem_164, getitem_165
        )
        getitem_162 = getitem_163 = getitem_164 = submod_55 = None
        submod_56 = self.submod_56(
            getitem_165,
            s72,
            l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_166,
            l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_167,
            l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_165 = (
            l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_166 = (
            l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_167 = (
            l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_168 = submod_56[0]
        getitem_169 = submod_56[1]
        getitem_170 = submod_56[2]
        getitem_171 = submod_56[3]
        getitem_172 = submod_56[4]
        getitem_173 = submod_56[5]
        submod_56 = None
        submod_57 = self.submod_57(
            getitem_168, s72, getitem_169, getitem_170, getitem_171
        )
        getitem_168 = getitem_169 = getitem_170 = submod_57 = None
        submod_58 = self.submod_58(
            getitem_171,
            s72,
            l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_172,
            l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_173,
            l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_171 = (
            l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_172 = (
            l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_173 = (
            l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_174 = submod_58[0]
        getitem_175 = submod_58[1]
        getitem_176 = submod_58[2]
        getitem_177 = submod_58[3]
        getitem_178 = submod_58[4]
        getitem_179 = submod_58[5]
        submod_58 = None
        submod_59 = self.submod_59(
            getitem_174, s72, getitem_175, getitem_176, getitem_177
        )
        getitem_174 = getitem_175 = getitem_176 = submod_59 = None
        submod_60 = self.submod_60(
            getitem_177,
            s72,
            l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_178,
            l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_179,
            l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_177 = (
            l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_178 = (
            l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_179 = (
            l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_180 = submod_60[0]
        getitem_181 = submod_60[1]
        getitem_182 = submod_60[2]
        getitem_183 = submod_60[3]
        getitem_184 = submod_60[4]
        getitem_185 = submod_60[5]
        submod_60 = None
        submod_61 = self.submod_61(
            getitem_180, s72, getitem_181, getitem_182, getitem_183
        )
        getitem_180 = getitem_181 = getitem_182 = submod_61 = None
        submod_62 = self.submod_62(
            getitem_183,
            s72,
            l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_184,
            l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_185,
            l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_183 = (
            l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_184 = (
            l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_185 = (
            l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_186 = submod_62[0]
        getitem_187 = submod_62[1]
        getitem_188 = submod_62[2]
        getitem_189 = submod_62[3]
        getitem_190 = submod_62[4]
        getitem_191 = submod_62[5]
        submod_62 = None
        submod_63 = self.submod_63(
            getitem_186, s72, getitem_187, getitem_188, getitem_189
        )
        getitem_186 = getitem_187 = getitem_188 = submod_63 = None
        submod_64 = self.submod_64(
            getitem_189,
            s72,
            l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_190,
            l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_191,
            l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_189 = (
            l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_190 = (
            l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_191 = (
            l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_192 = submod_64[0]
        getitem_193 = submod_64[1]
        getitem_194 = submod_64[2]
        getitem_195 = submod_64[3]
        getitem_196 = submod_64[4]
        getitem_197 = submod_64[5]
        submod_64 = None
        submod_65 = self.submod_65(
            getitem_192, s72, getitem_193, getitem_194, getitem_195
        )
        getitem_192 = getitem_193 = getitem_194 = submod_65 = None
        submod_66 = self.submod_66(
            getitem_195,
            s72,
            l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_196,
            l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_197,
            l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_195 = (
            l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_196 = (
            l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_197 = (
            l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_198 = submod_66[0]
        getitem_199 = submod_66[1]
        getitem_200 = submod_66[2]
        getitem_201 = submod_66[3]
        getitem_202 = submod_66[4]
        getitem_203 = submod_66[5]
        submod_66 = None
        submod_67 = self.submod_67(
            getitem_198, s72, getitem_199, getitem_200, getitem_201
        )
        getitem_198 = getitem_199 = getitem_200 = submod_67 = None
        submod_68 = self.submod_68(
            getitem_201,
            s72,
            l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_202,
            l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_203,
            l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_201 = (
            l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_202 = (
            l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_203 = (
            l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_204 = submod_68[0]
        getitem_205 = submod_68[1]
        getitem_206 = submod_68[2]
        getitem_207 = submod_68[3]
        getitem_208 = submod_68[4]
        getitem_209 = submod_68[5]
        submod_68 = None
        submod_69 = self.submod_69(
            getitem_204, s72, getitem_205, getitem_206, getitem_207
        )
        getitem_204 = getitem_205 = getitem_206 = submod_69 = None
        submod_70 = self.submod_70(
            getitem_207,
            s72,
            l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_208,
            l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_209,
            l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_207 = (
            l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_208 = (
            l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_209 = (
            l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_210 = submod_70[0]
        getitem_211 = submod_70[1]
        getitem_212 = submod_70[2]
        getitem_213 = submod_70[3]
        getitem_214 = submod_70[4]
        getitem_215 = submod_70[5]
        submod_70 = None
        submod_71 = self.submod_71(
            getitem_210, s72, getitem_211, getitem_212, getitem_213
        )
        getitem_210 = getitem_211 = getitem_212 = submod_71 = None
        submod_72 = self.submod_72(
            getitem_213,
            s72,
            l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_214,
            l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_215,
            l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_213 = (
            l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_214 = (
            l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_215 = (
            l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_216 = submod_72[0]
        getitem_217 = submod_72[1]
        getitem_218 = submod_72[2]
        getitem_219 = submod_72[3]
        getitem_220 = submod_72[4]
        getitem_221 = submod_72[5]
        submod_72 = None
        submod_73 = self.submod_73(
            getitem_216, s72, getitem_217, getitem_218, getitem_219
        )
        getitem_216 = getitem_217 = getitem_218 = submod_73 = None
        submod_74 = self.submod_74(
            getitem_219,
            s72,
            l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_220,
            l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_221,
            l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_219 = (
            l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_220 = (
            l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_221 = (
            l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_222 = submod_74[0]
        getitem_223 = submod_74[1]
        getitem_224 = submod_74[2]
        getitem_225 = submod_74[3]
        getitem_226 = submod_74[4]
        getitem_227 = submod_74[5]
        submod_74 = None
        submod_75 = self.submod_75(
            getitem_222, s72, getitem_223, getitem_224, getitem_225
        )
        getitem_222 = getitem_223 = getitem_224 = submod_75 = None
        submod_76 = self.submod_76(
            getitem_225,
            s72,
            l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_226,
            l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_227,
            l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_225 = (
            l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_226 = (
            l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_227 = (
            l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = None
        getitem_228 = submod_76[0]
        getitem_229 = submod_76[1]
        getitem_230 = submod_76[2]
        getitem_231 = submod_76[3]
        getitem_232 = submod_76[4]
        getitem_233 = submod_76[5]
        submod_76 = None
        submod_77 = self.submod_77(
            getitem_228, s72, getitem_229, getitem_230, getitem_231
        )
        getitem_228 = getitem_229 = getitem_230 = submod_77 = None
        submod_78 = self.submod_78(
            getitem_231,
            s72,
            l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_232,
            l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_233,
            l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_,
            l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_,
            l_positions_,
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        )
        getitem_231 = (
            l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_232 = (
            l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_233 = (
            l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_
        ) = (
            l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_
        ) = l_positions_ = (
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        ) = None
        getitem_234 = submod_78[0]
        getitem_235 = submod_78[1]
        getitem_236 = submod_78[2]
        getitem_237 = submod_78[3]
        getitem_238 = submod_78[4]
        getitem_239 = submod_78[5]
        submod_78 = None
        submod_79 = self.submod_79(
            getitem_234, s72, getitem_235, getitem_236, getitem_237
        )
        getitem_234 = getitem_235 = getitem_236 = submod_79 = None
        submod_80 = self.submod_80(
            getitem_237,
            s72,
            l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_,
            getitem_238,
            l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_,
            l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_,
            getitem_239,
            l_self_modules_norm_parameters_weight_,
        )
        getitem_237 = s72 = (
            l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_
        ) = getitem_238 = (
            l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_
        ) = (
            l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_
        ) = getitem_239 = l_self_modules_norm_parameters_weight_ = None
        return (submod_80,)

    class submod_0(torch.nn.Module):
        def forward(
            self,
            l_input_ids_: "i32[s72]",
            s72: "Sym(s72)",
            l_self_modules_embed_tokens_parameters_weight_: "f16[256000, 8192]",
            l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:418 in forward_native, code: masked_input.long())
            long: "i64[s72]" = l_input_ids_.long()
            l_input_ids_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:57 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "f16[s72, 8192]" = torch.nn.functional.embedding(
                long, l_self_modules_embed_tokens_parameters_weight_
            )
            long = l_self_modules_embed_tokens_parameters_weight_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = embedding.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add)
            add = None
            mul: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_1: "f32[s72, 8192]" = to_1 * mul
            to_1 = mul = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_1.to(torch.float16)
            mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([8192, 8192, 8192], dim=-1)
            linear = None
            getitem: "f16[s72, 8192]" = split[0]
            getitem_1: "f16[s72, 8192]" = split[1]
            getitem_2: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_3: "f16[s72, 64]" = chunk[0]
            getitem_4: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view: "f16[s72, 64, 128]" = getitem.view(s72, -1, 128)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_5: "f16[s72, 64, 128]" = view[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_6: "f16[s72, 64, 0]" = view[(Ellipsis, slice(128, None, None))]
            view = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_3.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_4.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_7: "f16[s72, 64, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_8: "f16[s72, 64, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))]
            getitem_5 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_2: "f16[s72, 64, 64]" = getitem_7 * to_3
            mul_3: "f16[s72, 64, 64]" = getitem_8 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_2 - mul_3
            mul_2 = mul_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_4: "f16[s72, 64, 64]" = getitem_8 * to_3
            getitem_8 = to_3 = None
            mul_5: "f16[s72, 64, 64]" = getitem_7 * to_4
            getitem_7 = to_4 = None
            add_1: "f16[s72, 64, 64]" = mul_4 + mul_5
            mul_4 = mul_5 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_1), dim=-1)
            sub_2 = add_1 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_6), dim=-1)
            flatten_1 = getitem_6 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_1.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_1.view(s72, -1, 128)
            getitem_1 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_9: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_10: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_3.unsqueeze(-2)
            getitem_3 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_4.unsqueeze(-2)
            getitem_4 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_11: "f16[s72, 64, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_12: "f16[s72, 64, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))]
            getitem_9 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_6: "f16[s72, 64, 64]" = getitem_11 * to_5
            mul_7: "f16[s72, 64, 64]" = getitem_12 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_6 - mul_7
            mul_6 = mul_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_8: "f16[s72, 64, 64]" = getitem_12 * to_5
            getitem_12 = to_5 = None
            mul_9: "f16[s72, 64, 64]" = getitem_11 * to_6
            getitem_11 = to_6 = None
            add_2: "f16[s72, 64, 64]" = mul_8 + mul_9
            mul_8 = mul_9 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_2), dim=-1)
            sub_3 = add_2 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_10), dim=-1)
            flatten_2 = getitem_10 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = getitem_2.view(-1, 64, 128)
            getitem_2 = None
            return (view_2, view_4, view_5, view_3, to_2, embedding)

    class submod_1(torch.nn.Module):
        def forward(
            self,
            query_2: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_2: "f16[s72, 64, 128]",
            value: "f16[s72, 64, 128]",
            output_1: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_2, key_2, value, output_1, "model.layers.0.self_attn.attn"
                )
            )
            query_2 = key_2 = value = output_1 = unified_attention_with_output = None
            return ()

    class submod_2(torch.nn.Module):
        def forward(
            self,
            output_1: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_3: "f16[s72, 8192]",
            l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            output_parallel: "f16[s72, 8192]",
            l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_1.view(-1, 8192)
            output_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_3,
                l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_3 = (
                l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = output_parallel + linear
            output_parallel = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_3(torch.nn.Module):
        def forward(
            self,
            query_5: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_5: "f16[s72, 64, 128]",
            value_1: "f16[s72, 64, 128]",
            output_3: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_5, key_5, value_1, output_3, "model.layers.1.self_attn.attn"
                )
            )
            query_5 = key_5 = value_1 = output_3 = unified_attention_with_output = None
            return ()

    class submod_4(torch.nn.Module):
        def forward(
            self,
            output_3: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_8: "f16[s72, 8192]",
            l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_4: "f16[s72, 8192]",
            l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_3.view(-1, 8192)
            output_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_8,
                l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_8 = (
                l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_4 + linear
            hidden_states_4 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_2_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_5(torch.nn.Module):
        def forward(
            self,
            query_8: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_8: "f16[s72, 64, 128]",
            value_2: "f16[s72, 64, 128]",
            output_5: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_8, key_8, value_2, output_5, "model.layers.2.self_attn.attn"
                )
            )
            query_8 = key_8 = value_2 = output_5 = unified_attention_with_output = None
            return ()

    class submod_6(torch.nn.Module):
        def forward(
            self,
            output_5: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_13: "f16[s72, 8192]",
            l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_9: "f16[s72, 8192]",
            l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_5.view(-1, 8192)
            output_5 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_13,
                l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_13 = (
                l_self_modules_layers_modules_2_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_9 + linear
            hidden_states_9 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_3_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_7(torch.nn.Module):
        def forward(
            self,
            query_11: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_11: "f16[s72, 64, 128]",
            value_3: "f16[s72, 64, 128]",
            output_7: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_11, key_11, value_3, output_7, "model.layers.3.self_attn.attn"
                )
            )
            query_11 = key_11 = value_3 = output_7 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_8(torch.nn.Module):
        def forward(
            self,
            output_7: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_18: "f16[s72, 8192]",
            l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_14: "f16[s72, 8192]",
            l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_7.view(-1, 8192)
            output_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_18,
                l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_18 = (
                l_self_modules_layers_modules_3_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_14 + linear
            hidden_states_14 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_4_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_9(torch.nn.Module):
        def forward(
            self,
            query_14: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_14: "f16[s72, 64, 128]",
            value_4: "f16[s72, 64, 128]",
            output_9: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_14, key_14, value_4, output_9, "model.layers.4.self_attn.attn"
                )
            )
            query_14 = key_14 = value_4 = output_9 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_10(torch.nn.Module):
        def forward(
            self,
            output_9: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_23: "f16[s72, 8192]",
            l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_19: "f16[s72, 8192]",
            l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_9.view(-1, 8192)
            output_9 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_23,
                l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_23 = (
                l_self_modules_layers_modules_4_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_19 + linear
            hidden_states_19 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_5_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_11(torch.nn.Module):
        def forward(
            self,
            query_17: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_17: "f16[s72, 64, 128]",
            value_5: "f16[s72, 64, 128]",
            output_11: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_17,
                    key_17,
                    value_5,
                    output_11,
                    "model.layers.5.self_attn.attn",
                )
            )
            query_17 = key_17 = value_5 = output_11 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_12(torch.nn.Module):
        def forward(
            self,
            output_11: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_28: "f16[s72, 8192]",
            l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_24: "f16[s72, 8192]",
            l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_11.view(-1, 8192)
            output_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_28,
                l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_28 = (
                l_self_modules_layers_modules_5_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_24 + linear
            hidden_states_24 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_6_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_13(torch.nn.Module):
        def forward(
            self,
            query_20: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_20: "f16[s72, 64, 128]",
            value_6: "f16[s72, 64, 128]",
            output_13: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_20,
                    key_20,
                    value_6,
                    output_13,
                    "model.layers.6.self_attn.attn",
                )
            )
            query_20 = key_20 = value_6 = output_13 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_14(torch.nn.Module):
        def forward(
            self,
            output_13: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_33: "f16[s72, 8192]",
            l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_29: "f16[s72, 8192]",
            l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_13.view(-1, 8192)
            output_13 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_33,
                l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_33 = (
                l_self_modules_layers_modules_6_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_29 + linear
            hidden_states_29 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_7_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_15(torch.nn.Module):
        def forward(
            self,
            query_23: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_23: "f16[s72, 64, 128]",
            value_7: "f16[s72, 64, 128]",
            output_15: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_23,
                    key_23,
                    value_7,
                    output_15,
                    "model.layers.7.self_attn.attn",
                )
            )
            query_23 = key_23 = value_7 = output_15 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_16(torch.nn.Module):
        def forward(
            self,
            output_15: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_38: "f16[s72, 8192]",
            l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_34: "f16[s72, 8192]",
            l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_15.view(-1, 8192)
            output_15 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_38,
                l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_38 = (
                l_self_modules_layers_modules_7_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_34 + linear
            hidden_states_34 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_8_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_17(torch.nn.Module):
        def forward(
            self,
            query_26: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_26: "f16[s72, 64, 128]",
            value_8: "f16[s72, 64, 128]",
            output_17: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_26,
                    key_26,
                    value_8,
                    output_17,
                    "model.layers.8.self_attn.attn",
                )
            )
            query_26 = key_26 = value_8 = output_17 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_18(torch.nn.Module):
        def forward(
            self,
            output_17: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_43: "f16[s72, 8192]",
            l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_39: "f16[s72, 8192]",
            l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_17.view(-1, 8192)
            output_17 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_43,
                l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_43 = (
                l_self_modules_layers_modules_8_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_39 + linear
            hidden_states_39 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_9_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_19(torch.nn.Module):
        def forward(
            self,
            query_29: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_29: "f16[s72, 64, 128]",
            value_9: "f16[s72, 64, 128]",
            output_19: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_29,
                    key_29,
                    value_9,
                    output_19,
                    "model.layers.9.self_attn.attn",
                )
            )
            query_29 = key_29 = value_9 = output_19 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_20(torch.nn.Module):
        def forward(
            self,
            output_19: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_48: "f16[s72, 8192]",
            l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_44: "f16[s72, 8192]",
            l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_19.view(-1, 8192)
            output_19 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_48,
                l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_48 = (
                l_self_modules_layers_modules_9_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_44 + linear
            hidden_states_44 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_10_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_10_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_21(torch.nn.Module):
        def forward(
            self,
            query_32: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_32: "f16[s72, 64, 128]",
            value_10: "f16[s72, 64, 128]",
            output_21: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_32,
                    key_32,
                    value_10,
                    output_21,
                    "model.layers.10.self_attn.attn",
                )
            )
            query_32 = key_32 = value_10 = output_21 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_22(torch.nn.Module):
        def forward(
            self,
            output_21: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_53: "f16[s72, 8192]",
            l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_49: "f16[s72, 8192]",
            l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_21.view(-1, 8192)
            output_21 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_53,
                l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_53 = (
                l_self_modules_layers_modules_10_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_49 + linear
            hidden_states_49 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_11_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_11_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_23(torch.nn.Module):
        def forward(
            self,
            query_35: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_35: "f16[s72, 64, 128]",
            value_11: "f16[s72, 64, 128]",
            output_23: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_35,
                    key_35,
                    value_11,
                    output_23,
                    "model.layers.11.self_attn.attn",
                )
            )
            query_35 = key_35 = value_11 = output_23 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_24(torch.nn.Module):
        def forward(
            self,
            output_23: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_58: "f16[s72, 8192]",
            l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_54: "f16[s72, 8192]",
            l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_23.view(-1, 8192)
            output_23 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_58,
                l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_58 = (
                l_self_modules_layers_modules_11_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_54 + linear
            hidden_states_54 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_12_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_12_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_25(torch.nn.Module):
        def forward(
            self,
            query_38: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_38: "f16[s72, 64, 128]",
            value_12: "f16[s72, 64, 128]",
            output_25: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_38,
                    key_38,
                    value_12,
                    output_25,
                    "model.layers.12.self_attn.attn",
                )
            )
            query_38 = key_38 = value_12 = output_25 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_26(torch.nn.Module):
        def forward(
            self,
            output_25: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_63: "f16[s72, 8192]",
            l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_59: "f16[s72, 8192]",
            l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_25.view(-1, 8192)
            output_25 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_63,
                l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_63 = (
                l_self_modules_layers_modules_12_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_59 + linear
            hidden_states_59 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_13_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_13_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_27(torch.nn.Module):
        def forward(
            self,
            query_41: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_41: "f16[s72, 64, 128]",
            value_13: "f16[s72, 64, 128]",
            output_27: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_41,
                    key_41,
                    value_13,
                    output_27,
                    "model.layers.13.self_attn.attn",
                )
            )
            query_41 = key_41 = value_13 = output_27 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_28(torch.nn.Module):
        def forward(
            self,
            output_27: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_68: "f16[s72, 8192]",
            l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_64: "f16[s72, 8192]",
            l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_27.view(-1, 8192)
            output_27 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_68,
                l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_68 = (
                l_self_modules_layers_modules_13_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_64 + linear
            hidden_states_64 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_14_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_14_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_29(torch.nn.Module):
        def forward(
            self,
            query_44: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_44: "f16[s72, 64, 128]",
            value_14: "f16[s72, 64, 128]",
            output_29: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_44,
                    key_44,
                    value_14,
                    output_29,
                    "model.layers.14.self_attn.attn",
                )
            )
            query_44 = key_44 = value_14 = output_29 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_30(torch.nn.Module):
        def forward(
            self,
            output_29: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_73: "f16[s72, 8192]",
            l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_69: "f16[s72, 8192]",
            l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_29.view(-1, 8192)
            output_29 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_73,
                l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_73 = (
                l_self_modules_layers_modules_14_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_69 + linear
            hidden_states_69 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_15_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_15_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_31(torch.nn.Module):
        def forward(
            self,
            query_47: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_47: "f16[s72, 64, 128]",
            value_15: "f16[s72, 64, 128]",
            output_31: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_47,
                    key_47,
                    value_15,
                    output_31,
                    "model.layers.15.self_attn.attn",
                )
            )
            query_47 = key_47 = value_15 = output_31 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_32(torch.nn.Module):
        def forward(
            self,
            output_31: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_78: "f16[s72, 8192]",
            l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_74: "f16[s72, 8192]",
            l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_31.view(-1, 8192)
            output_31 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_78,
                l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_78 = (
                l_self_modules_layers_modules_15_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_74 + linear
            hidden_states_74 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_16_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_16_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_33(torch.nn.Module):
        def forward(
            self,
            query_50: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_50: "f16[s72, 64, 128]",
            value_16: "f16[s72, 64, 128]",
            output_33: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_50,
                    key_50,
                    value_16,
                    output_33,
                    "model.layers.16.self_attn.attn",
                )
            )
            query_50 = key_50 = value_16 = output_33 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_34(torch.nn.Module):
        def forward(
            self,
            output_33: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_83: "f16[s72, 8192]",
            l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_79: "f16[s72, 8192]",
            l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_33.view(-1, 8192)
            output_33 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_83,
                l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_83 = (
                l_self_modules_layers_modules_16_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_79 + linear
            hidden_states_79 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_17_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_17_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_35(torch.nn.Module):
        def forward(
            self,
            query_53: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_53: "f16[s72, 64, 128]",
            value_17: "f16[s72, 64, 128]",
            output_35: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_53,
                    key_53,
                    value_17,
                    output_35,
                    "model.layers.17.self_attn.attn",
                )
            )
            query_53 = key_53 = value_17 = output_35 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_36(torch.nn.Module):
        def forward(
            self,
            output_35: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_88: "f16[s72, 8192]",
            l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_84: "f16[s72, 8192]",
            l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_35.view(-1, 8192)
            output_35 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_88,
                l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_88 = (
                l_self_modules_layers_modules_17_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_84 + linear
            hidden_states_84 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_18_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_18_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_37(torch.nn.Module):
        def forward(
            self,
            query_56: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_56: "f16[s72, 64, 128]",
            value_18: "f16[s72, 64, 128]",
            output_37: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_56,
                    key_56,
                    value_18,
                    output_37,
                    "model.layers.18.self_attn.attn",
                )
            )
            query_56 = key_56 = value_18 = output_37 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_38(torch.nn.Module):
        def forward(
            self,
            output_37: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_93: "f16[s72, 8192]",
            l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_89: "f16[s72, 8192]",
            l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_37.view(-1, 8192)
            output_37 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_93,
                l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_93 = (
                l_self_modules_layers_modules_18_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_89 + linear
            hidden_states_89 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_19_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_19_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_39(torch.nn.Module):
        def forward(
            self,
            query_59: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_59: "f16[s72, 64, 128]",
            value_19: "f16[s72, 64, 128]",
            output_39: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_59,
                    key_59,
                    value_19,
                    output_39,
                    "model.layers.19.self_attn.attn",
                )
            )
            query_59 = key_59 = value_19 = output_39 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_40(torch.nn.Module):
        def forward(
            self,
            output_39: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_98: "f16[s72, 8192]",
            l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_94: "f16[s72, 8192]",
            l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_39.view(-1, 8192)
            output_39 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_98,
                l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_98 = (
                l_self_modules_layers_modules_19_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_94 + linear
            hidden_states_94 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_20_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_20_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_41(torch.nn.Module):
        def forward(
            self,
            query_62: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_62: "f16[s72, 64, 128]",
            value_20: "f16[s72, 64, 128]",
            output_41: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_62,
                    key_62,
                    value_20,
                    output_41,
                    "model.layers.20.self_attn.attn",
                )
            )
            query_62 = key_62 = value_20 = output_41 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_42(torch.nn.Module):
        def forward(
            self,
            output_41: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_103: "f16[s72, 8192]",
            l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_99: "f16[s72, 8192]",
            l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_41.view(-1, 8192)
            output_41 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_103,
                l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_103 = (
                l_self_modules_layers_modules_20_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_99 + linear
            hidden_states_99 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_21_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_21_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_43(torch.nn.Module):
        def forward(
            self,
            query_65: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_65: "f16[s72, 64, 128]",
            value_21: "f16[s72, 64, 128]",
            output_43: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_65,
                    key_65,
                    value_21,
                    output_43,
                    "model.layers.21.self_attn.attn",
                )
            )
            query_65 = key_65 = value_21 = output_43 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_44(torch.nn.Module):
        def forward(
            self,
            output_43: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_108: "f16[s72, 8192]",
            l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_104: "f16[s72, 8192]",
            l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_43.view(-1, 8192)
            output_43 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_108,
                l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_108 = (
                l_self_modules_layers_modules_21_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_104 + linear
            hidden_states_104 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_22_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_22_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_45(torch.nn.Module):
        def forward(
            self,
            query_68: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_68: "f16[s72, 64, 128]",
            value_22: "f16[s72, 64, 128]",
            output_45: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_68,
                    key_68,
                    value_22,
                    output_45,
                    "model.layers.22.self_attn.attn",
                )
            )
            query_68 = key_68 = value_22 = output_45 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_46(torch.nn.Module):
        def forward(
            self,
            output_45: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_113: "f16[s72, 8192]",
            l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_109: "f16[s72, 8192]",
            l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_45.view(-1, 8192)
            output_45 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_113,
                l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_113 = (
                l_self_modules_layers_modules_22_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_109 + linear
            hidden_states_109 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_23_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_23_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_47(torch.nn.Module):
        def forward(
            self,
            query_71: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_71: "f16[s72, 64, 128]",
            value_23: "f16[s72, 64, 128]",
            output_47: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_71,
                    key_71,
                    value_23,
                    output_47,
                    "model.layers.23.self_attn.attn",
                )
            )
            query_71 = key_71 = value_23 = output_47 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_48(torch.nn.Module):
        def forward(
            self,
            output_47: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_118: "f16[s72, 8192]",
            l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_114: "f16[s72, 8192]",
            l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_47.view(-1, 8192)
            output_47 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_118,
                l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_118 = (
                l_self_modules_layers_modules_23_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_114 + linear
            hidden_states_114 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_24_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_24_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_49(torch.nn.Module):
        def forward(
            self,
            query_74: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_74: "f16[s72, 64, 128]",
            value_24: "f16[s72, 64, 128]",
            output_49: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_74,
                    key_74,
                    value_24,
                    output_49,
                    "model.layers.24.self_attn.attn",
                )
            )
            query_74 = key_74 = value_24 = output_49 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_50(torch.nn.Module):
        def forward(
            self,
            output_49: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_123: "f16[s72, 8192]",
            l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_119: "f16[s72, 8192]",
            l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_49.view(-1, 8192)
            output_49 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_123,
                l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_123 = (
                l_self_modules_layers_modules_24_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_119 + linear
            hidden_states_119 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_25_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_25_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_51(torch.nn.Module):
        def forward(
            self,
            query_77: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_77: "f16[s72, 64, 128]",
            value_25: "f16[s72, 64, 128]",
            output_51: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_77,
                    key_77,
                    value_25,
                    output_51,
                    "model.layers.25.self_attn.attn",
                )
            )
            query_77 = key_77 = value_25 = output_51 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_52(torch.nn.Module):
        def forward(
            self,
            output_51: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_128: "f16[s72, 8192]",
            l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_124: "f16[s72, 8192]",
            l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_51.view(-1, 8192)
            output_51 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_128,
                l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_128 = (
                l_self_modules_layers_modules_25_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_124 + linear
            hidden_states_124 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_26_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_26_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_53(torch.nn.Module):
        def forward(
            self,
            query_80: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_80: "f16[s72, 64, 128]",
            value_26: "f16[s72, 64, 128]",
            output_53: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_80,
                    key_80,
                    value_26,
                    output_53,
                    "model.layers.26.self_attn.attn",
                )
            )
            query_80 = key_80 = value_26 = output_53 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_54(torch.nn.Module):
        def forward(
            self,
            output_53: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_133: "f16[s72, 8192]",
            l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_129: "f16[s72, 8192]",
            l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_53.view(-1, 8192)
            output_53 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_133,
                l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_133 = (
                l_self_modules_layers_modules_26_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_129 + linear
            hidden_states_129 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_27_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_27_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_55(torch.nn.Module):
        def forward(
            self,
            query_83: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_83: "f16[s72, 64, 128]",
            value_27: "f16[s72, 64, 128]",
            output_55: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_83,
                    key_83,
                    value_27,
                    output_55,
                    "model.layers.27.self_attn.attn",
                )
            )
            query_83 = key_83 = value_27 = output_55 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_56(torch.nn.Module):
        def forward(
            self,
            output_55: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_138: "f16[s72, 8192]",
            l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_134: "f16[s72, 8192]",
            l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_55.view(-1, 8192)
            output_55 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_138,
                l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_138 = (
                l_self_modules_layers_modules_27_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_134 + linear
            hidden_states_134 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_28_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_28_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_57(torch.nn.Module):
        def forward(
            self,
            query_86: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_86: "f16[s72, 64, 128]",
            value_28: "f16[s72, 64, 128]",
            output_57: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_86,
                    key_86,
                    value_28,
                    output_57,
                    "model.layers.28.self_attn.attn",
                )
            )
            query_86 = key_86 = value_28 = output_57 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_58(torch.nn.Module):
        def forward(
            self,
            output_57: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_143: "f16[s72, 8192]",
            l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_139: "f16[s72, 8192]",
            l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_57.view(-1, 8192)
            output_57 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_143,
                l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_143 = (
                l_self_modules_layers_modules_28_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_139 + linear
            hidden_states_139 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_29_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_29_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_59(torch.nn.Module):
        def forward(
            self,
            query_89: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_89: "f16[s72, 64, 128]",
            value_29: "f16[s72, 64, 128]",
            output_59: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_89,
                    key_89,
                    value_29,
                    output_59,
                    "model.layers.29.self_attn.attn",
                )
            )
            query_89 = key_89 = value_29 = output_59 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_60(torch.nn.Module):
        def forward(
            self,
            output_59: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_148: "f16[s72, 8192]",
            l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_144: "f16[s72, 8192]",
            l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_59.view(-1, 8192)
            output_59 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_148,
                l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_148 = (
                l_self_modules_layers_modules_29_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_144 + linear
            hidden_states_144 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_30_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_30_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_61(torch.nn.Module):
        def forward(
            self,
            query_92: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_92: "f16[s72, 64, 128]",
            value_30: "f16[s72, 64, 128]",
            output_61: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_92,
                    key_92,
                    value_30,
                    output_61,
                    "model.layers.30.self_attn.attn",
                )
            )
            query_92 = key_92 = value_30 = output_61 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_62(torch.nn.Module):
        def forward(
            self,
            output_61: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_153: "f16[s72, 8192]",
            l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_149: "f16[s72, 8192]",
            l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_61.view(-1, 8192)
            output_61 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_153,
                l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_153 = (
                l_self_modules_layers_modules_30_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_149 + linear
            hidden_states_149 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_31_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_31_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_63(torch.nn.Module):
        def forward(
            self,
            query_95: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_95: "f16[s72, 64, 128]",
            value_31: "f16[s72, 64, 128]",
            output_63: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_95,
                    key_95,
                    value_31,
                    output_63,
                    "model.layers.31.self_attn.attn",
                )
            )
            query_95 = key_95 = value_31 = output_63 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_64(torch.nn.Module):
        def forward(
            self,
            output_63: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_158: "f16[s72, 8192]",
            l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_154: "f16[s72, 8192]",
            l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_63.view(-1, 8192)
            output_63 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_158,
                l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_158 = (
                l_self_modules_layers_modules_31_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_154 + linear
            hidden_states_154 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_32_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_32_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_65(torch.nn.Module):
        def forward(
            self,
            query_98: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_98: "f16[s72, 64, 128]",
            value_32: "f16[s72, 64, 128]",
            output_65: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_98,
                    key_98,
                    value_32,
                    output_65,
                    "model.layers.32.self_attn.attn",
                )
            )
            query_98 = key_98 = value_32 = output_65 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_66(torch.nn.Module):
        def forward(
            self,
            output_65: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_163: "f16[s72, 8192]",
            l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_159: "f16[s72, 8192]",
            l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_65.view(-1, 8192)
            output_65 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_163,
                l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_163 = (
                l_self_modules_layers_modules_32_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_159 + linear
            hidden_states_159 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_33_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_33_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_67(torch.nn.Module):
        def forward(
            self,
            query_101: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_101: "f16[s72, 64, 128]",
            value_33: "f16[s72, 64, 128]",
            output_67: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_101,
                    key_101,
                    value_33,
                    output_67,
                    "model.layers.33.self_attn.attn",
                )
            )
            query_101 = key_101 = value_33 = output_67 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_68(torch.nn.Module):
        def forward(
            self,
            output_67: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_168: "f16[s72, 8192]",
            l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_164: "f16[s72, 8192]",
            l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_67.view(-1, 8192)
            output_67 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_168,
                l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_168 = (
                l_self_modules_layers_modules_33_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_164 + linear
            hidden_states_164 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_34_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_34_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_69(torch.nn.Module):
        def forward(
            self,
            query_104: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_104: "f16[s72, 64, 128]",
            value_34: "f16[s72, 64, 128]",
            output_69: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_104,
                    key_104,
                    value_34,
                    output_69,
                    "model.layers.34.self_attn.attn",
                )
            )
            query_104 = key_104 = value_34 = output_69 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_70(torch.nn.Module):
        def forward(
            self,
            output_69: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_173: "f16[s72, 8192]",
            l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_169: "f16[s72, 8192]",
            l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_69.view(-1, 8192)
            output_69 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_173,
                l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_173 = (
                l_self_modules_layers_modules_34_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_169 + linear
            hidden_states_169 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_35_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_35_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_71(torch.nn.Module):
        def forward(
            self,
            query_107: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_107: "f16[s72, 64, 128]",
            value_35: "f16[s72, 64, 128]",
            output_71: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_107,
                    key_107,
                    value_35,
                    output_71,
                    "model.layers.35.self_attn.attn",
                )
            )
            query_107 = key_107 = value_35 = output_71 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_72(torch.nn.Module):
        def forward(
            self,
            output_71: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_178: "f16[s72, 8192]",
            l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_174: "f16[s72, 8192]",
            l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_71.view(-1, 8192)
            output_71 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_178,
                l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_178 = (
                l_self_modules_layers_modules_35_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_174 + linear
            hidden_states_174 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_36_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_36_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_73(torch.nn.Module):
        def forward(
            self,
            query_110: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_110: "f16[s72, 64, 128]",
            value_36: "f16[s72, 64, 128]",
            output_73: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_110,
                    key_110,
                    value_36,
                    output_73,
                    "model.layers.36.self_attn.attn",
                )
            )
            query_110 = key_110 = value_36 = output_73 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_74(torch.nn.Module):
        def forward(
            self,
            output_73: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_183: "f16[s72, 8192]",
            l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_179: "f16[s72, 8192]",
            l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_73.view(-1, 8192)
            output_73 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_183,
                l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_183 = (
                l_self_modules_layers_modules_36_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_179 + linear
            hidden_states_179 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_37_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_37_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_75(torch.nn.Module):
        def forward(
            self,
            query_113: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_113: "f16[s72, 64, 128]",
            value_37: "f16[s72, 64, 128]",
            output_75: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_113,
                    key_113,
                    value_37,
                    output_75,
                    "model.layers.37.self_attn.attn",
                )
            )
            query_113 = key_113 = value_37 = output_75 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_76(torch.nn.Module):
        def forward(
            self,
            output_75: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_188: "f16[s72, 8192]",
            l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_184: "f16[s72, 8192]",
            l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_75.view(-1, 8192)
            output_75 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_188,
                l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_188 = (
                l_self_modules_layers_modules_37_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_184 + linear
            hidden_states_184 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_38_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_38_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_77(torch.nn.Module):
        def forward(
            self,
            query_116: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_116: "f16[s72, 64, 128]",
            value_38: "f16[s72, 64, 128]",
            output_77: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_116,
                    key_116,
                    value_38,
                    output_77,
                    "model.layers.38.self_attn.attn",
                )
            )
            query_116 = key_116 = value_38 = output_77 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_78(torch.nn.Module):
        def forward(
            self,
            output_77: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_193: "f16[s72, 8192]",
            l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_189: "f16[s72, 8192]",
            l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_: "f16[8192]",
            l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_: "f16[24576, 8192]",
            l_positions_: "i64[s72]",
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f16[8192, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_77.view(-1, 8192)
            output_77 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_193,
                l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_193 = (
                l_self_modules_layers_modules_38_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_189 + linear
            hidden_states_189 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = (
                l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_.to(
                    torch.float32
                )
            )
            l_self_modules_layers_modules_39_modules_input_layernorm_parameters_weight_ = (
                None
            )
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f16[s72, 24576]" = torch._C._nn.linear(
                to_2,
                l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_,
                None,
            )
            l_self_modules_layers_modules_39_modules_self_attn_modules_qkv_proj_parameters_weight_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:225 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([8192, 8192, 8192], dim=-1)
            linear_3 = None
            getitem_2: "f16[s72, 8192]" = split[0]
            getitem_3: "f16[s72, 8192]" = split[1]
            getitem_4: "f16[s72, 8192]" = split[2]
            split = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:89 in forward_native, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten()
            l_positions_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:91 in forward_native, code: cos_sin = self.cos_sin_cache.index_select(0, positions)
            index_select: "f16[s72, 128]" = (
                l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
                    0, flatten
                )
            )
            l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
                flatten
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:92 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim=-1)
            index_select = None
            getitem_5: "f16[s72, 64]" = chunk[0]
            getitem_6: "f16[s72, 64]" = chunk[1]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:94 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:95 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "f16[s72, 64, 128]" = getitem_2.view(s72, -1, 128)
            getitem_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:96 in forward_native, code: query_rot = query[..., :self.rotary_dim]
            getitem_7: "f16[s72, 64, 128]" = view_1[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:97 in forward_native, code: query_pass = query[..., self.rotary_dim:]
            getitem_8: "f16[s72, 64, 0]" = view_1[(Ellipsis, slice(128, None, None))]
            view_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            to_3: "f16[s72, 1, 64]" = unsqueeze.to(torch.float16)
            unsqueeze = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            to_4: "f16[s72, 1, 64]" = unsqueeze_1.to(torch.float16)
            unsqueeze_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_9: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(None, None, 2))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_10: "f16[s72, 64, 64]" = getitem_7[(Ellipsis, slice(1, None, 2))]
            getitem_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_3: "f16[s72, 64, 64]" = getitem_9 * to_3
            mul_4: "f16[s72, 64, 64]" = getitem_10 * to_4
            sub_2: "f16[s72, 64, 64]" = mul_3 - mul_4
            mul_3 = mul_4 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_5: "f16[s72, 64, 64]" = getitem_10 * to_3
            getitem_10 = to_3 = None
            mul_6: "f16[s72, 64, 64]" = getitem_9 * to_4
            getitem_9 = to_4 = None
            add_3: "f16[s72, 64, 64]" = mul_5 + mul_6
            mul_5 = mul_6 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "f16[s72, 64, 64, 2]" = torch.stack((sub_2, add_3), dim=-1)
            sub_2 = add_3 = None
            flatten_1: "f16[s72, 64, 128]" = stack.flatten(-2)
            stack = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:100 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "f16[s72, 64, 128]" = torch.cat((flatten_1, getitem_8), dim=-1)
            flatten_1 = getitem_8 = None
            reshape: "f16[s72, 8192]" = cat.reshape(size)
            cat = size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:104 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:105 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "f16[s72, 64, 128]" = getitem_3.view(s72, -1, 128)
            getitem_3 = s72 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:106 in forward_native, code: key_rot = key[..., :self.rotary_dim]
            getitem_11: "f16[s72, 64, 128]" = view_2[(Ellipsis, slice(None, 128, None))]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:107 in forward_native, code: key_pass = key[..., self.rotary_dim:]
            getitem_12: "f16[s72, 64, 0]" = view_2[(Ellipsis, slice(128, None, None))]
            view_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:35 in apply_rotary_emb_torch, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f16[s72, 1, 64]" = getitem_5.unsqueeze(-2)
            getitem_5 = None
            to_5: "f16[s72, 1, 64]" = unsqueeze_2.to(torch.float16)
            unsqueeze_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:36 in apply_rotary_emb_torch, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f16[s72, 1, 64]" = getitem_6.unsqueeze(-2)
            getitem_6 = None
            to_6: "f16[s72, 1, 64]" = unsqueeze_3.to(torch.float16)
            unsqueeze_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:40 in apply_rotary_emb_torch, code: x1 = x[..., ::2]
            getitem_13: "f16[s72, 64, 64]" = getitem_11[
                (Ellipsis, slice(None, None, 2))
            ]

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:41 in apply_rotary_emb_torch, code: x2 = x[..., 1::2]
            getitem_14: "f16[s72, 64, 64]" = getitem_11[(Ellipsis, slice(1, None, 2))]
            getitem_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:42 in apply_rotary_emb_torch, code: o1 = x1 * cos - x2 * sin
            mul_7: "f16[s72, 64, 64]" = getitem_13 * to_5
            mul_8: "f16[s72, 64, 64]" = getitem_14 * to_6
            sub_3: "f16[s72, 64, 64]" = mul_7 - mul_8
            mul_7 = mul_8 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:43 in apply_rotary_emb_torch, code: o2 = x2 * cos + x1 * sin
            mul_9: "f16[s72, 64, 64]" = getitem_14 * to_5
            getitem_14 = to_5 = None
            mul_10: "f16[s72, 64, 64]" = getitem_13 * to_6
            getitem_13 = to_6 = None
            add_4: "f16[s72, 64, 64]" = mul_9 + mul_10
            mul_9 = mul_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:47 in apply_rotary_emb_torch, code: return torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "f16[s72, 64, 64, 2]" = torch.stack((sub_3, add_4), dim=-1)
            sub_3 = add_4 = None
            flatten_2: "f16[s72, 64, 128]" = stack_1.flatten(-2)
            stack_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:110 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "f16[s72, 64, 128]" = torch.cat((flatten_2, getitem_12), dim=-1)
            flatten_2 = getitem_12 = None
            reshape_1: "f16[s72, 8192]" = cat_1.reshape(size_1)
            cat_1 = size_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size_2 = reshape.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "f16[s72, 8192]" = torch.zeros(
                size_2, dtype=torch.float16, device=device(type="cuda", index=0)
            )
            size_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f16[s72, 64, 128]" = reshape.view(-1, 64, 128)
            reshape = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f16[s72, 64, 128]" = zeros.view(-1, 64, 128)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f16[s72, 64, 128]" = reshape_1.view(-1, 64, 128)
            reshape_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f16[s72, 64, 128]" = getitem_4.view(-1, 64, 128)
            getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)

    class submod_79(torch.nn.Module):
        def forward(
            self,
            query_119: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            key_119: "f16[s72, 64, 128]",
            value_39: "f16[s72, 64, 128]",
            output_79: "f16[s72, 64, 128]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_119,
                    key_119,
                    value_39,
                    output_79,
                    "model.layers.39.self_attn.attn",
                )
            )
            query_119 = key_119 = value_39 = output_79 = (
                unified_attention_with_output
            ) = None
            return ()

    class submod_80(torch.nn.Module):
        def forward(
            self,
            output_79: "f16[s72, 64, 128]",
            s72: "Sym(s72)",
            l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
            hidden_states_198: "f16[s72, 8192]",
            l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_: "f16[45056, 8192]",
            l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
            hidden_states_194: "f16[s72, 8192]",
            l_self_modules_norm_parameters_weight_: "f16[8192]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "f16[s72, 8192]" = output_79.view(-1, 8192)
            output_79 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f16[s72, 8192]" = torch._C._nn.linear(
                view,
                l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_,
                None,
            )
            view = (
                l_self_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f16[s72, 45056]" = torch._C._nn.linear(
                hidden_states_198,
                l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_,
                None,
            )
            hidden_states_198 = (
                l_self_modules_layers_modules_39_modules_mlp_modules_gate_up_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:82 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f16[s72, 22528]" = linear_1[(Ellipsis, slice(None, 22528, None))]
            silu: "f16[s72, 22528]" = torch.nn.functional.silu(getitem)
            getitem = None
            getitem_1: "f16[s72, 22528]" = linear_1[
                (Ellipsis, slice(22528, None, None))
            ]
            linear_1 = None
            mul: "f16[s72, 22528]" = silu * getitem_1
            silu = getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f16[s72, 8192]" = torch._C._nn.linear(
                mul,
                l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_,
                None,
            )
            mul = (
                l_self_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:271 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "f16[s72, 8192]" = hidden_states_194 + linear
            hidden_states_194 = linear = None
            add_1: "f16[s72, 8192]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:63 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 8192]" = add_1.to(torch.float32)
            add_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:64 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim=True)

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:65 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 8192]" = to - mean
            pow_1: "f32[s72, 8192]" = sub.pow(2)
            sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim=True)
            pow_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:66 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance +
            sub_1: "f32[s72, 8192]" = to - mean
            to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05
            mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2)
            add_2 = None
            mul_1: "f32[s72, 8192]" = sub_1 * rsqrt
            sub_1 = rsqrt = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:68 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[8192]" = l_self_modules_norm_parameters_weight_.to(torch.float32)
            l_self_modules_norm_parameters_weight_ = None
            mul_2: "f32[s72, 8192]" = to_1 * mul_1
            to_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:69 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "f16[s72, 8192]" = mul_2.to(torch.float16)
            mul_2 = None
            return to_2
