class GraphModule(torch.nn.Module):
    def forward(
        self,
        s27: "Sym(s27)",
        L_kwargs_input_ids_: "i64[1, s27]",
        L_self_modules_model_modules_embed_tokens_parameters_weight_: "f16[256000, 8192]",
        s70: "Sym(s27)",
        L_kwargs_position_ids_: "i64[1, s27]",
        L_self_modules_model_modules_rotary_emb_buffers_inv_freq_: "f16[64]",
        L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_10_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_11_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_12_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_13_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_14_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_15_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_16_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_17_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_18_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_19_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_20_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_21_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_22_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_23_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_24_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_25_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_26_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_27_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_28_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_29_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_30_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_31_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_32_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_33_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_34_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_35_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_36_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_37_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_38_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_layers_modules_39_modules_input_layernorm_parameters_weight_: "f16[8192]",
        L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_q_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_k_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_v_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_: "f16[8192, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_gate_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_up_proj_parameters_weight_: "f16[22528, 8192]",
        L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_: "f16[8192, 22528]",
        L_self_modules_model_modules_norm_parameters_weight_: "f16[8192]",
    ):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_model_modules_embed_tokens_parameters_weight_ = (
            L_self_modules_model_modules_embed_tokens_parameters_weight_
        )
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = (
            L_self_modules_model_modules_rotary_emb_buffers_inv_freq_
        )
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_norm_parameters_weight_ = (
            L_self_modules_model_modules_norm_parameters_weight_
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:396 in forward, code: inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
        inputs_embeds: "f16[1, s27, 8192]" = torch.nn.functional.embedding(
            l_kwargs_input_ids_,
            l_self_modules_model_modules_embed_tokens_parameters_weight_,
            0,
            None,
            2.0,
            False,
            False,
        )
        l_kwargs_input_ids_ = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:403 in forward, code: cache_position: torch.Tensor = torch.arange(
        cache_position: "i64[s27]" = torch.arange(0, s27, device=device(type="cpu"))

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_11: "i64[1, 1]" = l_kwargs_position_ids_[
            (slice(None, None, None), slice(None, 1, None))
        ]
        first_dummy_value: "i64[1, 1]" = getitem_11 - 1
        getitem_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s27]" = torch.diff(
            l_kwargs_position_ids_, prepend=first_dummy_value, dim=-1
        )
        first_dummy_value = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s27]" = position_diff != 1
        position_diff = None
        packed_sequence_mask: "i64[1, s27]" = ne.cumsum(-1)
        ne = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s27]" = torch.arange(s27, device=device(type="cpu"))

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0
        kv_arange_1: "i64[s27]" = kv_arange
        kv_arange = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:386 in sdpa_mask_recent_torch, code: batch_arange = torch.arange(batch_size, device=cache_position.device)
        batch_arange: "i64[1]" = torch.arange(1, device=device(type="cpu"))

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:387 in sdpa_mask_recent_torch, code: head_arange = torch.arange(1, device=cache_position.device)
        head_arange: "i64[1]" = torch.arange(1, device=device(type="cpu"))

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions = torch._functorch.vmap.lazy_load_decompositions()
        lazy_load_decompositions = None

        # No stacktrace found for following nodes
        _vmap_increment_nesting = torch._C._functorch._vmap_increment_nesting(
            1, "error"
        )
        _vmap_increment_nesting = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child: "i64[]" = torch._C._functorch._add_batch_dim(batch_arange, 0, 1)
        batch_arange = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_1 = torch._functorch.vmap.lazy_load_decompositions()
        lazy_load_decompositions_1 = None

        # No stacktrace found for following nodes
        _vmap_increment_nesting_1 = torch._C._functorch._vmap_increment_nesting(
            1, "error"
        )
        _vmap_increment_nesting_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_1: "i64[]" = torch._C._functorch._add_batch_dim(head_arange, 0, 2)
        head_arange = child_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_2 = torch._functorch.vmap.lazy_load_decompositions()
        lazy_load_decompositions_2 = None

        # No stacktrace found for following nodes
        _vmap_increment_nesting_2 = torch._C._functorch._vmap_increment_nesting(
            s27, "error"
        )
        _vmap_increment_nesting_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._C._functorch._add_batch_dim(cache_position, 0, 3)
        cache_position = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.vmap.lazy_load_decompositions()
        lazy_load_decompositions_3 = None

        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._C._functorch._vmap_increment_nesting(
            s27, "error"
        )
        _vmap_increment_nesting_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._C._functorch._add_batch_dim(kv_arange_1, 0, 4)
        kv_arange_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype=torch.bool)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to: "b8[]" = le.to(device(type="cpu"))
        le = None
        result_1: "b8[]" = result.__and__(to)
        result = to = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:100 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2])
        child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3])
        packed_sequence_mask = child = child_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1)
        index = index_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = eq.to(device(type="cpu"))
        eq = None
        result_2: "b8[]" = result_1.__and__(to_1)
        result_1 = to_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[s27]" = torch._C._functorch._remove_batch_dim(
            result_2, 4, s27, 0
        )
        result_2 = None

        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._C._functorch._vmap_decrement_nesting()
        _vmap_decrement_nesting = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[s27, s27]" = torch._C._functorch._remove_batch_dim(
            batched_outputs, 3, s27, 0
        )
        batched_outputs = None

        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._C._functorch._vmap_decrement_nesting()
        _vmap_decrement_nesting_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, s27, s27]" = torch._C._functorch._remove_batch_dim(
            batched_outputs_1, 2, 1, 0
        )
        batched_outputs_1 = None

        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._C._functorch._vmap_decrement_nesting()
        _vmap_decrement_nesting_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, s27, s27]" = torch._C._functorch._remove_batch_dim(
            batched_outputs_2, 1, 1, 0
        )
        batched_outputs_2 = None

        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._C._functorch._vmap_decrement_nesting()
        _vmap_decrement_nesting_3 = None
        _set_grad_enabled = torch._C._set_grad_enabled(False)
        _set_grad_enabled = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:91 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        getitem_16: "f16[1, 64, 1]" = (
            l_self_modules_model_modules_rotary_emb_buffers_inv_freq_[
                (None, slice(None, None, None), None)
            ]
        )
        l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 64, 1]" = getitem_16.float()
        getitem_16 = None
        inv_freq_expanded: "f32[1, 64, 1]" = float_1.expand(1, -1, 1)
        float_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:92 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s27]" = l_kwargs_position_ids_[
            (slice(None, None, None), None, slice(None, None, None))
        ]
        l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s27]" = getitem_19.float()
        getitem_19 = None

        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast(
            "cpu", None, False, None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:96 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 64, 1]" = inv_freq_expanded.float()
        inv_freq_expanded = None
        float_4: "f32[1, 1, s27]" = position_ids_expanded.float()
        position_ids_expanded = None
        matmul: "f32[1, 64, s27]" = float_3 @ float_4
        float_3 = float_4 = None
        freqs: "f32[1, s27, 64]" = matmul.transpose(1, 2)
        matmul = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:97 in forward, code: emb = torch.repeat_interleave(freqs, 2, dim=-1)  # diff from Llama: we interleave() instead of cat()
        emb: "f32[1, s27, 128]" = torch.repeat_interleave(freqs, 2, dim=-1)
        freqs = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:98 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s27, 128]" = emb.cos()
        cos_1: "f32[1, s27, 128]" = cos * 1.0
        cos = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:99 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s27, 128]" = emb.sin()
        emb = None
        sin_1: "f32[1, s27, 128]" = sin * 1.0
        sin = None

        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast)
        _enter_autocast = _exit_autocast = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:101 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f16[1, s27, 128]" = cos_1.to(dtype=torch.float16)
        cos_1 = None
        sin_2: "f16[1, s27, 128]" = sin_1.to(dtype=torch.float16)
        sin_1 = None

        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True)
        _set_grad_enabled_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:209 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once("python.nn_module")
        _log_api_usage_once = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states: "f32[1, s27, 8192]" = inputs_embeds.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean: "f32[1, s27, 1]" = hidden_states.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_1: "f32[1, s27, 8192]" = hidden_states - mean
        pow_1: "f32[1, s27, 8192]" = sub_1.pow(2)
        sub_1 = None
        variance: "f32[1, s27, 1]" = pow_1.mean(-1, keepdim=True)
        pow_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_2: "f32[1, s27, 8192]" = hidden_states - mean
        hidden_states = mean = None
        add_1: "f32[1, s27, 1]" = variance + 1e-05
        variance = None
        rsqrt: "f32[1, s27, 1]" = torch.rsqrt(add_1)
        add_1 = None
        hidden_states_1: "f32[1, s27, 8192]" = sub_2 * rsqrt
        sub_2 = rsqrt = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_5: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_2: "f32[1, s27, 8192]" = to_5 * hidden_states_1
        to_5 = hidden_states_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_3: "f16[1, s27, 8192]" = hidden_states_2.to(torch.float16)
        hidden_states_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_3,
            l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states: "f16[1, s27, 64, 128]" = linear.view((1, s27, -1, 128))
        linear = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_1: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_3,
            l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states: "f16[1, s27, 64, 128]" = linear_1.view((1, s27, -1, 128))
        linear_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_2: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_3,
            l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states: "f16[1, s27, 64, 128]" = linear_2.view((1, s27, -1, 128))
        linear_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_1: "f16[1, 64, s27, 128]" = query_states.transpose(1, 2)
        query_states = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_1: "f16[1, 64, s27, 128]" = key_states.transpose(1, 2)
        key_states = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_1: "f16[1, 64, s27, 128]" = value_states.transpose(1, 2)
        value_states = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q: "f32[1, 64, s27, 128]" = query_states_1.float()
        query_states_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k: "f32[1, 64, s27, 128]" = key_states_1.float()
        key_states_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_4: "f32[1, 64, s27, 128]" = q * cos_3

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1: "f32[1, 64, s27, 64]" = q[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2: "f32[1, 64, s27, 64]" = q[(Ellipsis, slice(1, None, 2))]
        q = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg: "f32[1, 64, s27, 64]" = -x2
        x2 = None
        stack: "f32[1, 64, s27, 64, 2]" = torch.stack([neg, x1], dim=-1)
        neg = x1 = None
        rot_x: "f32[1, 64, s27, 128]" = stack.flatten(-2)
        stack = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "f32[1, 64, s27, 128]" = rot_x * sin_3
        rot_x = None
        q_embed: "f32[1, 64, s27, 128]" = mul_4 + mul_5
        mul_4 = mul_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_6: "f32[1, 64, s27, 128]" = k * cos_3
        cos_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_1: "f32[1, 64, s27, 64]" = k[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_1: "f32[1, 64, s27, 64]" = k[(Ellipsis, slice(1, None, 2))]
        k = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_1: "f32[1, 64, s27, 64]" = -x2_1
        x2_1 = None
        stack_1: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_1, x1_1], dim=-1)
        neg_1 = x1_1 = None
        rot_x_1: "f32[1, 64, s27, 128]" = stack_1.flatten(-2)
        stack_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "f32[1, 64, s27, 128]" = rot_x_1 * sin_3
        rot_x_1 = sin_3 = None
        k_embed: "f32[1, 64, s27, 128]" = mul_6 + mul_7
        mul_6 = mul_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_2: "f16[1, 64, s27, 128]" = q_embed.to(dtype=torch.float16)
        q_embed = None
        key_states_2: "f16[1, 64, s27, 128]" = k_embed.to(dtype=torch.float16)
        k_embed = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f16[1, 64, s27, 128]" = torch._C._nn.scaled_dot_product_attention(
            query_states_2,
            key_states_2,
            value_states_1,
            attn_mask=attention_mask,
            dropout_p=0.0,
            scale=0.08838834764831845,
            is_causal=False,
        )
        query_states_2 = key_states_2 = value_states_1 = attention_mask = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f16[1, s27, 64, 128]" = attn_output.transpose(1, 2)
        attn_output = None
        attn_output_1: "f16[1, s27, 64, 128]" = transpose_4.contiguous()
        transpose_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape: "f16[1, s27, 8192]" = attn_output_1.reshape(1, s27, -1)
        attn_output_1 = None
        attn_output_2: "f16[1, s27, 8192]" = reshape.contiguous()
        reshape = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_2,
            l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_2 = (
            l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_4: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_3,
            l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_4)
        linear_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_5: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_3,
            l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_3 = (
            l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_8: "f16[1, s27, 22528]" = silu * linear_5
        silu = linear_5 = None
        down_proj: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_8,
            l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_8 = (
            l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_4: "f16[1, s27, 8192]" = inputs_embeds + attn_output_3
        inputs_embeds = attn_output_3 = None
        hidden_states_4: "f16[1, s27, 8192]" = add_4 + down_proj
        add_4 = down_proj = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_5: "f32[1, s27, 8192]" = hidden_states_4.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_3: "f32[1, s27, 1]" = hidden_states_5.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_3: "f32[1, s27, 8192]" = hidden_states_5 - mean_3
        pow_2: "f32[1, s27, 8192]" = sub_3.pow(2)
        sub_3 = None
        variance_1: "f32[1, s27, 1]" = pow_2.mean(-1, keepdim=True)
        pow_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_4: "f32[1, s27, 8192]" = hidden_states_5 - mean_3
        hidden_states_5 = mean_3 = None
        add_6: "f32[1, s27, 1]" = variance_1 + 1e-05
        variance_1 = None
        rsqrt_1: "f32[1, s27, 1]" = torch.rsqrt(add_6)
        add_6 = None
        hidden_states_6: "f32[1, s27, 8192]" = sub_4 * rsqrt_1
        sub_4 = rsqrt_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_10: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_7: "f32[1, s27, 8192]" = to_10 * hidden_states_6
        to_10 = hidden_states_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_8: "f16[1, s27, 8192]" = hidden_states_7.to(torch.float16)
        hidden_states_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_7: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_8,
            l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_3: "f16[1, s27, 64, 128]" = linear_7.view((1, s27, -1, 128))
        linear_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_8: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_8,
            l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_3: "f16[1, s27, 64, 128]" = linear_8.view((1, s27, -1, 128))
        linear_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_9: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_8,
            l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_2: "f16[1, s27, 64, 128]" = linear_9.view((1, s27, -1, 128))
        linear_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_4: "f16[1, 64, s27, 128]" = query_states_3.transpose(1, 2)
        query_states_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_4: "f16[1, 64, s27, 128]" = key_states_3.transpose(1, 2)
        key_states_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_3: "f16[1, 64, s27, 128]" = value_states_2.transpose(1, 2)
        value_states_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_1: "f32[1, 64, s27, 128]" = query_states_4.float()
        query_states_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_1: "f32[1, 64, s27, 128]" = key_states_4.float()
        key_states_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_11: "f32[1, 64, s27, 128]" = q_1 * cos_4

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_2: "f32[1, 64, s27, 64]" = q_1[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_2: "f32[1, 64, s27, 64]" = q_1[(Ellipsis, slice(1, None, 2))]
        q_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_2: "f32[1, 64, s27, 64]" = -x2_2
        x2_2 = None
        stack_2: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_2, x1_2], dim=-1)
        neg_2 = x1_2 = None
        rot_x_2: "f32[1, 64, s27, 128]" = stack_2.flatten(-2)
        stack_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_12: "f32[1, 64, s27, 128]" = rot_x_2 * sin_4
        rot_x_2 = None
        q_embed_1: "f32[1, 64, s27, 128]" = mul_11 + mul_12
        mul_11 = mul_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_13: "f32[1, 64, s27, 128]" = k_1 * cos_4
        cos_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_3: "f32[1, 64, s27, 64]" = k_1[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_3: "f32[1, 64, s27, 64]" = k_1[(Ellipsis, slice(1, None, 2))]
        k_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_3: "f32[1, 64, s27, 64]" = -x2_3
        x2_3 = None
        stack_3: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_3, x1_3], dim=-1)
        neg_3 = x1_3 = None
        rot_x_3: "f32[1, 64, s27, 128]" = stack_3.flatten(-2)
        stack_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_14: "f32[1, 64, s27, 128]" = rot_x_3 * sin_4
        rot_x_3 = sin_4 = None
        k_embed_1: "f32[1, 64, s27, 128]" = mul_13 + mul_14
        mul_13 = mul_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_5: "f16[1, 64, s27, 128]" = q_embed_1.to(dtype=torch.float16)
        q_embed_1 = None
        key_states_5: "f16[1, 64, s27, 128]" = k_embed_1.to(dtype=torch.float16)
        k_embed_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_5,
                key_states_5,
                value_states_3,
                attn_mask=attention_mask_1,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_5 = key_states_5 = value_states_3 = attention_mask_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "f16[1, s27, 64, 128]" = attn_output_4.transpose(1, 2)
        attn_output_4 = None
        attn_output_5: "f16[1, s27, 64, 128]" = transpose_8.contiguous()
        transpose_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_1: "f16[1, s27, 8192]" = attn_output_5.reshape(1, s27, -1)
        attn_output_5 = None
        attn_output_6: "f16[1, s27, 8192]" = reshape_1.contiguous()
        reshape_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_6,
            l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_6 = (
            l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_11: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_8,
            l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_1: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_11)
        linear_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_12: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_8,
            l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_8 = (
            l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_15: "f16[1, s27, 22528]" = silu_1 * linear_12
        silu_1 = linear_12 = None
        down_proj_1: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_15,
            l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_15 = (
            l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_9: "f16[1, s27, 8192]" = hidden_states_4 + attn_output_7
        hidden_states_4 = attn_output_7 = None
        hidden_states_9: "f16[1, s27, 8192]" = add_9 + down_proj_1
        add_9 = down_proj_1 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_10: "f32[1, s27, 8192]" = hidden_states_9.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_6: "f32[1, s27, 1]" = hidden_states_10.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_5: "f32[1, s27, 8192]" = hidden_states_10 - mean_6
        pow_3: "f32[1, s27, 8192]" = sub_5.pow(2)
        sub_5 = None
        variance_2: "f32[1, s27, 1]" = pow_3.mean(-1, keepdim=True)
        pow_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_6: "f32[1, s27, 8192]" = hidden_states_10 - mean_6
        hidden_states_10 = mean_6 = None
        add_11: "f32[1, s27, 1]" = variance_2 + 1e-05
        variance_2 = None
        rsqrt_2: "f32[1, s27, 1]" = torch.rsqrt(add_11)
        add_11 = None
        hidden_states_11: "f32[1, s27, 8192]" = sub_6 * rsqrt_2
        sub_6 = rsqrt_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_15: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_2_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_12: "f32[1, s27, 8192]" = to_15 * hidden_states_11
        to_15 = hidden_states_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_13: "f16[1, s27, 8192]" = hidden_states_12.to(torch.float16)
        hidden_states_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_14: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_13,
            l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_6: "f16[1, s27, 64, 128]" = linear_14.view((1, s27, -1, 128))
        linear_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_15: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_13,
            l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_6: "f16[1, s27, 64, 128]" = linear_15.view((1, s27, -1, 128))
        linear_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_16: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_13,
            l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_4: "f16[1, s27, 64, 128]" = linear_16.view((1, s27, -1, 128))
        linear_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_7: "f16[1, 64, s27, 128]" = query_states_6.transpose(1, 2)
        query_states_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_7: "f16[1, 64, s27, 128]" = key_states_6.transpose(1, 2)
        key_states_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_5: "f16[1, 64, s27, 128]" = value_states_4.transpose(1, 2)
        value_states_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_2: "f32[1, 64, s27, 128]" = query_states_7.float()
        query_states_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_2: "f32[1, 64, s27, 128]" = key_states_7.float()
        key_states_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_5: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_5: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_18: "f32[1, 64, s27, 128]" = q_2 * cos_5

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_4: "f32[1, 64, s27, 64]" = q_2[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_4: "f32[1, 64, s27, 64]" = q_2[(Ellipsis, slice(1, None, 2))]
        q_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_4: "f32[1, 64, s27, 64]" = -x2_4
        x2_4 = None
        stack_4: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_4, x1_4], dim=-1)
        neg_4 = x1_4 = None
        rot_x_4: "f32[1, 64, s27, 128]" = stack_4.flatten(-2)
        stack_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_19: "f32[1, 64, s27, 128]" = rot_x_4 * sin_5
        rot_x_4 = None
        q_embed_2: "f32[1, 64, s27, 128]" = mul_18 + mul_19
        mul_18 = mul_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_20: "f32[1, 64, s27, 128]" = k_2 * cos_5
        cos_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_5: "f32[1, 64, s27, 64]" = k_2[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_5: "f32[1, 64, s27, 64]" = k_2[(Ellipsis, slice(1, None, 2))]
        k_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_5: "f32[1, 64, s27, 64]" = -x2_5
        x2_5 = None
        stack_5: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_5, x1_5], dim=-1)
        neg_5 = x1_5 = None
        rot_x_5: "f32[1, 64, s27, 128]" = stack_5.flatten(-2)
        stack_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_21: "f32[1, 64, s27, 128]" = rot_x_5 * sin_5
        rot_x_5 = sin_5 = None
        k_embed_2: "f32[1, 64, s27, 128]" = mul_20 + mul_21
        mul_20 = mul_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_8: "f16[1, 64, s27, 128]" = q_embed_2.to(dtype=torch.float16)
        q_embed_2 = None
        key_states_8: "f16[1, 64, s27, 128]" = k_embed_2.to(dtype=torch.float16)
        k_embed_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_2: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_8: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_8,
                key_states_8,
                value_states_5,
                attn_mask=attention_mask_2,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_8 = key_states_8 = value_states_5 = attention_mask_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_12: "f16[1, s27, 64, 128]" = attn_output_8.transpose(1, 2)
        attn_output_8 = None
        attn_output_9: "f16[1, s27, 64, 128]" = transpose_12.contiguous()
        transpose_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_2: "f16[1, s27, 8192]" = attn_output_9.reshape(1, s27, -1)
        attn_output_9 = None
        attn_output_10: "f16[1, s27, 8192]" = reshape_2.contiguous()
        reshape_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_11: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_10,
            l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_10 = (
            l_self_modules_model_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_18: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_13,
            l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_2: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_18)
        linear_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_19: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_13,
            l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_13 = (
            l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_22: "f16[1, s27, 22528]" = silu_2 * linear_19
        silu_2 = linear_19 = None
        down_proj_2: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_22,
            l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_22 = (
            l_self_modules_model_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_14: "f16[1, s27, 8192]" = hidden_states_9 + attn_output_11
        hidden_states_9 = attn_output_11 = None
        hidden_states_14: "f16[1, s27, 8192]" = add_14 + down_proj_2
        add_14 = down_proj_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_15: "f32[1, s27, 8192]" = hidden_states_14.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_9: "f32[1, s27, 1]" = hidden_states_15.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_7: "f32[1, s27, 8192]" = hidden_states_15 - mean_9
        pow_4: "f32[1, s27, 8192]" = sub_7.pow(2)
        sub_7 = None
        variance_3: "f32[1, s27, 1]" = pow_4.mean(-1, keepdim=True)
        pow_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_8: "f32[1, s27, 8192]" = hidden_states_15 - mean_9
        hidden_states_15 = mean_9 = None
        add_16: "f32[1, s27, 1]" = variance_3 + 1e-05
        variance_3 = None
        rsqrt_3: "f32[1, s27, 1]" = torch.rsqrt(add_16)
        add_16 = None
        hidden_states_16: "f32[1, s27, 8192]" = sub_8 * rsqrt_3
        sub_8 = rsqrt_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_20: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_3_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_17: "f32[1, s27, 8192]" = to_20 * hidden_states_16
        to_20 = hidden_states_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_18: "f16[1, s27, 8192]" = hidden_states_17.to(torch.float16)
        hidden_states_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_21: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_18,
            l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_9: "f16[1, s27, 64, 128]" = linear_21.view((1, s27, -1, 128))
        linear_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_22: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_18,
            l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_9: "f16[1, s27, 64, 128]" = linear_22.view((1, s27, -1, 128))
        linear_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_23: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_18,
            l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_6: "f16[1, s27, 64, 128]" = linear_23.view((1, s27, -1, 128))
        linear_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_10: "f16[1, 64, s27, 128]" = query_states_9.transpose(1, 2)
        query_states_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_10: "f16[1, 64, s27, 128]" = key_states_9.transpose(1, 2)
        key_states_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_7: "f16[1, 64, s27, 128]" = value_states_6.transpose(1, 2)
        value_states_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_3: "f32[1, 64, s27, 128]" = query_states_10.float()
        query_states_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_3: "f32[1, 64, s27, 128]" = key_states_10.float()
        key_states_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_6: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_6: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_25: "f32[1, 64, s27, 128]" = q_3 * cos_6

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_6: "f32[1, 64, s27, 64]" = q_3[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_6: "f32[1, 64, s27, 64]" = q_3[(Ellipsis, slice(1, None, 2))]
        q_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_6: "f32[1, 64, s27, 64]" = -x2_6
        x2_6 = None
        stack_6: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_6, x1_6], dim=-1)
        neg_6 = x1_6 = None
        rot_x_6: "f32[1, 64, s27, 128]" = stack_6.flatten(-2)
        stack_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_26: "f32[1, 64, s27, 128]" = rot_x_6 * sin_6
        rot_x_6 = None
        q_embed_3: "f32[1, 64, s27, 128]" = mul_25 + mul_26
        mul_25 = mul_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_27: "f32[1, 64, s27, 128]" = k_3 * cos_6
        cos_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_7: "f32[1, 64, s27, 64]" = k_3[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_7: "f32[1, 64, s27, 64]" = k_3[(Ellipsis, slice(1, None, 2))]
        k_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_7: "f32[1, 64, s27, 64]" = -x2_7
        x2_7 = None
        stack_7: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_7, x1_7], dim=-1)
        neg_7 = x1_7 = None
        rot_x_7: "f32[1, 64, s27, 128]" = stack_7.flatten(-2)
        stack_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_28: "f32[1, 64, s27, 128]" = rot_x_7 * sin_6
        rot_x_7 = sin_6 = None
        k_embed_3: "f32[1, 64, s27, 128]" = mul_27 + mul_28
        mul_27 = mul_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_11: "f16[1, 64, s27, 128]" = q_embed_3.to(dtype=torch.float16)
        q_embed_3 = None
        key_states_11: "f16[1, 64, s27, 128]" = k_embed_3.to(dtype=torch.float16)
        k_embed_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_3: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_12: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_11,
                key_states_11,
                value_states_7,
                attn_mask=attention_mask_3,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_11 = key_states_11 = value_states_7 = attention_mask_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_16: "f16[1, s27, 64, 128]" = attn_output_12.transpose(1, 2)
        attn_output_12 = None
        attn_output_13: "f16[1, s27, 64, 128]" = transpose_16.contiguous()
        transpose_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_3: "f16[1, s27, 8192]" = attn_output_13.reshape(1, s27, -1)
        attn_output_13 = None
        attn_output_14: "f16[1, s27, 8192]" = reshape_3.contiguous()
        reshape_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_15: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_14,
            l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_14 = (
            l_self_modules_model_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_25: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_18,
            l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_3: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_25)
        linear_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_26: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_18,
            l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_18 = (
            l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_29: "f16[1, s27, 22528]" = silu_3 * linear_26
        silu_3 = linear_26 = None
        down_proj_3: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_29,
            l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_29 = (
            l_self_modules_model_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_19: "f16[1, s27, 8192]" = hidden_states_14 + attn_output_15
        hidden_states_14 = attn_output_15 = None
        hidden_states_19: "f16[1, s27, 8192]" = add_19 + down_proj_3
        add_19 = down_proj_3 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_20: "f32[1, s27, 8192]" = hidden_states_19.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_12: "f32[1, s27, 1]" = hidden_states_20.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_9: "f32[1, s27, 8192]" = hidden_states_20 - mean_12
        pow_5: "f32[1, s27, 8192]" = sub_9.pow(2)
        sub_9 = None
        variance_4: "f32[1, s27, 1]" = pow_5.mean(-1, keepdim=True)
        pow_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_10: "f32[1, s27, 8192]" = hidden_states_20 - mean_12
        hidden_states_20 = mean_12 = None
        add_21: "f32[1, s27, 1]" = variance_4 + 1e-05
        variance_4 = None
        rsqrt_4: "f32[1, s27, 1]" = torch.rsqrt(add_21)
        add_21 = None
        hidden_states_21: "f32[1, s27, 8192]" = sub_10 * rsqrt_4
        sub_10 = rsqrt_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_25: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_4_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_22: "f32[1, s27, 8192]" = to_25 * hidden_states_21
        to_25 = hidden_states_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_23: "f16[1, s27, 8192]" = hidden_states_22.to(torch.float16)
        hidden_states_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_28: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_23,
            l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_12: "f16[1, s27, 64, 128]" = linear_28.view((1, s27, -1, 128))
        linear_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_29: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_23,
            l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_12: "f16[1, s27, 64, 128]" = linear_29.view((1, s27, -1, 128))
        linear_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_30: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_23,
            l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_8: "f16[1, s27, 64, 128]" = linear_30.view((1, s27, -1, 128))
        linear_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_13: "f16[1, 64, s27, 128]" = query_states_12.transpose(1, 2)
        query_states_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_13: "f16[1, 64, s27, 128]" = key_states_12.transpose(1, 2)
        key_states_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_9: "f16[1, 64, s27, 128]" = value_states_8.transpose(1, 2)
        value_states_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_4: "f32[1, 64, s27, 128]" = query_states_13.float()
        query_states_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_4: "f32[1, 64, s27, 128]" = key_states_13.float()
        key_states_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_7: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_7: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_32: "f32[1, 64, s27, 128]" = q_4 * cos_7

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_8: "f32[1, 64, s27, 64]" = q_4[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_8: "f32[1, 64, s27, 64]" = q_4[(Ellipsis, slice(1, None, 2))]
        q_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_8: "f32[1, 64, s27, 64]" = -x2_8
        x2_8 = None
        stack_8: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_8, x1_8], dim=-1)
        neg_8 = x1_8 = None
        rot_x_8: "f32[1, 64, s27, 128]" = stack_8.flatten(-2)
        stack_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_33: "f32[1, 64, s27, 128]" = rot_x_8 * sin_7
        rot_x_8 = None
        q_embed_4: "f32[1, 64, s27, 128]" = mul_32 + mul_33
        mul_32 = mul_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_34: "f32[1, 64, s27, 128]" = k_4 * cos_7
        cos_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_9: "f32[1, 64, s27, 64]" = k_4[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_9: "f32[1, 64, s27, 64]" = k_4[(Ellipsis, slice(1, None, 2))]
        k_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_9: "f32[1, 64, s27, 64]" = -x2_9
        x2_9 = None
        stack_9: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_9, x1_9], dim=-1)
        neg_9 = x1_9 = None
        rot_x_9: "f32[1, 64, s27, 128]" = stack_9.flatten(-2)
        stack_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_35: "f32[1, 64, s27, 128]" = rot_x_9 * sin_7
        rot_x_9 = sin_7 = None
        k_embed_4: "f32[1, 64, s27, 128]" = mul_34 + mul_35
        mul_34 = mul_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_14: "f16[1, 64, s27, 128]" = q_embed_4.to(dtype=torch.float16)
        q_embed_4 = None
        key_states_14: "f16[1, 64, s27, 128]" = k_embed_4.to(dtype=torch.float16)
        k_embed_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_4: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_16: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_14,
                key_states_14,
                value_states_9,
                attn_mask=attention_mask_4,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_14 = key_states_14 = value_states_9 = attention_mask_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_20: "f16[1, s27, 64, 128]" = attn_output_16.transpose(1, 2)
        attn_output_16 = None
        attn_output_17: "f16[1, s27, 64, 128]" = transpose_20.contiguous()
        transpose_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_4: "f16[1, s27, 8192]" = attn_output_17.reshape(1, s27, -1)
        attn_output_17 = None
        attn_output_18: "f16[1, s27, 8192]" = reshape_4.contiguous()
        reshape_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_19: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_18,
            l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_18 = (
            l_self_modules_model_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_32: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_23,
            l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_4: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_32)
        linear_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_33: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_23,
            l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_23 = (
            l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_36: "f16[1, s27, 22528]" = silu_4 * linear_33
        silu_4 = linear_33 = None
        down_proj_4: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_36,
            l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_36 = (
            l_self_modules_model_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_24: "f16[1, s27, 8192]" = hidden_states_19 + attn_output_19
        hidden_states_19 = attn_output_19 = None
        hidden_states_24: "f16[1, s27, 8192]" = add_24 + down_proj_4
        add_24 = down_proj_4 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_25: "f32[1, s27, 8192]" = hidden_states_24.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_15: "f32[1, s27, 1]" = hidden_states_25.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_11: "f32[1, s27, 8192]" = hidden_states_25 - mean_15
        pow_6: "f32[1, s27, 8192]" = sub_11.pow(2)
        sub_11 = None
        variance_5: "f32[1, s27, 1]" = pow_6.mean(-1, keepdim=True)
        pow_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_12: "f32[1, s27, 8192]" = hidden_states_25 - mean_15
        hidden_states_25 = mean_15 = None
        add_26: "f32[1, s27, 1]" = variance_5 + 1e-05
        variance_5 = None
        rsqrt_5: "f32[1, s27, 1]" = torch.rsqrt(add_26)
        add_26 = None
        hidden_states_26: "f32[1, s27, 8192]" = sub_12 * rsqrt_5
        sub_12 = rsqrt_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_30: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_5_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_27: "f32[1, s27, 8192]" = to_30 * hidden_states_26
        to_30 = hidden_states_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_28: "f16[1, s27, 8192]" = hidden_states_27.to(torch.float16)
        hidden_states_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_35: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_28,
            l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_15: "f16[1, s27, 64, 128]" = linear_35.view((1, s27, -1, 128))
        linear_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_36: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_28,
            l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_15: "f16[1, s27, 64, 128]" = linear_36.view((1, s27, -1, 128))
        linear_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_37: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_28,
            l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_10: "f16[1, s27, 64, 128]" = linear_37.view((1, s27, -1, 128))
        linear_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_16: "f16[1, 64, s27, 128]" = query_states_15.transpose(1, 2)
        query_states_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_16: "f16[1, 64, s27, 128]" = key_states_15.transpose(1, 2)
        key_states_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_11: "f16[1, 64, s27, 128]" = value_states_10.transpose(1, 2)
        value_states_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_5: "f32[1, 64, s27, 128]" = query_states_16.float()
        query_states_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_5: "f32[1, 64, s27, 128]" = key_states_16.float()
        key_states_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_8: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_8: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_39: "f32[1, 64, s27, 128]" = q_5 * cos_8

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_10: "f32[1, 64, s27, 64]" = q_5[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_10: "f32[1, 64, s27, 64]" = q_5[(Ellipsis, slice(1, None, 2))]
        q_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_10: "f32[1, 64, s27, 64]" = -x2_10
        x2_10 = None
        stack_10: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_10, x1_10], dim=-1)
        neg_10 = x1_10 = None
        rot_x_10: "f32[1, 64, s27, 128]" = stack_10.flatten(-2)
        stack_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_40: "f32[1, 64, s27, 128]" = rot_x_10 * sin_8
        rot_x_10 = None
        q_embed_5: "f32[1, 64, s27, 128]" = mul_39 + mul_40
        mul_39 = mul_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_41: "f32[1, 64, s27, 128]" = k_5 * cos_8
        cos_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_11: "f32[1, 64, s27, 64]" = k_5[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_11: "f32[1, 64, s27, 64]" = k_5[(Ellipsis, slice(1, None, 2))]
        k_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_11: "f32[1, 64, s27, 64]" = -x2_11
        x2_11 = None
        stack_11: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_11, x1_11], dim=-1)
        neg_11 = x1_11 = None
        rot_x_11: "f32[1, 64, s27, 128]" = stack_11.flatten(-2)
        stack_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_42: "f32[1, 64, s27, 128]" = rot_x_11 * sin_8
        rot_x_11 = sin_8 = None
        k_embed_5: "f32[1, 64, s27, 128]" = mul_41 + mul_42
        mul_41 = mul_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_17: "f16[1, 64, s27, 128]" = q_embed_5.to(dtype=torch.float16)
        q_embed_5 = None
        key_states_17: "f16[1, 64, s27, 128]" = k_embed_5.to(dtype=torch.float16)
        k_embed_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_5: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_20: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_17,
                key_states_17,
                value_states_11,
                attn_mask=attention_mask_5,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_17 = key_states_17 = value_states_11 = attention_mask_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_24: "f16[1, s27, 64, 128]" = attn_output_20.transpose(1, 2)
        attn_output_20 = None
        attn_output_21: "f16[1, s27, 64, 128]" = transpose_24.contiguous()
        transpose_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_5: "f16[1, s27, 8192]" = attn_output_21.reshape(1, s27, -1)
        attn_output_21 = None
        attn_output_22: "f16[1, s27, 8192]" = reshape_5.contiguous()
        reshape_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_23: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_22,
            l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_22 = (
            l_self_modules_model_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_39: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_28,
            l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_5: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_39)
        linear_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_40: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_28,
            l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_28 = (
            l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_43: "f16[1, s27, 22528]" = silu_5 * linear_40
        silu_5 = linear_40 = None
        down_proj_5: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_43,
            l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_43 = (
            l_self_modules_model_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_29: "f16[1, s27, 8192]" = hidden_states_24 + attn_output_23
        hidden_states_24 = attn_output_23 = None
        hidden_states_29: "f16[1, s27, 8192]" = add_29 + down_proj_5
        add_29 = down_proj_5 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_30: "f32[1, s27, 8192]" = hidden_states_29.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_18: "f32[1, s27, 1]" = hidden_states_30.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_13: "f32[1, s27, 8192]" = hidden_states_30 - mean_18
        pow_7: "f32[1, s27, 8192]" = sub_13.pow(2)
        sub_13 = None
        variance_6: "f32[1, s27, 1]" = pow_7.mean(-1, keepdim=True)
        pow_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_14: "f32[1, s27, 8192]" = hidden_states_30 - mean_18
        hidden_states_30 = mean_18 = None
        add_31: "f32[1, s27, 1]" = variance_6 + 1e-05
        variance_6 = None
        rsqrt_6: "f32[1, s27, 1]" = torch.rsqrt(add_31)
        add_31 = None
        hidden_states_31: "f32[1, s27, 8192]" = sub_14 * rsqrt_6
        sub_14 = rsqrt_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_35: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_6_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_32: "f32[1, s27, 8192]" = to_35 * hidden_states_31
        to_35 = hidden_states_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_33: "f16[1, s27, 8192]" = hidden_states_32.to(torch.float16)
        hidden_states_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_42: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_33,
            l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_18: "f16[1, s27, 64, 128]" = linear_42.view((1, s27, -1, 128))
        linear_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_43: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_33,
            l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_18: "f16[1, s27, 64, 128]" = linear_43.view((1, s27, -1, 128))
        linear_43 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_44: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_33,
            l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_12: "f16[1, s27, 64, 128]" = linear_44.view((1, s27, -1, 128))
        linear_44 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_19: "f16[1, 64, s27, 128]" = query_states_18.transpose(1, 2)
        query_states_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_19: "f16[1, 64, s27, 128]" = key_states_18.transpose(1, 2)
        key_states_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_13: "f16[1, 64, s27, 128]" = value_states_12.transpose(1, 2)
        value_states_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_6: "f32[1, 64, s27, 128]" = query_states_19.float()
        query_states_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_6: "f32[1, 64, s27, 128]" = key_states_19.float()
        key_states_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_9: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_9: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_46: "f32[1, 64, s27, 128]" = q_6 * cos_9

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_12: "f32[1, 64, s27, 64]" = q_6[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_12: "f32[1, 64, s27, 64]" = q_6[(Ellipsis, slice(1, None, 2))]
        q_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_12: "f32[1, 64, s27, 64]" = -x2_12
        x2_12 = None
        stack_12: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_12, x1_12], dim=-1)
        neg_12 = x1_12 = None
        rot_x_12: "f32[1, 64, s27, 128]" = stack_12.flatten(-2)
        stack_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_47: "f32[1, 64, s27, 128]" = rot_x_12 * sin_9
        rot_x_12 = None
        q_embed_6: "f32[1, 64, s27, 128]" = mul_46 + mul_47
        mul_46 = mul_47 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_48: "f32[1, 64, s27, 128]" = k_6 * cos_9
        cos_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_13: "f32[1, 64, s27, 64]" = k_6[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_13: "f32[1, 64, s27, 64]" = k_6[(Ellipsis, slice(1, None, 2))]
        k_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_13: "f32[1, 64, s27, 64]" = -x2_13
        x2_13 = None
        stack_13: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_13, x1_13], dim=-1)
        neg_13 = x1_13 = None
        rot_x_13: "f32[1, 64, s27, 128]" = stack_13.flatten(-2)
        stack_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_49: "f32[1, 64, s27, 128]" = rot_x_13 * sin_9
        rot_x_13 = sin_9 = None
        k_embed_6: "f32[1, 64, s27, 128]" = mul_48 + mul_49
        mul_48 = mul_49 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_20: "f16[1, 64, s27, 128]" = q_embed_6.to(dtype=torch.float16)
        q_embed_6 = None
        key_states_20: "f16[1, 64, s27, 128]" = k_embed_6.to(dtype=torch.float16)
        k_embed_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_6: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_24: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_20,
                key_states_20,
                value_states_13,
                attn_mask=attention_mask_6,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_20 = key_states_20 = value_states_13 = attention_mask_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_28: "f16[1, s27, 64, 128]" = attn_output_24.transpose(1, 2)
        attn_output_24 = None
        attn_output_25: "f16[1, s27, 64, 128]" = transpose_28.contiguous()
        transpose_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_6: "f16[1, s27, 8192]" = attn_output_25.reshape(1, s27, -1)
        attn_output_25 = None
        attn_output_26: "f16[1, s27, 8192]" = reshape_6.contiguous()
        reshape_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_27: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_26,
            l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_26 = (
            l_self_modules_model_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_46: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_33,
            l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_6: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_46)
        linear_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_47: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_33,
            l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_33 = (
            l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_50: "f16[1, s27, 22528]" = silu_6 * linear_47
        silu_6 = linear_47 = None
        down_proj_6: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_50,
            l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_50 = (
            l_self_modules_model_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_34: "f16[1, s27, 8192]" = hidden_states_29 + attn_output_27
        hidden_states_29 = attn_output_27 = None
        hidden_states_34: "f16[1, s27, 8192]" = add_34 + down_proj_6
        add_34 = down_proj_6 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_35: "f32[1, s27, 8192]" = hidden_states_34.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_21: "f32[1, s27, 1]" = hidden_states_35.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_15: "f32[1, s27, 8192]" = hidden_states_35 - mean_21
        pow_8: "f32[1, s27, 8192]" = sub_15.pow(2)
        sub_15 = None
        variance_7: "f32[1, s27, 1]" = pow_8.mean(-1, keepdim=True)
        pow_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_16: "f32[1, s27, 8192]" = hidden_states_35 - mean_21
        hidden_states_35 = mean_21 = None
        add_36: "f32[1, s27, 1]" = variance_7 + 1e-05
        variance_7 = None
        rsqrt_7: "f32[1, s27, 1]" = torch.rsqrt(add_36)
        add_36 = None
        hidden_states_36: "f32[1, s27, 8192]" = sub_16 * rsqrt_7
        sub_16 = rsqrt_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_40: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_7_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_37: "f32[1, s27, 8192]" = to_40 * hidden_states_36
        to_40 = hidden_states_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_38: "f16[1, s27, 8192]" = hidden_states_37.to(torch.float16)
        hidden_states_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_49: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_38,
            l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_21: "f16[1, s27, 64, 128]" = linear_49.view((1, s27, -1, 128))
        linear_49 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_50: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_38,
            l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_21: "f16[1, s27, 64, 128]" = linear_50.view((1, s27, -1, 128))
        linear_50 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_51: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_38,
            l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_14: "f16[1, s27, 64, 128]" = linear_51.view((1, s27, -1, 128))
        linear_51 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_22: "f16[1, 64, s27, 128]" = query_states_21.transpose(1, 2)
        query_states_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_22: "f16[1, 64, s27, 128]" = key_states_21.transpose(1, 2)
        key_states_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_15: "f16[1, 64, s27, 128]" = value_states_14.transpose(1, 2)
        value_states_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_7: "f32[1, 64, s27, 128]" = query_states_22.float()
        query_states_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_7: "f32[1, 64, s27, 128]" = key_states_22.float()
        key_states_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_10: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_10: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_53: "f32[1, 64, s27, 128]" = q_7 * cos_10

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_14: "f32[1, 64, s27, 64]" = q_7[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_14: "f32[1, 64, s27, 64]" = q_7[(Ellipsis, slice(1, None, 2))]
        q_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_14: "f32[1, 64, s27, 64]" = -x2_14
        x2_14 = None
        stack_14: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_14, x1_14], dim=-1)
        neg_14 = x1_14 = None
        rot_x_14: "f32[1, 64, s27, 128]" = stack_14.flatten(-2)
        stack_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_54: "f32[1, 64, s27, 128]" = rot_x_14 * sin_10
        rot_x_14 = None
        q_embed_7: "f32[1, 64, s27, 128]" = mul_53 + mul_54
        mul_53 = mul_54 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_55: "f32[1, 64, s27, 128]" = k_7 * cos_10
        cos_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_15: "f32[1, 64, s27, 64]" = k_7[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_15: "f32[1, 64, s27, 64]" = k_7[(Ellipsis, slice(1, None, 2))]
        k_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_15: "f32[1, 64, s27, 64]" = -x2_15
        x2_15 = None
        stack_15: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_15, x1_15], dim=-1)
        neg_15 = x1_15 = None
        rot_x_15: "f32[1, 64, s27, 128]" = stack_15.flatten(-2)
        stack_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_56: "f32[1, 64, s27, 128]" = rot_x_15 * sin_10
        rot_x_15 = sin_10 = None
        k_embed_7: "f32[1, 64, s27, 128]" = mul_55 + mul_56
        mul_55 = mul_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_23: "f16[1, 64, s27, 128]" = q_embed_7.to(dtype=torch.float16)
        q_embed_7 = None
        key_states_23: "f16[1, 64, s27, 128]" = k_embed_7.to(dtype=torch.float16)
        k_embed_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_7: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_28: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_23,
                key_states_23,
                value_states_15,
                attn_mask=attention_mask_7,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_23 = key_states_23 = value_states_15 = attention_mask_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_32: "f16[1, s27, 64, 128]" = attn_output_28.transpose(1, 2)
        attn_output_28 = None
        attn_output_29: "f16[1, s27, 64, 128]" = transpose_32.contiguous()
        transpose_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_7: "f16[1, s27, 8192]" = attn_output_29.reshape(1, s27, -1)
        attn_output_29 = None
        attn_output_30: "f16[1, s27, 8192]" = reshape_7.contiguous()
        reshape_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_31: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_30,
            l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_30 = (
            l_self_modules_model_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_53: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_38,
            l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_7: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_53)
        linear_53 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_54: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_38,
            l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_38 = (
            l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_57: "f16[1, s27, 22528]" = silu_7 * linear_54
        silu_7 = linear_54 = None
        down_proj_7: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_57,
            l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_57 = (
            l_self_modules_model_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_39: "f16[1, s27, 8192]" = hidden_states_34 + attn_output_31
        hidden_states_34 = attn_output_31 = None
        hidden_states_39: "f16[1, s27, 8192]" = add_39 + down_proj_7
        add_39 = down_proj_7 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_40: "f32[1, s27, 8192]" = hidden_states_39.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_24: "f32[1, s27, 1]" = hidden_states_40.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_17: "f32[1, s27, 8192]" = hidden_states_40 - mean_24
        pow_9: "f32[1, s27, 8192]" = sub_17.pow(2)
        sub_17 = None
        variance_8: "f32[1, s27, 1]" = pow_9.mean(-1, keepdim=True)
        pow_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_18: "f32[1, s27, 8192]" = hidden_states_40 - mean_24
        hidden_states_40 = mean_24 = None
        add_41: "f32[1, s27, 1]" = variance_8 + 1e-05
        variance_8 = None
        rsqrt_8: "f32[1, s27, 1]" = torch.rsqrt(add_41)
        add_41 = None
        hidden_states_41: "f32[1, s27, 8192]" = sub_18 * rsqrt_8
        sub_18 = rsqrt_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_45: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_8_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_42: "f32[1, s27, 8192]" = to_45 * hidden_states_41
        to_45 = hidden_states_41 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_43: "f16[1, s27, 8192]" = hidden_states_42.to(torch.float16)
        hidden_states_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_56: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_43,
            l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_24: "f16[1, s27, 64, 128]" = linear_56.view((1, s27, -1, 128))
        linear_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_57: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_43,
            l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_24: "f16[1, s27, 64, 128]" = linear_57.view((1, s27, -1, 128))
        linear_57 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_58: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_43,
            l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_16: "f16[1, s27, 64, 128]" = linear_58.view((1, s27, -1, 128))
        linear_58 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_25: "f16[1, 64, s27, 128]" = query_states_24.transpose(1, 2)
        query_states_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_25: "f16[1, 64, s27, 128]" = key_states_24.transpose(1, 2)
        key_states_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_17: "f16[1, 64, s27, 128]" = value_states_16.transpose(1, 2)
        value_states_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_8: "f32[1, 64, s27, 128]" = query_states_25.float()
        query_states_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_8: "f32[1, 64, s27, 128]" = key_states_25.float()
        key_states_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_11: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_11: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_60: "f32[1, 64, s27, 128]" = q_8 * cos_11

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_16: "f32[1, 64, s27, 64]" = q_8[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_16: "f32[1, 64, s27, 64]" = q_8[(Ellipsis, slice(1, None, 2))]
        q_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_16: "f32[1, 64, s27, 64]" = -x2_16
        x2_16 = None
        stack_16: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_16, x1_16], dim=-1)
        neg_16 = x1_16 = None
        rot_x_16: "f32[1, 64, s27, 128]" = stack_16.flatten(-2)
        stack_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_61: "f32[1, 64, s27, 128]" = rot_x_16 * sin_11
        rot_x_16 = None
        q_embed_8: "f32[1, 64, s27, 128]" = mul_60 + mul_61
        mul_60 = mul_61 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_62: "f32[1, 64, s27, 128]" = k_8 * cos_11
        cos_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_17: "f32[1, 64, s27, 64]" = k_8[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_17: "f32[1, 64, s27, 64]" = k_8[(Ellipsis, slice(1, None, 2))]
        k_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_17: "f32[1, 64, s27, 64]" = -x2_17
        x2_17 = None
        stack_17: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_17, x1_17], dim=-1)
        neg_17 = x1_17 = None
        rot_x_17: "f32[1, 64, s27, 128]" = stack_17.flatten(-2)
        stack_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_63: "f32[1, 64, s27, 128]" = rot_x_17 * sin_11
        rot_x_17 = sin_11 = None
        k_embed_8: "f32[1, 64, s27, 128]" = mul_62 + mul_63
        mul_62 = mul_63 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_26: "f16[1, 64, s27, 128]" = q_embed_8.to(dtype=torch.float16)
        q_embed_8 = None
        key_states_26: "f16[1, 64, s27, 128]" = k_embed_8.to(dtype=torch.float16)
        k_embed_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_8: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_32: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_26,
                key_states_26,
                value_states_17,
                attn_mask=attention_mask_8,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_26 = key_states_26 = value_states_17 = attention_mask_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_36: "f16[1, s27, 64, 128]" = attn_output_32.transpose(1, 2)
        attn_output_32 = None
        attn_output_33: "f16[1, s27, 64, 128]" = transpose_36.contiguous()
        transpose_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_8: "f16[1, s27, 8192]" = attn_output_33.reshape(1, s27, -1)
        attn_output_33 = None
        attn_output_34: "f16[1, s27, 8192]" = reshape_8.contiguous()
        reshape_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_35: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_34,
            l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_34 = (
            l_self_modules_model_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_60: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_43,
            l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_8: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_60)
        linear_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_61: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_43,
            l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_43 = (
            l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_64: "f16[1, s27, 22528]" = silu_8 * linear_61
        silu_8 = linear_61 = None
        down_proj_8: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_64,
            l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_64 = (
            l_self_modules_model_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_44: "f16[1, s27, 8192]" = hidden_states_39 + attn_output_35
        hidden_states_39 = attn_output_35 = None
        hidden_states_44: "f16[1, s27, 8192]" = add_44 + down_proj_8
        add_44 = down_proj_8 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_45: "f32[1, s27, 8192]" = hidden_states_44.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_27: "f32[1, s27, 1]" = hidden_states_45.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_19: "f32[1, s27, 8192]" = hidden_states_45 - mean_27
        pow_10: "f32[1, s27, 8192]" = sub_19.pow(2)
        sub_19 = None
        variance_9: "f32[1, s27, 1]" = pow_10.mean(-1, keepdim=True)
        pow_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_20: "f32[1, s27, 8192]" = hidden_states_45 - mean_27
        hidden_states_45 = mean_27 = None
        add_46: "f32[1, s27, 1]" = variance_9 + 1e-05
        variance_9 = None
        rsqrt_9: "f32[1, s27, 1]" = torch.rsqrt(add_46)
        add_46 = None
        hidden_states_46: "f32[1, s27, 8192]" = sub_20 * rsqrt_9
        sub_20 = rsqrt_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_50: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_9_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_47: "f32[1, s27, 8192]" = to_50 * hidden_states_46
        to_50 = hidden_states_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_48: "f16[1, s27, 8192]" = hidden_states_47.to(torch.float16)
        hidden_states_47 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_63: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_48,
            l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_27: "f16[1, s27, 64, 128]" = linear_63.view((1, s27, -1, 128))
        linear_63 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_64: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_48,
            l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_27: "f16[1, s27, 64, 128]" = linear_64.view((1, s27, -1, 128))
        linear_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_65: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_48,
            l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_18: "f16[1, s27, 64, 128]" = linear_65.view((1, s27, -1, 128))
        linear_65 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_28: "f16[1, 64, s27, 128]" = query_states_27.transpose(1, 2)
        query_states_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_28: "f16[1, 64, s27, 128]" = key_states_27.transpose(1, 2)
        key_states_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_19: "f16[1, 64, s27, 128]" = value_states_18.transpose(1, 2)
        value_states_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_9: "f32[1, 64, s27, 128]" = query_states_28.float()
        query_states_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_9: "f32[1, 64, s27, 128]" = key_states_28.float()
        key_states_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_12: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_12: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_67: "f32[1, 64, s27, 128]" = q_9 * cos_12

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_18: "f32[1, 64, s27, 64]" = q_9[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_18: "f32[1, 64, s27, 64]" = q_9[(Ellipsis, slice(1, None, 2))]
        q_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_18: "f32[1, 64, s27, 64]" = -x2_18
        x2_18 = None
        stack_18: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_18, x1_18], dim=-1)
        neg_18 = x1_18 = None
        rot_x_18: "f32[1, 64, s27, 128]" = stack_18.flatten(-2)
        stack_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_68: "f32[1, 64, s27, 128]" = rot_x_18 * sin_12
        rot_x_18 = None
        q_embed_9: "f32[1, 64, s27, 128]" = mul_67 + mul_68
        mul_67 = mul_68 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_69: "f32[1, 64, s27, 128]" = k_9 * cos_12
        cos_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_19: "f32[1, 64, s27, 64]" = k_9[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_19: "f32[1, 64, s27, 64]" = k_9[(Ellipsis, slice(1, None, 2))]
        k_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_19: "f32[1, 64, s27, 64]" = -x2_19
        x2_19 = None
        stack_19: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_19, x1_19], dim=-1)
        neg_19 = x1_19 = None
        rot_x_19: "f32[1, 64, s27, 128]" = stack_19.flatten(-2)
        stack_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_70: "f32[1, 64, s27, 128]" = rot_x_19 * sin_12
        rot_x_19 = sin_12 = None
        k_embed_9: "f32[1, 64, s27, 128]" = mul_69 + mul_70
        mul_69 = mul_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_29: "f16[1, 64, s27, 128]" = q_embed_9.to(dtype=torch.float16)
        q_embed_9 = None
        key_states_29: "f16[1, 64, s27, 128]" = k_embed_9.to(dtype=torch.float16)
        k_embed_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_9: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_36: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_29,
                key_states_29,
                value_states_19,
                attn_mask=attention_mask_9,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_29 = key_states_29 = value_states_19 = attention_mask_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_40: "f16[1, s27, 64, 128]" = attn_output_36.transpose(1, 2)
        attn_output_36 = None
        attn_output_37: "f16[1, s27, 64, 128]" = transpose_40.contiguous()
        transpose_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_9: "f16[1, s27, 8192]" = attn_output_37.reshape(1, s27, -1)
        attn_output_37 = None
        attn_output_38: "f16[1, s27, 8192]" = reshape_9.contiguous()
        reshape_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_39: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_38,
            l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_38 = (
            l_self_modules_model_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_67: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_48,
            l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_9: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_67)
        linear_67 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_68: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_48,
            l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_48 = (
            l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_71: "f16[1, s27, 22528]" = silu_9 * linear_68
        silu_9 = linear_68 = None
        down_proj_9: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_71,
            l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_71 = (
            l_self_modules_model_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_49: "f16[1, s27, 8192]" = hidden_states_44 + attn_output_39
        hidden_states_44 = attn_output_39 = None
        hidden_states_49: "f16[1, s27, 8192]" = add_49 + down_proj_9
        add_49 = down_proj_9 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_50: "f32[1, s27, 8192]" = hidden_states_49.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_30: "f32[1, s27, 1]" = hidden_states_50.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_21: "f32[1, s27, 8192]" = hidden_states_50 - mean_30
        pow_11: "f32[1, s27, 8192]" = sub_21.pow(2)
        sub_21 = None
        variance_10: "f32[1, s27, 1]" = pow_11.mean(-1, keepdim=True)
        pow_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_22: "f32[1, s27, 8192]" = hidden_states_50 - mean_30
        hidden_states_50 = mean_30 = None
        add_51: "f32[1, s27, 1]" = variance_10 + 1e-05
        variance_10 = None
        rsqrt_10: "f32[1, s27, 1]" = torch.rsqrt(add_51)
        add_51 = None
        hidden_states_51: "f32[1, s27, 8192]" = sub_22 * rsqrt_10
        sub_22 = rsqrt_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_55: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_10_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_10_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_52: "f32[1, s27, 8192]" = to_55 * hidden_states_51
        to_55 = hidden_states_51 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_53: "f16[1, s27, 8192]" = hidden_states_52.to(torch.float16)
        hidden_states_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_70: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_53,
            l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_30: "f16[1, s27, 64, 128]" = linear_70.view((1, s27, -1, 128))
        linear_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_71: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_53,
            l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_30: "f16[1, s27, 64, 128]" = linear_71.view((1, s27, -1, 128))
        linear_71 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_72: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_53,
            l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_20: "f16[1, s27, 64, 128]" = linear_72.view((1, s27, -1, 128))
        linear_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_31: "f16[1, 64, s27, 128]" = query_states_30.transpose(1, 2)
        query_states_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_31: "f16[1, 64, s27, 128]" = key_states_30.transpose(1, 2)
        key_states_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_21: "f16[1, 64, s27, 128]" = value_states_20.transpose(1, 2)
        value_states_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_10: "f32[1, 64, s27, 128]" = query_states_31.float()
        query_states_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_10: "f32[1, 64, s27, 128]" = key_states_31.float()
        key_states_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_13: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_13: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_74: "f32[1, 64, s27, 128]" = q_10 * cos_13

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_20: "f32[1, 64, s27, 64]" = q_10[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_20: "f32[1, 64, s27, 64]" = q_10[(Ellipsis, slice(1, None, 2))]
        q_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_20: "f32[1, 64, s27, 64]" = -x2_20
        x2_20 = None
        stack_20: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_20, x1_20], dim=-1)
        neg_20 = x1_20 = None
        rot_x_20: "f32[1, 64, s27, 128]" = stack_20.flatten(-2)
        stack_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_75: "f32[1, 64, s27, 128]" = rot_x_20 * sin_13
        rot_x_20 = None
        q_embed_10: "f32[1, 64, s27, 128]" = mul_74 + mul_75
        mul_74 = mul_75 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_76: "f32[1, 64, s27, 128]" = k_10 * cos_13
        cos_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_21: "f32[1, 64, s27, 64]" = k_10[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_21: "f32[1, 64, s27, 64]" = k_10[(Ellipsis, slice(1, None, 2))]
        k_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_21: "f32[1, 64, s27, 64]" = -x2_21
        x2_21 = None
        stack_21: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_21, x1_21], dim=-1)
        neg_21 = x1_21 = None
        rot_x_21: "f32[1, 64, s27, 128]" = stack_21.flatten(-2)
        stack_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_77: "f32[1, 64, s27, 128]" = rot_x_21 * sin_13
        rot_x_21 = sin_13 = None
        k_embed_10: "f32[1, 64, s27, 128]" = mul_76 + mul_77
        mul_76 = mul_77 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_32: "f16[1, 64, s27, 128]" = q_embed_10.to(dtype=torch.float16)
        q_embed_10 = None
        key_states_32: "f16[1, 64, s27, 128]" = k_embed_10.to(dtype=torch.float16)
        k_embed_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_10: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_40: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_32,
                key_states_32,
                value_states_21,
                attn_mask=attention_mask_10,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_32 = key_states_32 = value_states_21 = attention_mask_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_44: "f16[1, s27, 64, 128]" = attn_output_40.transpose(1, 2)
        attn_output_40 = None
        attn_output_41: "f16[1, s27, 64, 128]" = transpose_44.contiguous()
        transpose_44 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_10: "f16[1, s27, 8192]" = attn_output_41.reshape(1, s27, -1)
        attn_output_41 = None
        attn_output_42: "f16[1, s27, 8192]" = reshape_10.contiguous()
        reshape_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_43: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_42,
            l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_42 = (
            l_self_modules_model_modules_layers_modules_10_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_74: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_53,
            l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_10: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_74)
        linear_74 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_75: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_53,
            l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_53 = (
            l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_78: "f16[1, s27, 22528]" = silu_10 * linear_75
        silu_10 = linear_75 = None
        down_proj_10: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_78,
            l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_78 = (
            l_self_modules_model_modules_layers_modules_10_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_54: "f16[1, s27, 8192]" = hidden_states_49 + attn_output_43
        hidden_states_49 = attn_output_43 = None
        hidden_states_54: "f16[1, s27, 8192]" = add_54 + down_proj_10
        add_54 = down_proj_10 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_55: "f32[1, s27, 8192]" = hidden_states_54.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_33: "f32[1, s27, 1]" = hidden_states_55.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_23: "f32[1, s27, 8192]" = hidden_states_55 - mean_33
        pow_12: "f32[1, s27, 8192]" = sub_23.pow(2)
        sub_23 = None
        variance_11: "f32[1, s27, 1]" = pow_12.mean(-1, keepdim=True)
        pow_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_24: "f32[1, s27, 8192]" = hidden_states_55 - mean_33
        hidden_states_55 = mean_33 = None
        add_56: "f32[1, s27, 1]" = variance_11 + 1e-05
        variance_11 = None
        rsqrt_11: "f32[1, s27, 1]" = torch.rsqrt(add_56)
        add_56 = None
        hidden_states_56: "f32[1, s27, 8192]" = sub_24 * rsqrt_11
        sub_24 = rsqrt_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_60: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_11_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_11_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_57: "f32[1, s27, 8192]" = to_60 * hidden_states_56
        to_60 = hidden_states_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_58: "f16[1, s27, 8192]" = hidden_states_57.to(torch.float16)
        hidden_states_57 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_77: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_58,
            l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_33: "f16[1, s27, 64, 128]" = linear_77.view((1, s27, -1, 128))
        linear_77 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_78: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_58,
            l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_33: "f16[1, s27, 64, 128]" = linear_78.view((1, s27, -1, 128))
        linear_78 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_79: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_58,
            l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_22: "f16[1, s27, 64, 128]" = linear_79.view((1, s27, -1, 128))
        linear_79 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_34: "f16[1, 64, s27, 128]" = query_states_33.transpose(1, 2)
        query_states_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_34: "f16[1, 64, s27, 128]" = key_states_33.transpose(1, 2)
        key_states_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_23: "f16[1, 64, s27, 128]" = value_states_22.transpose(1, 2)
        value_states_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_11: "f32[1, 64, s27, 128]" = query_states_34.float()
        query_states_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_11: "f32[1, 64, s27, 128]" = key_states_34.float()
        key_states_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_14: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_14: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_81: "f32[1, 64, s27, 128]" = q_11 * cos_14

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_22: "f32[1, 64, s27, 64]" = q_11[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_22: "f32[1, 64, s27, 64]" = q_11[(Ellipsis, slice(1, None, 2))]
        q_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_22: "f32[1, 64, s27, 64]" = -x2_22
        x2_22 = None
        stack_22: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_22, x1_22], dim=-1)
        neg_22 = x1_22 = None
        rot_x_22: "f32[1, 64, s27, 128]" = stack_22.flatten(-2)
        stack_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_82: "f32[1, 64, s27, 128]" = rot_x_22 * sin_14
        rot_x_22 = None
        q_embed_11: "f32[1, 64, s27, 128]" = mul_81 + mul_82
        mul_81 = mul_82 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_83: "f32[1, 64, s27, 128]" = k_11 * cos_14
        cos_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_23: "f32[1, 64, s27, 64]" = k_11[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_23: "f32[1, 64, s27, 64]" = k_11[(Ellipsis, slice(1, None, 2))]
        k_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_23: "f32[1, 64, s27, 64]" = -x2_23
        x2_23 = None
        stack_23: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_23, x1_23], dim=-1)
        neg_23 = x1_23 = None
        rot_x_23: "f32[1, 64, s27, 128]" = stack_23.flatten(-2)
        stack_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_84: "f32[1, 64, s27, 128]" = rot_x_23 * sin_14
        rot_x_23 = sin_14 = None
        k_embed_11: "f32[1, 64, s27, 128]" = mul_83 + mul_84
        mul_83 = mul_84 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_35: "f16[1, 64, s27, 128]" = q_embed_11.to(dtype=torch.float16)
        q_embed_11 = None
        key_states_35: "f16[1, 64, s27, 128]" = k_embed_11.to(dtype=torch.float16)
        k_embed_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_11: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_44: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_35,
                key_states_35,
                value_states_23,
                attn_mask=attention_mask_11,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_35 = key_states_35 = value_states_23 = attention_mask_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_48: "f16[1, s27, 64, 128]" = attn_output_44.transpose(1, 2)
        attn_output_44 = None
        attn_output_45: "f16[1, s27, 64, 128]" = transpose_48.contiguous()
        transpose_48 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_11: "f16[1, s27, 8192]" = attn_output_45.reshape(1, s27, -1)
        attn_output_45 = None
        attn_output_46: "f16[1, s27, 8192]" = reshape_11.contiguous()
        reshape_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_47: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_46,
            l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_46 = (
            l_self_modules_model_modules_layers_modules_11_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_81: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_58,
            l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_11: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_81)
        linear_81 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_82: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_58,
            l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_58 = (
            l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_85: "f16[1, s27, 22528]" = silu_11 * linear_82
        silu_11 = linear_82 = None
        down_proj_11: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_85,
            l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_85 = (
            l_self_modules_model_modules_layers_modules_11_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_59: "f16[1, s27, 8192]" = hidden_states_54 + attn_output_47
        hidden_states_54 = attn_output_47 = None
        hidden_states_59: "f16[1, s27, 8192]" = add_59 + down_proj_11
        add_59 = down_proj_11 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_60: "f32[1, s27, 8192]" = hidden_states_59.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_36: "f32[1, s27, 1]" = hidden_states_60.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_25: "f32[1, s27, 8192]" = hidden_states_60 - mean_36
        pow_13: "f32[1, s27, 8192]" = sub_25.pow(2)
        sub_25 = None
        variance_12: "f32[1, s27, 1]" = pow_13.mean(-1, keepdim=True)
        pow_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_26: "f32[1, s27, 8192]" = hidden_states_60 - mean_36
        hidden_states_60 = mean_36 = None
        add_61: "f32[1, s27, 1]" = variance_12 + 1e-05
        variance_12 = None
        rsqrt_12: "f32[1, s27, 1]" = torch.rsqrt(add_61)
        add_61 = None
        hidden_states_61: "f32[1, s27, 8192]" = sub_26 * rsqrt_12
        sub_26 = rsqrt_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_65: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_12_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_12_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_62: "f32[1, s27, 8192]" = to_65 * hidden_states_61
        to_65 = hidden_states_61 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_63: "f16[1, s27, 8192]" = hidden_states_62.to(torch.float16)
        hidden_states_62 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_84: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_63,
            l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_36: "f16[1, s27, 64, 128]" = linear_84.view((1, s27, -1, 128))
        linear_84 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_85: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_63,
            l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_36: "f16[1, s27, 64, 128]" = linear_85.view((1, s27, -1, 128))
        linear_85 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_86: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_63,
            l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_24: "f16[1, s27, 64, 128]" = linear_86.view((1, s27, -1, 128))
        linear_86 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_37: "f16[1, 64, s27, 128]" = query_states_36.transpose(1, 2)
        query_states_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_37: "f16[1, 64, s27, 128]" = key_states_36.transpose(1, 2)
        key_states_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_25: "f16[1, 64, s27, 128]" = value_states_24.transpose(1, 2)
        value_states_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_12: "f32[1, 64, s27, 128]" = query_states_37.float()
        query_states_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_12: "f32[1, 64, s27, 128]" = key_states_37.float()
        key_states_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_15: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_15: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_88: "f32[1, 64, s27, 128]" = q_12 * cos_15

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_24: "f32[1, 64, s27, 64]" = q_12[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_24: "f32[1, 64, s27, 64]" = q_12[(Ellipsis, slice(1, None, 2))]
        q_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_24: "f32[1, 64, s27, 64]" = -x2_24
        x2_24 = None
        stack_24: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_24, x1_24], dim=-1)
        neg_24 = x1_24 = None
        rot_x_24: "f32[1, 64, s27, 128]" = stack_24.flatten(-2)
        stack_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_89: "f32[1, 64, s27, 128]" = rot_x_24 * sin_15
        rot_x_24 = None
        q_embed_12: "f32[1, 64, s27, 128]" = mul_88 + mul_89
        mul_88 = mul_89 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_90: "f32[1, 64, s27, 128]" = k_12 * cos_15
        cos_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_25: "f32[1, 64, s27, 64]" = k_12[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_25: "f32[1, 64, s27, 64]" = k_12[(Ellipsis, slice(1, None, 2))]
        k_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_25: "f32[1, 64, s27, 64]" = -x2_25
        x2_25 = None
        stack_25: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_25, x1_25], dim=-1)
        neg_25 = x1_25 = None
        rot_x_25: "f32[1, 64, s27, 128]" = stack_25.flatten(-2)
        stack_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_91: "f32[1, 64, s27, 128]" = rot_x_25 * sin_15
        rot_x_25 = sin_15 = None
        k_embed_12: "f32[1, 64, s27, 128]" = mul_90 + mul_91
        mul_90 = mul_91 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_38: "f16[1, 64, s27, 128]" = q_embed_12.to(dtype=torch.float16)
        q_embed_12 = None
        key_states_38: "f16[1, 64, s27, 128]" = k_embed_12.to(dtype=torch.float16)
        k_embed_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_12: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_48: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_38,
                key_states_38,
                value_states_25,
                attn_mask=attention_mask_12,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_38 = key_states_38 = value_states_25 = attention_mask_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_52: "f16[1, s27, 64, 128]" = attn_output_48.transpose(1, 2)
        attn_output_48 = None
        attn_output_49: "f16[1, s27, 64, 128]" = transpose_52.contiguous()
        transpose_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_12: "f16[1, s27, 8192]" = attn_output_49.reshape(1, s27, -1)
        attn_output_49 = None
        attn_output_50: "f16[1, s27, 8192]" = reshape_12.contiguous()
        reshape_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_51: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_50,
            l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_50 = (
            l_self_modules_model_modules_layers_modules_12_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_88: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_63,
            l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_12: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_88)
        linear_88 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_89: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_63,
            l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_63 = (
            l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_92: "f16[1, s27, 22528]" = silu_12 * linear_89
        silu_12 = linear_89 = None
        down_proj_12: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_92,
            l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_92 = (
            l_self_modules_model_modules_layers_modules_12_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_64: "f16[1, s27, 8192]" = hidden_states_59 + attn_output_51
        hidden_states_59 = attn_output_51 = None
        hidden_states_64: "f16[1, s27, 8192]" = add_64 + down_proj_12
        add_64 = down_proj_12 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_65: "f32[1, s27, 8192]" = hidden_states_64.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_39: "f32[1, s27, 1]" = hidden_states_65.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_27: "f32[1, s27, 8192]" = hidden_states_65 - mean_39
        pow_14: "f32[1, s27, 8192]" = sub_27.pow(2)
        sub_27 = None
        variance_13: "f32[1, s27, 1]" = pow_14.mean(-1, keepdim=True)
        pow_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_28: "f32[1, s27, 8192]" = hidden_states_65 - mean_39
        hidden_states_65 = mean_39 = None
        add_66: "f32[1, s27, 1]" = variance_13 + 1e-05
        variance_13 = None
        rsqrt_13: "f32[1, s27, 1]" = torch.rsqrt(add_66)
        add_66 = None
        hidden_states_66: "f32[1, s27, 8192]" = sub_28 * rsqrt_13
        sub_28 = rsqrt_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_70: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_13_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_13_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_67: "f32[1, s27, 8192]" = to_70 * hidden_states_66
        to_70 = hidden_states_66 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_68: "f16[1, s27, 8192]" = hidden_states_67.to(torch.float16)
        hidden_states_67 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_91: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_68,
            l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_39: "f16[1, s27, 64, 128]" = linear_91.view((1, s27, -1, 128))
        linear_91 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_92: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_68,
            l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_39: "f16[1, s27, 64, 128]" = linear_92.view((1, s27, -1, 128))
        linear_92 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_93: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_68,
            l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_26: "f16[1, s27, 64, 128]" = linear_93.view((1, s27, -1, 128))
        linear_93 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_40: "f16[1, 64, s27, 128]" = query_states_39.transpose(1, 2)
        query_states_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_40: "f16[1, 64, s27, 128]" = key_states_39.transpose(1, 2)
        key_states_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_27: "f16[1, 64, s27, 128]" = value_states_26.transpose(1, 2)
        value_states_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_13: "f32[1, 64, s27, 128]" = query_states_40.float()
        query_states_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_13: "f32[1, 64, s27, 128]" = key_states_40.float()
        key_states_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_16: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_16: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_95: "f32[1, 64, s27, 128]" = q_13 * cos_16

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_26: "f32[1, 64, s27, 64]" = q_13[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_26: "f32[1, 64, s27, 64]" = q_13[(Ellipsis, slice(1, None, 2))]
        q_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_26: "f32[1, 64, s27, 64]" = -x2_26
        x2_26 = None
        stack_26: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_26, x1_26], dim=-1)
        neg_26 = x1_26 = None
        rot_x_26: "f32[1, 64, s27, 128]" = stack_26.flatten(-2)
        stack_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_96: "f32[1, 64, s27, 128]" = rot_x_26 * sin_16
        rot_x_26 = None
        q_embed_13: "f32[1, 64, s27, 128]" = mul_95 + mul_96
        mul_95 = mul_96 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_97: "f32[1, 64, s27, 128]" = k_13 * cos_16
        cos_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_27: "f32[1, 64, s27, 64]" = k_13[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_27: "f32[1, 64, s27, 64]" = k_13[(Ellipsis, slice(1, None, 2))]
        k_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_27: "f32[1, 64, s27, 64]" = -x2_27
        x2_27 = None
        stack_27: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_27, x1_27], dim=-1)
        neg_27 = x1_27 = None
        rot_x_27: "f32[1, 64, s27, 128]" = stack_27.flatten(-2)
        stack_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_98: "f32[1, 64, s27, 128]" = rot_x_27 * sin_16
        rot_x_27 = sin_16 = None
        k_embed_13: "f32[1, 64, s27, 128]" = mul_97 + mul_98
        mul_97 = mul_98 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_41: "f16[1, 64, s27, 128]" = q_embed_13.to(dtype=torch.float16)
        q_embed_13 = None
        key_states_41: "f16[1, 64, s27, 128]" = k_embed_13.to(dtype=torch.float16)
        k_embed_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_13: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_52: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_41,
                key_states_41,
                value_states_27,
                attn_mask=attention_mask_13,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_41 = key_states_41 = value_states_27 = attention_mask_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_56: "f16[1, s27, 64, 128]" = attn_output_52.transpose(1, 2)
        attn_output_52 = None
        attn_output_53: "f16[1, s27, 64, 128]" = transpose_56.contiguous()
        transpose_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_13: "f16[1, s27, 8192]" = attn_output_53.reshape(1, s27, -1)
        attn_output_53 = None
        attn_output_54: "f16[1, s27, 8192]" = reshape_13.contiguous()
        reshape_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_55: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_54,
            l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_54 = (
            l_self_modules_model_modules_layers_modules_13_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_95: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_68,
            l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_13: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_95)
        linear_95 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_96: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_68,
            l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_68 = (
            l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_99: "f16[1, s27, 22528]" = silu_13 * linear_96
        silu_13 = linear_96 = None
        down_proj_13: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_99,
            l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_99 = (
            l_self_modules_model_modules_layers_modules_13_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_69: "f16[1, s27, 8192]" = hidden_states_64 + attn_output_55
        hidden_states_64 = attn_output_55 = None
        hidden_states_69: "f16[1, s27, 8192]" = add_69 + down_proj_13
        add_69 = down_proj_13 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_70: "f32[1, s27, 8192]" = hidden_states_69.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_42: "f32[1, s27, 1]" = hidden_states_70.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_29: "f32[1, s27, 8192]" = hidden_states_70 - mean_42
        pow_15: "f32[1, s27, 8192]" = sub_29.pow(2)
        sub_29 = None
        variance_14: "f32[1, s27, 1]" = pow_15.mean(-1, keepdim=True)
        pow_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_30: "f32[1, s27, 8192]" = hidden_states_70 - mean_42
        hidden_states_70 = mean_42 = None
        add_71: "f32[1, s27, 1]" = variance_14 + 1e-05
        variance_14 = None
        rsqrt_14: "f32[1, s27, 1]" = torch.rsqrt(add_71)
        add_71 = None
        hidden_states_71: "f32[1, s27, 8192]" = sub_30 * rsqrt_14
        sub_30 = rsqrt_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_75: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_14_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_14_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_72: "f32[1, s27, 8192]" = to_75 * hidden_states_71
        to_75 = hidden_states_71 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_73: "f16[1, s27, 8192]" = hidden_states_72.to(torch.float16)
        hidden_states_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_98: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_73,
            l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_42: "f16[1, s27, 64, 128]" = linear_98.view((1, s27, -1, 128))
        linear_98 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_99: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_73,
            l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_42: "f16[1, s27, 64, 128]" = linear_99.view((1, s27, -1, 128))
        linear_99 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_100: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_73,
            l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_28: "f16[1, s27, 64, 128]" = linear_100.view((1, s27, -1, 128))
        linear_100 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_43: "f16[1, 64, s27, 128]" = query_states_42.transpose(1, 2)
        query_states_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_43: "f16[1, 64, s27, 128]" = key_states_42.transpose(1, 2)
        key_states_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_29: "f16[1, 64, s27, 128]" = value_states_28.transpose(1, 2)
        value_states_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_14: "f32[1, 64, s27, 128]" = query_states_43.float()
        query_states_43 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_14: "f32[1, 64, s27, 128]" = key_states_43.float()
        key_states_43 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_17: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_17: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_102: "f32[1, 64, s27, 128]" = q_14 * cos_17

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_28: "f32[1, 64, s27, 64]" = q_14[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_28: "f32[1, 64, s27, 64]" = q_14[(Ellipsis, slice(1, None, 2))]
        q_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_28: "f32[1, 64, s27, 64]" = -x2_28
        x2_28 = None
        stack_28: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_28, x1_28], dim=-1)
        neg_28 = x1_28 = None
        rot_x_28: "f32[1, 64, s27, 128]" = stack_28.flatten(-2)
        stack_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_103: "f32[1, 64, s27, 128]" = rot_x_28 * sin_17
        rot_x_28 = None
        q_embed_14: "f32[1, 64, s27, 128]" = mul_102 + mul_103
        mul_102 = mul_103 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_104: "f32[1, 64, s27, 128]" = k_14 * cos_17
        cos_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_29: "f32[1, 64, s27, 64]" = k_14[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_29: "f32[1, 64, s27, 64]" = k_14[(Ellipsis, slice(1, None, 2))]
        k_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_29: "f32[1, 64, s27, 64]" = -x2_29
        x2_29 = None
        stack_29: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_29, x1_29], dim=-1)
        neg_29 = x1_29 = None
        rot_x_29: "f32[1, 64, s27, 128]" = stack_29.flatten(-2)
        stack_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_105: "f32[1, 64, s27, 128]" = rot_x_29 * sin_17
        rot_x_29 = sin_17 = None
        k_embed_14: "f32[1, 64, s27, 128]" = mul_104 + mul_105
        mul_104 = mul_105 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_44: "f16[1, 64, s27, 128]" = q_embed_14.to(dtype=torch.float16)
        q_embed_14 = None
        key_states_44: "f16[1, 64, s27, 128]" = k_embed_14.to(dtype=torch.float16)
        k_embed_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_14: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_56: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_44,
                key_states_44,
                value_states_29,
                attn_mask=attention_mask_14,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_44 = key_states_44 = value_states_29 = attention_mask_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_60: "f16[1, s27, 64, 128]" = attn_output_56.transpose(1, 2)
        attn_output_56 = None
        attn_output_57: "f16[1, s27, 64, 128]" = transpose_60.contiguous()
        transpose_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_14: "f16[1, s27, 8192]" = attn_output_57.reshape(1, s27, -1)
        attn_output_57 = None
        attn_output_58: "f16[1, s27, 8192]" = reshape_14.contiguous()
        reshape_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_59: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_58,
            l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_58 = (
            l_self_modules_model_modules_layers_modules_14_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_102: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_73,
            l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_14: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_102)
        linear_102 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_103: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_73,
            l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_73 = (
            l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_106: "f16[1, s27, 22528]" = silu_14 * linear_103
        silu_14 = linear_103 = None
        down_proj_14: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_106,
            l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_106 = (
            l_self_modules_model_modules_layers_modules_14_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_74: "f16[1, s27, 8192]" = hidden_states_69 + attn_output_59
        hidden_states_69 = attn_output_59 = None
        hidden_states_74: "f16[1, s27, 8192]" = add_74 + down_proj_14
        add_74 = down_proj_14 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_75: "f32[1, s27, 8192]" = hidden_states_74.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_45: "f32[1, s27, 1]" = hidden_states_75.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_31: "f32[1, s27, 8192]" = hidden_states_75 - mean_45
        pow_16: "f32[1, s27, 8192]" = sub_31.pow(2)
        sub_31 = None
        variance_15: "f32[1, s27, 1]" = pow_16.mean(-1, keepdim=True)
        pow_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_32: "f32[1, s27, 8192]" = hidden_states_75 - mean_45
        hidden_states_75 = mean_45 = None
        add_76: "f32[1, s27, 1]" = variance_15 + 1e-05
        variance_15 = None
        rsqrt_15: "f32[1, s27, 1]" = torch.rsqrt(add_76)
        add_76 = None
        hidden_states_76: "f32[1, s27, 8192]" = sub_32 * rsqrt_15
        sub_32 = rsqrt_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_80: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_15_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_15_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_77: "f32[1, s27, 8192]" = to_80 * hidden_states_76
        to_80 = hidden_states_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_78: "f16[1, s27, 8192]" = hidden_states_77.to(torch.float16)
        hidden_states_77 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_105: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_78,
            l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_45: "f16[1, s27, 64, 128]" = linear_105.view((1, s27, -1, 128))
        linear_105 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_106: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_78,
            l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_45: "f16[1, s27, 64, 128]" = linear_106.view((1, s27, -1, 128))
        linear_106 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_107: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_78,
            l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_30: "f16[1, s27, 64, 128]" = linear_107.view((1, s27, -1, 128))
        linear_107 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_46: "f16[1, 64, s27, 128]" = query_states_45.transpose(1, 2)
        query_states_45 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_46: "f16[1, 64, s27, 128]" = key_states_45.transpose(1, 2)
        key_states_45 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_31: "f16[1, 64, s27, 128]" = value_states_30.transpose(1, 2)
        value_states_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_15: "f32[1, 64, s27, 128]" = query_states_46.float()
        query_states_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_15: "f32[1, 64, s27, 128]" = key_states_46.float()
        key_states_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_18: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_18: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_109: "f32[1, 64, s27, 128]" = q_15 * cos_18

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_30: "f32[1, 64, s27, 64]" = q_15[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_30: "f32[1, 64, s27, 64]" = q_15[(Ellipsis, slice(1, None, 2))]
        q_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_30: "f32[1, 64, s27, 64]" = -x2_30
        x2_30 = None
        stack_30: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_30, x1_30], dim=-1)
        neg_30 = x1_30 = None
        rot_x_30: "f32[1, 64, s27, 128]" = stack_30.flatten(-2)
        stack_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_110: "f32[1, 64, s27, 128]" = rot_x_30 * sin_18
        rot_x_30 = None
        q_embed_15: "f32[1, 64, s27, 128]" = mul_109 + mul_110
        mul_109 = mul_110 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_111: "f32[1, 64, s27, 128]" = k_15 * cos_18
        cos_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_31: "f32[1, 64, s27, 64]" = k_15[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_31: "f32[1, 64, s27, 64]" = k_15[(Ellipsis, slice(1, None, 2))]
        k_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_31: "f32[1, 64, s27, 64]" = -x2_31
        x2_31 = None
        stack_31: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_31, x1_31], dim=-1)
        neg_31 = x1_31 = None
        rot_x_31: "f32[1, 64, s27, 128]" = stack_31.flatten(-2)
        stack_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_112: "f32[1, 64, s27, 128]" = rot_x_31 * sin_18
        rot_x_31 = sin_18 = None
        k_embed_15: "f32[1, 64, s27, 128]" = mul_111 + mul_112
        mul_111 = mul_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_47: "f16[1, 64, s27, 128]" = q_embed_15.to(dtype=torch.float16)
        q_embed_15 = None
        key_states_47: "f16[1, 64, s27, 128]" = k_embed_15.to(dtype=torch.float16)
        k_embed_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_15: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_60: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_47,
                key_states_47,
                value_states_31,
                attn_mask=attention_mask_15,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_47 = key_states_47 = value_states_31 = attention_mask_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_64: "f16[1, s27, 64, 128]" = attn_output_60.transpose(1, 2)
        attn_output_60 = None
        attn_output_61: "f16[1, s27, 64, 128]" = transpose_64.contiguous()
        transpose_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_15: "f16[1, s27, 8192]" = attn_output_61.reshape(1, s27, -1)
        attn_output_61 = None
        attn_output_62: "f16[1, s27, 8192]" = reshape_15.contiguous()
        reshape_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_63: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_62,
            l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_62 = (
            l_self_modules_model_modules_layers_modules_15_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_109: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_78,
            l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_15: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_109)
        linear_109 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_110: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_78,
            l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_78 = (
            l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_113: "f16[1, s27, 22528]" = silu_15 * linear_110
        silu_15 = linear_110 = None
        down_proj_15: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_113,
            l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_113 = (
            l_self_modules_model_modules_layers_modules_15_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_79: "f16[1, s27, 8192]" = hidden_states_74 + attn_output_63
        hidden_states_74 = attn_output_63 = None
        hidden_states_79: "f16[1, s27, 8192]" = add_79 + down_proj_15
        add_79 = down_proj_15 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_80: "f32[1, s27, 8192]" = hidden_states_79.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_48: "f32[1, s27, 1]" = hidden_states_80.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_33: "f32[1, s27, 8192]" = hidden_states_80 - mean_48
        pow_17: "f32[1, s27, 8192]" = sub_33.pow(2)
        sub_33 = None
        variance_16: "f32[1, s27, 1]" = pow_17.mean(-1, keepdim=True)
        pow_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_34: "f32[1, s27, 8192]" = hidden_states_80 - mean_48
        hidden_states_80 = mean_48 = None
        add_81: "f32[1, s27, 1]" = variance_16 + 1e-05
        variance_16 = None
        rsqrt_16: "f32[1, s27, 1]" = torch.rsqrt(add_81)
        add_81 = None
        hidden_states_81: "f32[1, s27, 8192]" = sub_34 * rsqrt_16
        sub_34 = rsqrt_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_85: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_16_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_16_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_82: "f32[1, s27, 8192]" = to_85 * hidden_states_81
        to_85 = hidden_states_81 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_83: "f16[1, s27, 8192]" = hidden_states_82.to(torch.float16)
        hidden_states_82 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_112: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_83,
            l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_48: "f16[1, s27, 64, 128]" = linear_112.view((1, s27, -1, 128))
        linear_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_113: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_83,
            l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_48: "f16[1, s27, 64, 128]" = linear_113.view((1, s27, -1, 128))
        linear_113 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_114: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_83,
            l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_32: "f16[1, s27, 64, 128]" = linear_114.view((1, s27, -1, 128))
        linear_114 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_49: "f16[1, 64, s27, 128]" = query_states_48.transpose(1, 2)
        query_states_48 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_49: "f16[1, 64, s27, 128]" = key_states_48.transpose(1, 2)
        key_states_48 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_33: "f16[1, 64, s27, 128]" = value_states_32.transpose(1, 2)
        value_states_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_16: "f32[1, 64, s27, 128]" = query_states_49.float()
        query_states_49 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_16: "f32[1, 64, s27, 128]" = key_states_49.float()
        key_states_49 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_19: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_19: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_116: "f32[1, 64, s27, 128]" = q_16 * cos_19

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_32: "f32[1, 64, s27, 64]" = q_16[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_32: "f32[1, 64, s27, 64]" = q_16[(Ellipsis, slice(1, None, 2))]
        q_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_32: "f32[1, 64, s27, 64]" = -x2_32
        x2_32 = None
        stack_32: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_32, x1_32], dim=-1)
        neg_32 = x1_32 = None
        rot_x_32: "f32[1, 64, s27, 128]" = stack_32.flatten(-2)
        stack_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_117: "f32[1, 64, s27, 128]" = rot_x_32 * sin_19
        rot_x_32 = None
        q_embed_16: "f32[1, 64, s27, 128]" = mul_116 + mul_117
        mul_116 = mul_117 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_118: "f32[1, 64, s27, 128]" = k_16 * cos_19
        cos_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_33: "f32[1, 64, s27, 64]" = k_16[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_33: "f32[1, 64, s27, 64]" = k_16[(Ellipsis, slice(1, None, 2))]
        k_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_33: "f32[1, 64, s27, 64]" = -x2_33
        x2_33 = None
        stack_33: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_33, x1_33], dim=-1)
        neg_33 = x1_33 = None
        rot_x_33: "f32[1, 64, s27, 128]" = stack_33.flatten(-2)
        stack_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_119: "f32[1, 64, s27, 128]" = rot_x_33 * sin_19
        rot_x_33 = sin_19 = None
        k_embed_16: "f32[1, 64, s27, 128]" = mul_118 + mul_119
        mul_118 = mul_119 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_50: "f16[1, 64, s27, 128]" = q_embed_16.to(dtype=torch.float16)
        q_embed_16 = None
        key_states_50: "f16[1, 64, s27, 128]" = k_embed_16.to(dtype=torch.float16)
        k_embed_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_16: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_64: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_50,
                key_states_50,
                value_states_33,
                attn_mask=attention_mask_16,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_50 = key_states_50 = value_states_33 = attention_mask_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_68: "f16[1, s27, 64, 128]" = attn_output_64.transpose(1, 2)
        attn_output_64 = None
        attn_output_65: "f16[1, s27, 64, 128]" = transpose_68.contiguous()
        transpose_68 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_16: "f16[1, s27, 8192]" = attn_output_65.reshape(1, s27, -1)
        attn_output_65 = None
        attn_output_66: "f16[1, s27, 8192]" = reshape_16.contiguous()
        reshape_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_67: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_66,
            l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_66 = (
            l_self_modules_model_modules_layers_modules_16_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_116: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_83,
            l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_16: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_116)
        linear_116 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_117: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_83,
            l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_83 = (
            l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_120: "f16[1, s27, 22528]" = silu_16 * linear_117
        silu_16 = linear_117 = None
        down_proj_16: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_120,
            l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_120 = (
            l_self_modules_model_modules_layers_modules_16_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_84: "f16[1, s27, 8192]" = hidden_states_79 + attn_output_67
        hidden_states_79 = attn_output_67 = None
        hidden_states_84: "f16[1, s27, 8192]" = add_84 + down_proj_16
        add_84 = down_proj_16 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_85: "f32[1, s27, 8192]" = hidden_states_84.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_51: "f32[1, s27, 1]" = hidden_states_85.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_35: "f32[1, s27, 8192]" = hidden_states_85 - mean_51
        pow_18: "f32[1, s27, 8192]" = sub_35.pow(2)
        sub_35 = None
        variance_17: "f32[1, s27, 1]" = pow_18.mean(-1, keepdim=True)
        pow_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_36: "f32[1, s27, 8192]" = hidden_states_85 - mean_51
        hidden_states_85 = mean_51 = None
        add_86: "f32[1, s27, 1]" = variance_17 + 1e-05
        variance_17 = None
        rsqrt_17: "f32[1, s27, 1]" = torch.rsqrt(add_86)
        add_86 = None
        hidden_states_86: "f32[1, s27, 8192]" = sub_36 * rsqrt_17
        sub_36 = rsqrt_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_90: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_17_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_17_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_87: "f32[1, s27, 8192]" = to_90 * hidden_states_86
        to_90 = hidden_states_86 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_88: "f16[1, s27, 8192]" = hidden_states_87.to(torch.float16)
        hidden_states_87 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_119: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_88,
            l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_51: "f16[1, s27, 64, 128]" = linear_119.view((1, s27, -1, 128))
        linear_119 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_120: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_88,
            l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_51: "f16[1, s27, 64, 128]" = linear_120.view((1, s27, -1, 128))
        linear_120 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_121: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_88,
            l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_34: "f16[1, s27, 64, 128]" = linear_121.view((1, s27, -1, 128))
        linear_121 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_52: "f16[1, 64, s27, 128]" = query_states_51.transpose(1, 2)
        query_states_51 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_52: "f16[1, 64, s27, 128]" = key_states_51.transpose(1, 2)
        key_states_51 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_35: "f16[1, 64, s27, 128]" = value_states_34.transpose(1, 2)
        value_states_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_17: "f32[1, 64, s27, 128]" = query_states_52.float()
        query_states_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_17: "f32[1, 64, s27, 128]" = key_states_52.float()
        key_states_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_20: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_20: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_123: "f32[1, 64, s27, 128]" = q_17 * cos_20

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_34: "f32[1, 64, s27, 64]" = q_17[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_34: "f32[1, 64, s27, 64]" = q_17[(Ellipsis, slice(1, None, 2))]
        q_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_34: "f32[1, 64, s27, 64]" = -x2_34
        x2_34 = None
        stack_34: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_34, x1_34], dim=-1)
        neg_34 = x1_34 = None
        rot_x_34: "f32[1, 64, s27, 128]" = stack_34.flatten(-2)
        stack_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_124: "f32[1, 64, s27, 128]" = rot_x_34 * sin_20
        rot_x_34 = None
        q_embed_17: "f32[1, 64, s27, 128]" = mul_123 + mul_124
        mul_123 = mul_124 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_125: "f32[1, 64, s27, 128]" = k_17 * cos_20
        cos_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_35: "f32[1, 64, s27, 64]" = k_17[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_35: "f32[1, 64, s27, 64]" = k_17[(Ellipsis, slice(1, None, 2))]
        k_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_35: "f32[1, 64, s27, 64]" = -x2_35
        x2_35 = None
        stack_35: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_35, x1_35], dim=-1)
        neg_35 = x1_35 = None
        rot_x_35: "f32[1, 64, s27, 128]" = stack_35.flatten(-2)
        stack_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_126: "f32[1, 64, s27, 128]" = rot_x_35 * sin_20
        rot_x_35 = sin_20 = None
        k_embed_17: "f32[1, 64, s27, 128]" = mul_125 + mul_126
        mul_125 = mul_126 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_53: "f16[1, 64, s27, 128]" = q_embed_17.to(dtype=torch.float16)
        q_embed_17 = None
        key_states_53: "f16[1, 64, s27, 128]" = k_embed_17.to(dtype=torch.float16)
        k_embed_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_17: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_68: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_53,
                key_states_53,
                value_states_35,
                attn_mask=attention_mask_17,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_53 = key_states_53 = value_states_35 = attention_mask_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_72: "f16[1, s27, 64, 128]" = attn_output_68.transpose(1, 2)
        attn_output_68 = None
        attn_output_69: "f16[1, s27, 64, 128]" = transpose_72.contiguous()
        transpose_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_17: "f16[1, s27, 8192]" = attn_output_69.reshape(1, s27, -1)
        attn_output_69 = None
        attn_output_70: "f16[1, s27, 8192]" = reshape_17.contiguous()
        reshape_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_71: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_70,
            l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_70 = (
            l_self_modules_model_modules_layers_modules_17_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_123: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_88,
            l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_17: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_123)
        linear_123 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_124: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_88,
            l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_88 = (
            l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_127: "f16[1, s27, 22528]" = silu_17 * linear_124
        silu_17 = linear_124 = None
        down_proj_17: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_127,
            l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_127 = (
            l_self_modules_model_modules_layers_modules_17_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_89: "f16[1, s27, 8192]" = hidden_states_84 + attn_output_71
        hidden_states_84 = attn_output_71 = None
        hidden_states_89: "f16[1, s27, 8192]" = add_89 + down_proj_17
        add_89 = down_proj_17 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_90: "f32[1, s27, 8192]" = hidden_states_89.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_54: "f32[1, s27, 1]" = hidden_states_90.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_37: "f32[1, s27, 8192]" = hidden_states_90 - mean_54
        pow_19: "f32[1, s27, 8192]" = sub_37.pow(2)
        sub_37 = None
        variance_18: "f32[1, s27, 1]" = pow_19.mean(-1, keepdim=True)
        pow_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_38: "f32[1, s27, 8192]" = hidden_states_90 - mean_54
        hidden_states_90 = mean_54 = None
        add_91: "f32[1, s27, 1]" = variance_18 + 1e-05
        variance_18 = None
        rsqrt_18: "f32[1, s27, 1]" = torch.rsqrt(add_91)
        add_91 = None
        hidden_states_91: "f32[1, s27, 8192]" = sub_38 * rsqrt_18
        sub_38 = rsqrt_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_95: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_18_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_18_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_92: "f32[1, s27, 8192]" = to_95 * hidden_states_91
        to_95 = hidden_states_91 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_93: "f16[1, s27, 8192]" = hidden_states_92.to(torch.float16)
        hidden_states_92 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_126: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_93,
            l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_54: "f16[1, s27, 64, 128]" = linear_126.view((1, s27, -1, 128))
        linear_126 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_127: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_93,
            l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_54: "f16[1, s27, 64, 128]" = linear_127.view((1, s27, -1, 128))
        linear_127 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_128: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_93,
            l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_36: "f16[1, s27, 64, 128]" = linear_128.view((1, s27, -1, 128))
        linear_128 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_55: "f16[1, 64, s27, 128]" = query_states_54.transpose(1, 2)
        query_states_54 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_55: "f16[1, 64, s27, 128]" = key_states_54.transpose(1, 2)
        key_states_54 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_37: "f16[1, 64, s27, 128]" = value_states_36.transpose(1, 2)
        value_states_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_18: "f32[1, 64, s27, 128]" = query_states_55.float()
        query_states_55 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_18: "f32[1, 64, s27, 128]" = key_states_55.float()
        key_states_55 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_21: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_21: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_130: "f32[1, 64, s27, 128]" = q_18 * cos_21

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_36: "f32[1, 64, s27, 64]" = q_18[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_36: "f32[1, 64, s27, 64]" = q_18[(Ellipsis, slice(1, None, 2))]
        q_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_36: "f32[1, 64, s27, 64]" = -x2_36
        x2_36 = None
        stack_36: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_36, x1_36], dim=-1)
        neg_36 = x1_36 = None
        rot_x_36: "f32[1, 64, s27, 128]" = stack_36.flatten(-2)
        stack_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_131: "f32[1, 64, s27, 128]" = rot_x_36 * sin_21
        rot_x_36 = None
        q_embed_18: "f32[1, 64, s27, 128]" = mul_130 + mul_131
        mul_130 = mul_131 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_132: "f32[1, 64, s27, 128]" = k_18 * cos_21
        cos_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_37: "f32[1, 64, s27, 64]" = k_18[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_37: "f32[1, 64, s27, 64]" = k_18[(Ellipsis, slice(1, None, 2))]
        k_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_37: "f32[1, 64, s27, 64]" = -x2_37
        x2_37 = None
        stack_37: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_37, x1_37], dim=-1)
        neg_37 = x1_37 = None
        rot_x_37: "f32[1, 64, s27, 128]" = stack_37.flatten(-2)
        stack_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_133: "f32[1, 64, s27, 128]" = rot_x_37 * sin_21
        rot_x_37 = sin_21 = None
        k_embed_18: "f32[1, 64, s27, 128]" = mul_132 + mul_133
        mul_132 = mul_133 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_56: "f16[1, 64, s27, 128]" = q_embed_18.to(dtype=torch.float16)
        q_embed_18 = None
        key_states_56: "f16[1, 64, s27, 128]" = k_embed_18.to(dtype=torch.float16)
        k_embed_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_18: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_72: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_56,
                key_states_56,
                value_states_37,
                attn_mask=attention_mask_18,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_56 = key_states_56 = value_states_37 = attention_mask_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_76: "f16[1, s27, 64, 128]" = attn_output_72.transpose(1, 2)
        attn_output_72 = None
        attn_output_73: "f16[1, s27, 64, 128]" = transpose_76.contiguous()
        transpose_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_18: "f16[1, s27, 8192]" = attn_output_73.reshape(1, s27, -1)
        attn_output_73 = None
        attn_output_74: "f16[1, s27, 8192]" = reshape_18.contiguous()
        reshape_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_75: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_74,
            l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_74 = (
            l_self_modules_model_modules_layers_modules_18_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_130: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_93,
            l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_18: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_130)
        linear_130 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_131: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_93,
            l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_93 = (
            l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_134: "f16[1, s27, 22528]" = silu_18 * linear_131
        silu_18 = linear_131 = None
        down_proj_18: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_134,
            l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_134 = (
            l_self_modules_model_modules_layers_modules_18_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_94: "f16[1, s27, 8192]" = hidden_states_89 + attn_output_75
        hidden_states_89 = attn_output_75 = None
        hidden_states_94: "f16[1, s27, 8192]" = add_94 + down_proj_18
        add_94 = down_proj_18 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_95: "f32[1, s27, 8192]" = hidden_states_94.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_57: "f32[1, s27, 1]" = hidden_states_95.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_39: "f32[1, s27, 8192]" = hidden_states_95 - mean_57
        pow_20: "f32[1, s27, 8192]" = sub_39.pow(2)
        sub_39 = None
        variance_19: "f32[1, s27, 1]" = pow_20.mean(-1, keepdim=True)
        pow_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_40: "f32[1, s27, 8192]" = hidden_states_95 - mean_57
        hidden_states_95 = mean_57 = None
        add_96: "f32[1, s27, 1]" = variance_19 + 1e-05
        variance_19 = None
        rsqrt_19: "f32[1, s27, 1]" = torch.rsqrt(add_96)
        add_96 = None
        hidden_states_96: "f32[1, s27, 8192]" = sub_40 * rsqrt_19
        sub_40 = rsqrt_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_100: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_19_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_19_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_97: "f32[1, s27, 8192]" = to_100 * hidden_states_96
        to_100 = hidden_states_96 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_98: "f16[1, s27, 8192]" = hidden_states_97.to(torch.float16)
        hidden_states_97 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_133: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_98,
            l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_57: "f16[1, s27, 64, 128]" = linear_133.view((1, s27, -1, 128))
        linear_133 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_134: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_98,
            l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_57: "f16[1, s27, 64, 128]" = linear_134.view((1, s27, -1, 128))
        linear_134 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_135: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_98,
            l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_38: "f16[1, s27, 64, 128]" = linear_135.view((1, s27, -1, 128))
        linear_135 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_58: "f16[1, 64, s27, 128]" = query_states_57.transpose(1, 2)
        query_states_57 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_58: "f16[1, 64, s27, 128]" = key_states_57.transpose(1, 2)
        key_states_57 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_39: "f16[1, 64, s27, 128]" = value_states_38.transpose(1, 2)
        value_states_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_19: "f32[1, 64, s27, 128]" = query_states_58.float()
        query_states_58 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_19: "f32[1, 64, s27, 128]" = key_states_58.float()
        key_states_58 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_22: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_22: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_137: "f32[1, 64, s27, 128]" = q_19 * cos_22

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_38: "f32[1, 64, s27, 64]" = q_19[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_38: "f32[1, 64, s27, 64]" = q_19[(Ellipsis, slice(1, None, 2))]
        q_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_38: "f32[1, 64, s27, 64]" = -x2_38
        x2_38 = None
        stack_38: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_38, x1_38], dim=-1)
        neg_38 = x1_38 = None
        rot_x_38: "f32[1, 64, s27, 128]" = stack_38.flatten(-2)
        stack_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_138: "f32[1, 64, s27, 128]" = rot_x_38 * sin_22
        rot_x_38 = None
        q_embed_19: "f32[1, 64, s27, 128]" = mul_137 + mul_138
        mul_137 = mul_138 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_139: "f32[1, 64, s27, 128]" = k_19 * cos_22
        cos_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_39: "f32[1, 64, s27, 64]" = k_19[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_39: "f32[1, 64, s27, 64]" = k_19[(Ellipsis, slice(1, None, 2))]
        k_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_39: "f32[1, 64, s27, 64]" = -x2_39
        x2_39 = None
        stack_39: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_39, x1_39], dim=-1)
        neg_39 = x1_39 = None
        rot_x_39: "f32[1, 64, s27, 128]" = stack_39.flatten(-2)
        stack_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_140: "f32[1, 64, s27, 128]" = rot_x_39 * sin_22
        rot_x_39 = sin_22 = None
        k_embed_19: "f32[1, 64, s27, 128]" = mul_139 + mul_140
        mul_139 = mul_140 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_59: "f16[1, 64, s27, 128]" = q_embed_19.to(dtype=torch.float16)
        q_embed_19 = None
        key_states_59: "f16[1, 64, s27, 128]" = k_embed_19.to(dtype=torch.float16)
        k_embed_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_19: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_76: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_59,
                key_states_59,
                value_states_39,
                attn_mask=attention_mask_19,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_59 = key_states_59 = value_states_39 = attention_mask_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_80: "f16[1, s27, 64, 128]" = attn_output_76.transpose(1, 2)
        attn_output_76 = None
        attn_output_77: "f16[1, s27, 64, 128]" = transpose_80.contiguous()
        transpose_80 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_19: "f16[1, s27, 8192]" = attn_output_77.reshape(1, s27, -1)
        attn_output_77 = None
        attn_output_78: "f16[1, s27, 8192]" = reshape_19.contiguous()
        reshape_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_79: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_78,
            l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_78 = (
            l_self_modules_model_modules_layers_modules_19_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_137: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_98,
            l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_19: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_137)
        linear_137 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_138: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_98,
            l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_98 = (
            l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_141: "f16[1, s27, 22528]" = silu_19 * linear_138
        silu_19 = linear_138 = None
        down_proj_19: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_141,
            l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_141 = (
            l_self_modules_model_modules_layers_modules_19_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_99: "f16[1, s27, 8192]" = hidden_states_94 + attn_output_79
        hidden_states_94 = attn_output_79 = None
        hidden_states_99: "f16[1, s27, 8192]" = add_99 + down_proj_19
        add_99 = down_proj_19 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_100: "f32[1, s27, 8192]" = hidden_states_99.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_60: "f32[1, s27, 1]" = hidden_states_100.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_41: "f32[1, s27, 8192]" = hidden_states_100 - mean_60
        pow_21: "f32[1, s27, 8192]" = sub_41.pow(2)
        sub_41 = None
        variance_20: "f32[1, s27, 1]" = pow_21.mean(-1, keepdim=True)
        pow_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_42: "f32[1, s27, 8192]" = hidden_states_100 - mean_60
        hidden_states_100 = mean_60 = None
        add_101: "f32[1, s27, 1]" = variance_20 + 1e-05
        variance_20 = None
        rsqrt_20: "f32[1, s27, 1]" = torch.rsqrt(add_101)
        add_101 = None
        hidden_states_101: "f32[1, s27, 8192]" = sub_42 * rsqrt_20
        sub_42 = rsqrt_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_105: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_20_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_20_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_102: "f32[1, s27, 8192]" = to_105 * hidden_states_101
        to_105 = hidden_states_101 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_103: "f16[1, s27, 8192]" = hidden_states_102.to(torch.float16)
        hidden_states_102 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_140: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_103,
            l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_60: "f16[1, s27, 64, 128]" = linear_140.view((1, s27, -1, 128))
        linear_140 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_141: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_103,
            l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_60: "f16[1, s27, 64, 128]" = linear_141.view((1, s27, -1, 128))
        linear_141 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_142: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_103,
            l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_40: "f16[1, s27, 64, 128]" = linear_142.view((1, s27, -1, 128))
        linear_142 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_61: "f16[1, 64, s27, 128]" = query_states_60.transpose(1, 2)
        query_states_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_61: "f16[1, 64, s27, 128]" = key_states_60.transpose(1, 2)
        key_states_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_41: "f16[1, 64, s27, 128]" = value_states_40.transpose(1, 2)
        value_states_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_20: "f32[1, 64, s27, 128]" = query_states_61.float()
        query_states_61 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_20: "f32[1, 64, s27, 128]" = key_states_61.float()
        key_states_61 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_23: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_23: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_144: "f32[1, 64, s27, 128]" = q_20 * cos_23

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_40: "f32[1, 64, s27, 64]" = q_20[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_40: "f32[1, 64, s27, 64]" = q_20[(Ellipsis, slice(1, None, 2))]
        q_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_40: "f32[1, 64, s27, 64]" = -x2_40
        x2_40 = None
        stack_40: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_40, x1_40], dim=-1)
        neg_40 = x1_40 = None
        rot_x_40: "f32[1, 64, s27, 128]" = stack_40.flatten(-2)
        stack_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_145: "f32[1, 64, s27, 128]" = rot_x_40 * sin_23
        rot_x_40 = None
        q_embed_20: "f32[1, 64, s27, 128]" = mul_144 + mul_145
        mul_144 = mul_145 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_146: "f32[1, 64, s27, 128]" = k_20 * cos_23
        cos_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_41: "f32[1, 64, s27, 64]" = k_20[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_41: "f32[1, 64, s27, 64]" = k_20[(Ellipsis, slice(1, None, 2))]
        k_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_41: "f32[1, 64, s27, 64]" = -x2_41
        x2_41 = None
        stack_41: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_41, x1_41], dim=-1)
        neg_41 = x1_41 = None
        rot_x_41: "f32[1, 64, s27, 128]" = stack_41.flatten(-2)
        stack_41 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_147: "f32[1, 64, s27, 128]" = rot_x_41 * sin_23
        rot_x_41 = sin_23 = None
        k_embed_20: "f32[1, 64, s27, 128]" = mul_146 + mul_147
        mul_146 = mul_147 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_62: "f16[1, 64, s27, 128]" = q_embed_20.to(dtype=torch.float16)
        q_embed_20 = None
        key_states_62: "f16[1, 64, s27, 128]" = k_embed_20.to(dtype=torch.float16)
        k_embed_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_20: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_80: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_62,
                key_states_62,
                value_states_41,
                attn_mask=attention_mask_20,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_62 = key_states_62 = value_states_41 = attention_mask_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_84: "f16[1, s27, 64, 128]" = attn_output_80.transpose(1, 2)
        attn_output_80 = None
        attn_output_81: "f16[1, s27, 64, 128]" = transpose_84.contiguous()
        transpose_84 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_20: "f16[1, s27, 8192]" = attn_output_81.reshape(1, s27, -1)
        attn_output_81 = None
        attn_output_82: "f16[1, s27, 8192]" = reshape_20.contiguous()
        reshape_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_83: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_82,
            l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_82 = (
            l_self_modules_model_modules_layers_modules_20_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_144: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_103,
            l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_20: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_144)
        linear_144 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_145: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_103,
            l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_103 = (
            l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_148: "f16[1, s27, 22528]" = silu_20 * linear_145
        silu_20 = linear_145 = None
        down_proj_20: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_148,
            l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_148 = (
            l_self_modules_model_modules_layers_modules_20_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_104: "f16[1, s27, 8192]" = hidden_states_99 + attn_output_83
        hidden_states_99 = attn_output_83 = None
        hidden_states_104: "f16[1, s27, 8192]" = add_104 + down_proj_20
        add_104 = down_proj_20 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_105: "f32[1, s27, 8192]" = hidden_states_104.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_63: "f32[1, s27, 1]" = hidden_states_105.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_43: "f32[1, s27, 8192]" = hidden_states_105 - mean_63
        pow_22: "f32[1, s27, 8192]" = sub_43.pow(2)
        sub_43 = None
        variance_21: "f32[1, s27, 1]" = pow_22.mean(-1, keepdim=True)
        pow_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_44: "f32[1, s27, 8192]" = hidden_states_105 - mean_63
        hidden_states_105 = mean_63 = None
        add_106: "f32[1, s27, 1]" = variance_21 + 1e-05
        variance_21 = None
        rsqrt_21: "f32[1, s27, 1]" = torch.rsqrt(add_106)
        add_106 = None
        hidden_states_106: "f32[1, s27, 8192]" = sub_44 * rsqrt_21
        sub_44 = rsqrt_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_110: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_21_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_21_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_107: "f32[1, s27, 8192]" = to_110 * hidden_states_106
        to_110 = hidden_states_106 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_108: "f16[1, s27, 8192]" = hidden_states_107.to(torch.float16)
        hidden_states_107 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_147: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_108,
            l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_63: "f16[1, s27, 64, 128]" = linear_147.view((1, s27, -1, 128))
        linear_147 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_148: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_108,
            l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_63: "f16[1, s27, 64, 128]" = linear_148.view((1, s27, -1, 128))
        linear_148 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_149: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_108,
            l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_42: "f16[1, s27, 64, 128]" = linear_149.view((1, s27, -1, 128))
        linear_149 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_64: "f16[1, 64, s27, 128]" = query_states_63.transpose(1, 2)
        query_states_63 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_64: "f16[1, 64, s27, 128]" = key_states_63.transpose(1, 2)
        key_states_63 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_43: "f16[1, 64, s27, 128]" = value_states_42.transpose(1, 2)
        value_states_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_21: "f32[1, 64, s27, 128]" = query_states_64.float()
        query_states_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_21: "f32[1, 64, s27, 128]" = key_states_64.float()
        key_states_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_24: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_24: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_151: "f32[1, 64, s27, 128]" = q_21 * cos_24

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_42: "f32[1, 64, s27, 64]" = q_21[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_42: "f32[1, 64, s27, 64]" = q_21[(Ellipsis, slice(1, None, 2))]
        q_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_42: "f32[1, 64, s27, 64]" = -x2_42
        x2_42 = None
        stack_42: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_42, x1_42], dim=-1)
        neg_42 = x1_42 = None
        rot_x_42: "f32[1, 64, s27, 128]" = stack_42.flatten(-2)
        stack_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_152: "f32[1, 64, s27, 128]" = rot_x_42 * sin_24
        rot_x_42 = None
        q_embed_21: "f32[1, 64, s27, 128]" = mul_151 + mul_152
        mul_151 = mul_152 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_153: "f32[1, 64, s27, 128]" = k_21 * cos_24
        cos_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_43: "f32[1, 64, s27, 64]" = k_21[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_43: "f32[1, 64, s27, 64]" = k_21[(Ellipsis, slice(1, None, 2))]
        k_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_43: "f32[1, 64, s27, 64]" = -x2_43
        x2_43 = None
        stack_43: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_43, x1_43], dim=-1)
        neg_43 = x1_43 = None
        rot_x_43: "f32[1, 64, s27, 128]" = stack_43.flatten(-2)
        stack_43 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_154: "f32[1, 64, s27, 128]" = rot_x_43 * sin_24
        rot_x_43 = sin_24 = None
        k_embed_21: "f32[1, 64, s27, 128]" = mul_153 + mul_154
        mul_153 = mul_154 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_65: "f16[1, 64, s27, 128]" = q_embed_21.to(dtype=torch.float16)
        q_embed_21 = None
        key_states_65: "f16[1, 64, s27, 128]" = k_embed_21.to(dtype=torch.float16)
        k_embed_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_21: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_84: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_65,
                key_states_65,
                value_states_43,
                attn_mask=attention_mask_21,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_65 = key_states_65 = value_states_43 = attention_mask_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_88: "f16[1, s27, 64, 128]" = attn_output_84.transpose(1, 2)
        attn_output_84 = None
        attn_output_85: "f16[1, s27, 64, 128]" = transpose_88.contiguous()
        transpose_88 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_21: "f16[1, s27, 8192]" = attn_output_85.reshape(1, s27, -1)
        attn_output_85 = None
        attn_output_86: "f16[1, s27, 8192]" = reshape_21.contiguous()
        reshape_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_87: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_86,
            l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_86 = (
            l_self_modules_model_modules_layers_modules_21_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_151: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_108,
            l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_21: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_151)
        linear_151 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_152: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_108,
            l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_108 = (
            l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_155: "f16[1, s27, 22528]" = silu_21 * linear_152
        silu_21 = linear_152 = None
        down_proj_21: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_155,
            l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_155 = (
            l_self_modules_model_modules_layers_modules_21_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_109: "f16[1, s27, 8192]" = hidden_states_104 + attn_output_87
        hidden_states_104 = attn_output_87 = None
        hidden_states_109: "f16[1, s27, 8192]" = add_109 + down_proj_21
        add_109 = down_proj_21 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_110: "f32[1, s27, 8192]" = hidden_states_109.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_66: "f32[1, s27, 1]" = hidden_states_110.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_45: "f32[1, s27, 8192]" = hidden_states_110 - mean_66
        pow_23: "f32[1, s27, 8192]" = sub_45.pow(2)
        sub_45 = None
        variance_22: "f32[1, s27, 1]" = pow_23.mean(-1, keepdim=True)
        pow_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_46: "f32[1, s27, 8192]" = hidden_states_110 - mean_66
        hidden_states_110 = mean_66 = None
        add_111: "f32[1, s27, 1]" = variance_22 + 1e-05
        variance_22 = None
        rsqrt_22: "f32[1, s27, 1]" = torch.rsqrt(add_111)
        add_111 = None
        hidden_states_111: "f32[1, s27, 8192]" = sub_46 * rsqrt_22
        sub_46 = rsqrt_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_115: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_22_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_22_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_112: "f32[1, s27, 8192]" = to_115 * hidden_states_111
        to_115 = hidden_states_111 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_113: "f16[1, s27, 8192]" = hidden_states_112.to(torch.float16)
        hidden_states_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_154: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_113,
            l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_66: "f16[1, s27, 64, 128]" = linear_154.view((1, s27, -1, 128))
        linear_154 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_155: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_113,
            l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_66: "f16[1, s27, 64, 128]" = linear_155.view((1, s27, -1, 128))
        linear_155 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_156: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_113,
            l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_44: "f16[1, s27, 64, 128]" = linear_156.view((1, s27, -1, 128))
        linear_156 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_67: "f16[1, 64, s27, 128]" = query_states_66.transpose(1, 2)
        query_states_66 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_67: "f16[1, 64, s27, 128]" = key_states_66.transpose(1, 2)
        key_states_66 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_45: "f16[1, 64, s27, 128]" = value_states_44.transpose(1, 2)
        value_states_44 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_22: "f32[1, 64, s27, 128]" = query_states_67.float()
        query_states_67 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_22: "f32[1, 64, s27, 128]" = key_states_67.float()
        key_states_67 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_25: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_25: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_158: "f32[1, 64, s27, 128]" = q_22 * cos_25

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_44: "f32[1, 64, s27, 64]" = q_22[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_44: "f32[1, 64, s27, 64]" = q_22[(Ellipsis, slice(1, None, 2))]
        q_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_44: "f32[1, 64, s27, 64]" = -x2_44
        x2_44 = None
        stack_44: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_44, x1_44], dim=-1)
        neg_44 = x1_44 = None
        rot_x_44: "f32[1, 64, s27, 128]" = stack_44.flatten(-2)
        stack_44 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_159: "f32[1, 64, s27, 128]" = rot_x_44 * sin_25
        rot_x_44 = None
        q_embed_22: "f32[1, 64, s27, 128]" = mul_158 + mul_159
        mul_158 = mul_159 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_160: "f32[1, 64, s27, 128]" = k_22 * cos_25
        cos_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_45: "f32[1, 64, s27, 64]" = k_22[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_45: "f32[1, 64, s27, 64]" = k_22[(Ellipsis, slice(1, None, 2))]
        k_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_45: "f32[1, 64, s27, 64]" = -x2_45
        x2_45 = None
        stack_45: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_45, x1_45], dim=-1)
        neg_45 = x1_45 = None
        rot_x_45: "f32[1, 64, s27, 128]" = stack_45.flatten(-2)
        stack_45 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_161: "f32[1, 64, s27, 128]" = rot_x_45 * sin_25
        rot_x_45 = sin_25 = None
        k_embed_22: "f32[1, 64, s27, 128]" = mul_160 + mul_161
        mul_160 = mul_161 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_68: "f16[1, 64, s27, 128]" = q_embed_22.to(dtype=torch.float16)
        q_embed_22 = None
        key_states_68: "f16[1, 64, s27, 128]" = k_embed_22.to(dtype=torch.float16)
        k_embed_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_22: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_88: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_68,
                key_states_68,
                value_states_45,
                attn_mask=attention_mask_22,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_68 = key_states_68 = value_states_45 = attention_mask_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_92: "f16[1, s27, 64, 128]" = attn_output_88.transpose(1, 2)
        attn_output_88 = None
        attn_output_89: "f16[1, s27, 64, 128]" = transpose_92.contiguous()
        transpose_92 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_22: "f16[1, s27, 8192]" = attn_output_89.reshape(1, s27, -1)
        attn_output_89 = None
        attn_output_90: "f16[1, s27, 8192]" = reshape_22.contiguous()
        reshape_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_91: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_90,
            l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_90 = (
            l_self_modules_model_modules_layers_modules_22_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_158: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_113,
            l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_22: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_158)
        linear_158 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_159: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_113,
            l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_113 = (
            l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_162: "f16[1, s27, 22528]" = silu_22 * linear_159
        silu_22 = linear_159 = None
        down_proj_22: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_162,
            l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_162 = (
            l_self_modules_model_modules_layers_modules_22_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_114: "f16[1, s27, 8192]" = hidden_states_109 + attn_output_91
        hidden_states_109 = attn_output_91 = None
        hidden_states_114: "f16[1, s27, 8192]" = add_114 + down_proj_22
        add_114 = down_proj_22 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_115: "f32[1, s27, 8192]" = hidden_states_114.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_69: "f32[1, s27, 1]" = hidden_states_115.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_47: "f32[1, s27, 8192]" = hidden_states_115 - mean_69
        pow_24: "f32[1, s27, 8192]" = sub_47.pow(2)
        sub_47 = None
        variance_23: "f32[1, s27, 1]" = pow_24.mean(-1, keepdim=True)
        pow_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_48: "f32[1, s27, 8192]" = hidden_states_115 - mean_69
        hidden_states_115 = mean_69 = None
        add_116: "f32[1, s27, 1]" = variance_23 + 1e-05
        variance_23 = None
        rsqrt_23: "f32[1, s27, 1]" = torch.rsqrt(add_116)
        add_116 = None
        hidden_states_116: "f32[1, s27, 8192]" = sub_48 * rsqrt_23
        sub_48 = rsqrt_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_120: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_23_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_23_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_117: "f32[1, s27, 8192]" = to_120 * hidden_states_116
        to_120 = hidden_states_116 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_118: "f16[1, s27, 8192]" = hidden_states_117.to(torch.float16)
        hidden_states_117 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_161: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_118,
            l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_69: "f16[1, s27, 64, 128]" = linear_161.view((1, s27, -1, 128))
        linear_161 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_162: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_118,
            l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_69: "f16[1, s27, 64, 128]" = linear_162.view((1, s27, -1, 128))
        linear_162 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_163: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_118,
            l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_46: "f16[1, s27, 64, 128]" = linear_163.view((1, s27, -1, 128))
        linear_163 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_70: "f16[1, 64, s27, 128]" = query_states_69.transpose(1, 2)
        query_states_69 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_70: "f16[1, 64, s27, 128]" = key_states_69.transpose(1, 2)
        key_states_69 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_47: "f16[1, 64, s27, 128]" = value_states_46.transpose(1, 2)
        value_states_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_23: "f32[1, 64, s27, 128]" = query_states_70.float()
        query_states_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_23: "f32[1, 64, s27, 128]" = key_states_70.float()
        key_states_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_26: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_26: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_165: "f32[1, 64, s27, 128]" = q_23 * cos_26

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_46: "f32[1, 64, s27, 64]" = q_23[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_46: "f32[1, 64, s27, 64]" = q_23[(Ellipsis, slice(1, None, 2))]
        q_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_46: "f32[1, 64, s27, 64]" = -x2_46
        x2_46 = None
        stack_46: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_46, x1_46], dim=-1)
        neg_46 = x1_46 = None
        rot_x_46: "f32[1, 64, s27, 128]" = stack_46.flatten(-2)
        stack_46 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_166: "f32[1, 64, s27, 128]" = rot_x_46 * sin_26
        rot_x_46 = None
        q_embed_23: "f32[1, 64, s27, 128]" = mul_165 + mul_166
        mul_165 = mul_166 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_167: "f32[1, 64, s27, 128]" = k_23 * cos_26
        cos_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_47: "f32[1, 64, s27, 64]" = k_23[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_47: "f32[1, 64, s27, 64]" = k_23[(Ellipsis, slice(1, None, 2))]
        k_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_47: "f32[1, 64, s27, 64]" = -x2_47
        x2_47 = None
        stack_47: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_47, x1_47], dim=-1)
        neg_47 = x1_47 = None
        rot_x_47: "f32[1, 64, s27, 128]" = stack_47.flatten(-2)
        stack_47 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_168: "f32[1, 64, s27, 128]" = rot_x_47 * sin_26
        rot_x_47 = sin_26 = None
        k_embed_23: "f32[1, 64, s27, 128]" = mul_167 + mul_168
        mul_167 = mul_168 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_71: "f16[1, 64, s27, 128]" = q_embed_23.to(dtype=torch.float16)
        q_embed_23 = None
        key_states_71: "f16[1, 64, s27, 128]" = k_embed_23.to(dtype=torch.float16)
        k_embed_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_23: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_92: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_71,
                key_states_71,
                value_states_47,
                attn_mask=attention_mask_23,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_71 = key_states_71 = value_states_47 = attention_mask_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_96: "f16[1, s27, 64, 128]" = attn_output_92.transpose(1, 2)
        attn_output_92 = None
        attn_output_93: "f16[1, s27, 64, 128]" = transpose_96.contiguous()
        transpose_96 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_23: "f16[1, s27, 8192]" = attn_output_93.reshape(1, s27, -1)
        attn_output_93 = None
        attn_output_94: "f16[1, s27, 8192]" = reshape_23.contiguous()
        reshape_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_95: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_94,
            l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_94 = (
            l_self_modules_model_modules_layers_modules_23_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_165: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_118,
            l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_23: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_165)
        linear_165 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_166: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_118,
            l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_118 = (
            l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_169: "f16[1, s27, 22528]" = silu_23 * linear_166
        silu_23 = linear_166 = None
        down_proj_23: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_169,
            l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_169 = (
            l_self_modules_model_modules_layers_modules_23_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_119: "f16[1, s27, 8192]" = hidden_states_114 + attn_output_95
        hidden_states_114 = attn_output_95 = None
        hidden_states_119: "f16[1, s27, 8192]" = add_119 + down_proj_23
        add_119 = down_proj_23 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_120: "f32[1, s27, 8192]" = hidden_states_119.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_72: "f32[1, s27, 1]" = hidden_states_120.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_49: "f32[1, s27, 8192]" = hidden_states_120 - mean_72
        pow_25: "f32[1, s27, 8192]" = sub_49.pow(2)
        sub_49 = None
        variance_24: "f32[1, s27, 1]" = pow_25.mean(-1, keepdim=True)
        pow_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_50: "f32[1, s27, 8192]" = hidden_states_120 - mean_72
        hidden_states_120 = mean_72 = None
        add_121: "f32[1, s27, 1]" = variance_24 + 1e-05
        variance_24 = None
        rsqrt_24: "f32[1, s27, 1]" = torch.rsqrt(add_121)
        add_121 = None
        hidden_states_121: "f32[1, s27, 8192]" = sub_50 * rsqrt_24
        sub_50 = rsqrt_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_125: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_24_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_24_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_122: "f32[1, s27, 8192]" = to_125 * hidden_states_121
        to_125 = hidden_states_121 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_123: "f16[1, s27, 8192]" = hidden_states_122.to(torch.float16)
        hidden_states_122 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_168: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_123,
            l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_72: "f16[1, s27, 64, 128]" = linear_168.view((1, s27, -1, 128))
        linear_168 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_169: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_123,
            l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_72: "f16[1, s27, 64, 128]" = linear_169.view((1, s27, -1, 128))
        linear_169 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_170: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_123,
            l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_48: "f16[1, s27, 64, 128]" = linear_170.view((1, s27, -1, 128))
        linear_170 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_73: "f16[1, 64, s27, 128]" = query_states_72.transpose(1, 2)
        query_states_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_73: "f16[1, 64, s27, 128]" = key_states_72.transpose(1, 2)
        key_states_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_49: "f16[1, 64, s27, 128]" = value_states_48.transpose(1, 2)
        value_states_48 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_24: "f32[1, 64, s27, 128]" = query_states_73.float()
        query_states_73 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_24: "f32[1, 64, s27, 128]" = key_states_73.float()
        key_states_73 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_27: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_27: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_172: "f32[1, 64, s27, 128]" = q_24 * cos_27

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_48: "f32[1, 64, s27, 64]" = q_24[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_48: "f32[1, 64, s27, 64]" = q_24[(Ellipsis, slice(1, None, 2))]
        q_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_48: "f32[1, 64, s27, 64]" = -x2_48
        x2_48 = None
        stack_48: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_48, x1_48], dim=-1)
        neg_48 = x1_48 = None
        rot_x_48: "f32[1, 64, s27, 128]" = stack_48.flatten(-2)
        stack_48 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_173: "f32[1, 64, s27, 128]" = rot_x_48 * sin_27
        rot_x_48 = None
        q_embed_24: "f32[1, 64, s27, 128]" = mul_172 + mul_173
        mul_172 = mul_173 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_174: "f32[1, 64, s27, 128]" = k_24 * cos_27
        cos_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_49: "f32[1, 64, s27, 64]" = k_24[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_49: "f32[1, 64, s27, 64]" = k_24[(Ellipsis, slice(1, None, 2))]
        k_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_49: "f32[1, 64, s27, 64]" = -x2_49
        x2_49 = None
        stack_49: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_49, x1_49], dim=-1)
        neg_49 = x1_49 = None
        rot_x_49: "f32[1, 64, s27, 128]" = stack_49.flatten(-2)
        stack_49 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_175: "f32[1, 64, s27, 128]" = rot_x_49 * sin_27
        rot_x_49 = sin_27 = None
        k_embed_24: "f32[1, 64, s27, 128]" = mul_174 + mul_175
        mul_174 = mul_175 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_74: "f16[1, 64, s27, 128]" = q_embed_24.to(dtype=torch.float16)
        q_embed_24 = None
        key_states_74: "f16[1, 64, s27, 128]" = k_embed_24.to(dtype=torch.float16)
        k_embed_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_24: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_96: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_74,
                key_states_74,
                value_states_49,
                attn_mask=attention_mask_24,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_74 = key_states_74 = value_states_49 = attention_mask_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_100: "f16[1, s27, 64, 128]" = attn_output_96.transpose(1, 2)
        attn_output_96 = None
        attn_output_97: "f16[1, s27, 64, 128]" = transpose_100.contiguous()
        transpose_100 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_24: "f16[1, s27, 8192]" = attn_output_97.reshape(1, s27, -1)
        attn_output_97 = None
        attn_output_98: "f16[1, s27, 8192]" = reshape_24.contiguous()
        reshape_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_99: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_98,
            l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_98 = (
            l_self_modules_model_modules_layers_modules_24_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_172: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_123,
            l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_24: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_172)
        linear_172 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_173: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_123,
            l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_123 = (
            l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_176: "f16[1, s27, 22528]" = silu_24 * linear_173
        silu_24 = linear_173 = None
        down_proj_24: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_176,
            l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_176 = (
            l_self_modules_model_modules_layers_modules_24_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_124: "f16[1, s27, 8192]" = hidden_states_119 + attn_output_99
        hidden_states_119 = attn_output_99 = None
        hidden_states_124: "f16[1, s27, 8192]" = add_124 + down_proj_24
        add_124 = down_proj_24 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_125: "f32[1, s27, 8192]" = hidden_states_124.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_75: "f32[1, s27, 1]" = hidden_states_125.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_51: "f32[1, s27, 8192]" = hidden_states_125 - mean_75
        pow_26: "f32[1, s27, 8192]" = sub_51.pow(2)
        sub_51 = None
        variance_25: "f32[1, s27, 1]" = pow_26.mean(-1, keepdim=True)
        pow_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_52: "f32[1, s27, 8192]" = hidden_states_125 - mean_75
        hidden_states_125 = mean_75 = None
        add_126: "f32[1, s27, 1]" = variance_25 + 1e-05
        variance_25 = None
        rsqrt_25: "f32[1, s27, 1]" = torch.rsqrt(add_126)
        add_126 = None
        hidden_states_126: "f32[1, s27, 8192]" = sub_52 * rsqrt_25
        sub_52 = rsqrt_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_130: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_25_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_25_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_127: "f32[1, s27, 8192]" = to_130 * hidden_states_126
        to_130 = hidden_states_126 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_128: "f16[1, s27, 8192]" = hidden_states_127.to(torch.float16)
        hidden_states_127 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_175: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_128,
            l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_75: "f16[1, s27, 64, 128]" = linear_175.view((1, s27, -1, 128))
        linear_175 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_176: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_128,
            l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_75: "f16[1, s27, 64, 128]" = linear_176.view((1, s27, -1, 128))
        linear_176 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_177: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_128,
            l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_50: "f16[1, s27, 64, 128]" = linear_177.view((1, s27, -1, 128))
        linear_177 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_76: "f16[1, 64, s27, 128]" = query_states_75.transpose(1, 2)
        query_states_75 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_76: "f16[1, 64, s27, 128]" = key_states_75.transpose(1, 2)
        key_states_75 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_51: "f16[1, 64, s27, 128]" = value_states_50.transpose(1, 2)
        value_states_50 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_25: "f32[1, 64, s27, 128]" = query_states_76.float()
        query_states_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_25: "f32[1, 64, s27, 128]" = key_states_76.float()
        key_states_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_28: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_28: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_179: "f32[1, 64, s27, 128]" = q_25 * cos_28

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_50: "f32[1, 64, s27, 64]" = q_25[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_50: "f32[1, 64, s27, 64]" = q_25[(Ellipsis, slice(1, None, 2))]
        q_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_50: "f32[1, 64, s27, 64]" = -x2_50
        x2_50 = None
        stack_50: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_50, x1_50], dim=-1)
        neg_50 = x1_50 = None
        rot_x_50: "f32[1, 64, s27, 128]" = stack_50.flatten(-2)
        stack_50 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_180: "f32[1, 64, s27, 128]" = rot_x_50 * sin_28
        rot_x_50 = None
        q_embed_25: "f32[1, 64, s27, 128]" = mul_179 + mul_180
        mul_179 = mul_180 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_181: "f32[1, 64, s27, 128]" = k_25 * cos_28
        cos_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_51: "f32[1, 64, s27, 64]" = k_25[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_51: "f32[1, 64, s27, 64]" = k_25[(Ellipsis, slice(1, None, 2))]
        k_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_51: "f32[1, 64, s27, 64]" = -x2_51
        x2_51 = None
        stack_51: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_51, x1_51], dim=-1)
        neg_51 = x1_51 = None
        rot_x_51: "f32[1, 64, s27, 128]" = stack_51.flatten(-2)
        stack_51 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_182: "f32[1, 64, s27, 128]" = rot_x_51 * sin_28
        rot_x_51 = sin_28 = None
        k_embed_25: "f32[1, 64, s27, 128]" = mul_181 + mul_182
        mul_181 = mul_182 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_77: "f16[1, 64, s27, 128]" = q_embed_25.to(dtype=torch.float16)
        q_embed_25 = None
        key_states_77: "f16[1, 64, s27, 128]" = k_embed_25.to(dtype=torch.float16)
        k_embed_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_25: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_100: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_77,
                key_states_77,
                value_states_51,
                attn_mask=attention_mask_25,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_77 = key_states_77 = value_states_51 = attention_mask_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_104: "f16[1, s27, 64, 128]" = attn_output_100.transpose(1, 2)
        attn_output_100 = None
        attn_output_101: "f16[1, s27, 64, 128]" = transpose_104.contiguous()
        transpose_104 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_25: "f16[1, s27, 8192]" = attn_output_101.reshape(1, s27, -1)
        attn_output_101 = None
        attn_output_102: "f16[1, s27, 8192]" = reshape_25.contiguous()
        reshape_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_103: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_102,
            l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_102 = (
            l_self_modules_model_modules_layers_modules_25_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_179: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_128,
            l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_25: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_179)
        linear_179 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_180: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_128,
            l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_128 = (
            l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_183: "f16[1, s27, 22528]" = silu_25 * linear_180
        silu_25 = linear_180 = None
        down_proj_25: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_183,
            l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_183 = (
            l_self_modules_model_modules_layers_modules_25_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_129: "f16[1, s27, 8192]" = hidden_states_124 + attn_output_103
        hidden_states_124 = attn_output_103 = None
        hidden_states_129: "f16[1, s27, 8192]" = add_129 + down_proj_25
        add_129 = down_proj_25 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_130: "f32[1, s27, 8192]" = hidden_states_129.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_78: "f32[1, s27, 1]" = hidden_states_130.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_53: "f32[1, s27, 8192]" = hidden_states_130 - mean_78
        pow_27: "f32[1, s27, 8192]" = sub_53.pow(2)
        sub_53 = None
        variance_26: "f32[1, s27, 1]" = pow_27.mean(-1, keepdim=True)
        pow_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_54: "f32[1, s27, 8192]" = hidden_states_130 - mean_78
        hidden_states_130 = mean_78 = None
        add_131: "f32[1, s27, 1]" = variance_26 + 1e-05
        variance_26 = None
        rsqrt_26: "f32[1, s27, 1]" = torch.rsqrt(add_131)
        add_131 = None
        hidden_states_131: "f32[1, s27, 8192]" = sub_54 * rsqrt_26
        sub_54 = rsqrt_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_135: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_26_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_26_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_132: "f32[1, s27, 8192]" = to_135 * hidden_states_131
        to_135 = hidden_states_131 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_133: "f16[1, s27, 8192]" = hidden_states_132.to(torch.float16)
        hidden_states_132 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_182: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_133,
            l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_78: "f16[1, s27, 64, 128]" = linear_182.view((1, s27, -1, 128))
        linear_182 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_183: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_133,
            l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_78: "f16[1, s27, 64, 128]" = linear_183.view((1, s27, -1, 128))
        linear_183 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_184: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_133,
            l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_52: "f16[1, s27, 64, 128]" = linear_184.view((1, s27, -1, 128))
        linear_184 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_79: "f16[1, 64, s27, 128]" = query_states_78.transpose(1, 2)
        query_states_78 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_79: "f16[1, 64, s27, 128]" = key_states_78.transpose(1, 2)
        key_states_78 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_53: "f16[1, 64, s27, 128]" = value_states_52.transpose(1, 2)
        value_states_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_26: "f32[1, 64, s27, 128]" = query_states_79.float()
        query_states_79 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_26: "f32[1, 64, s27, 128]" = key_states_79.float()
        key_states_79 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_29: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_29: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_186: "f32[1, 64, s27, 128]" = q_26 * cos_29

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_52: "f32[1, 64, s27, 64]" = q_26[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_52: "f32[1, 64, s27, 64]" = q_26[(Ellipsis, slice(1, None, 2))]
        q_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_52: "f32[1, 64, s27, 64]" = -x2_52
        x2_52 = None
        stack_52: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_52, x1_52], dim=-1)
        neg_52 = x1_52 = None
        rot_x_52: "f32[1, 64, s27, 128]" = stack_52.flatten(-2)
        stack_52 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_187: "f32[1, 64, s27, 128]" = rot_x_52 * sin_29
        rot_x_52 = None
        q_embed_26: "f32[1, 64, s27, 128]" = mul_186 + mul_187
        mul_186 = mul_187 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_188: "f32[1, 64, s27, 128]" = k_26 * cos_29
        cos_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_53: "f32[1, 64, s27, 64]" = k_26[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_53: "f32[1, 64, s27, 64]" = k_26[(Ellipsis, slice(1, None, 2))]
        k_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_53: "f32[1, 64, s27, 64]" = -x2_53
        x2_53 = None
        stack_53: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_53, x1_53], dim=-1)
        neg_53 = x1_53 = None
        rot_x_53: "f32[1, 64, s27, 128]" = stack_53.flatten(-2)
        stack_53 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_189: "f32[1, 64, s27, 128]" = rot_x_53 * sin_29
        rot_x_53 = sin_29 = None
        k_embed_26: "f32[1, 64, s27, 128]" = mul_188 + mul_189
        mul_188 = mul_189 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_80: "f16[1, 64, s27, 128]" = q_embed_26.to(dtype=torch.float16)
        q_embed_26 = None
        key_states_80: "f16[1, 64, s27, 128]" = k_embed_26.to(dtype=torch.float16)
        k_embed_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_26: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_104: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_80,
                key_states_80,
                value_states_53,
                attn_mask=attention_mask_26,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_80 = key_states_80 = value_states_53 = attention_mask_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_108: "f16[1, s27, 64, 128]" = attn_output_104.transpose(1, 2)
        attn_output_104 = None
        attn_output_105: "f16[1, s27, 64, 128]" = transpose_108.contiguous()
        transpose_108 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_26: "f16[1, s27, 8192]" = attn_output_105.reshape(1, s27, -1)
        attn_output_105 = None
        attn_output_106: "f16[1, s27, 8192]" = reshape_26.contiguous()
        reshape_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_107: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_106,
            l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_106 = (
            l_self_modules_model_modules_layers_modules_26_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_186: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_133,
            l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_26: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_186)
        linear_186 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_187: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_133,
            l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_133 = (
            l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_190: "f16[1, s27, 22528]" = silu_26 * linear_187
        silu_26 = linear_187 = None
        down_proj_26: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_190,
            l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_190 = (
            l_self_modules_model_modules_layers_modules_26_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_134: "f16[1, s27, 8192]" = hidden_states_129 + attn_output_107
        hidden_states_129 = attn_output_107 = None
        hidden_states_134: "f16[1, s27, 8192]" = add_134 + down_proj_26
        add_134 = down_proj_26 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_135: "f32[1, s27, 8192]" = hidden_states_134.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_81: "f32[1, s27, 1]" = hidden_states_135.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_55: "f32[1, s27, 8192]" = hidden_states_135 - mean_81
        pow_28: "f32[1, s27, 8192]" = sub_55.pow(2)
        sub_55 = None
        variance_27: "f32[1, s27, 1]" = pow_28.mean(-1, keepdim=True)
        pow_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_56: "f32[1, s27, 8192]" = hidden_states_135 - mean_81
        hidden_states_135 = mean_81 = None
        add_136: "f32[1, s27, 1]" = variance_27 + 1e-05
        variance_27 = None
        rsqrt_27: "f32[1, s27, 1]" = torch.rsqrt(add_136)
        add_136 = None
        hidden_states_136: "f32[1, s27, 8192]" = sub_56 * rsqrt_27
        sub_56 = rsqrt_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_140: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_27_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_27_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_137: "f32[1, s27, 8192]" = to_140 * hidden_states_136
        to_140 = hidden_states_136 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_138: "f16[1, s27, 8192]" = hidden_states_137.to(torch.float16)
        hidden_states_137 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_189: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_138,
            l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_81: "f16[1, s27, 64, 128]" = linear_189.view((1, s27, -1, 128))
        linear_189 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_190: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_138,
            l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_81: "f16[1, s27, 64, 128]" = linear_190.view((1, s27, -1, 128))
        linear_190 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_191: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_138,
            l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_54: "f16[1, s27, 64, 128]" = linear_191.view((1, s27, -1, 128))
        linear_191 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_82: "f16[1, 64, s27, 128]" = query_states_81.transpose(1, 2)
        query_states_81 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_82: "f16[1, 64, s27, 128]" = key_states_81.transpose(1, 2)
        key_states_81 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_55: "f16[1, 64, s27, 128]" = value_states_54.transpose(1, 2)
        value_states_54 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_27: "f32[1, 64, s27, 128]" = query_states_82.float()
        query_states_82 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_27: "f32[1, 64, s27, 128]" = key_states_82.float()
        key_states_82 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_30: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_30: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_193: "f32[1, 64, s27, 128]" = q_27 * cos_30

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_54: "f32[1, 64, s27, 64]" = q_27[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_54: "f32[1, 64, s27, 64]" = q_27[(Ellipsis, slice(1, None, 2))]
        q_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_54: "f32[1, 64, s27, 64]" = -x2_54
        x2_54 = None
        stack_54: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_54, x1_54], dim=-1)
        neg_54 = x1_54 = None
        rot_x_54: "f32[1, 64, s27, 128]" = stack_54.flatten(-2)
        stack_54 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_194: "f32[1, 64, s27, 128]" = rot_x_54 * sin_30
        rot_x_54 = None
        q_embed_27: "f32[1, 64, s27, 128]" = mul_193 + mul_194
        mul_193 = mul_194 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_195: "f32[1, 64, s27, 128]" = k_27 * cos_30
        cos_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_55: "f32[1, 64, s27, 64]" = k_27[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_55: "f32[1, 64, s27, 64]" = k_27[(Ellipsis, slice(1, None, 2))]
        k_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_55: "f32[1, 64, s27, 64]" = -x2_55
        x2_55 = None
        stack_55: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_55, x1_55], dim=-1)
        neg_55 = x1_55 = None
        rot_x_55: "f32[1, 64, s27, 128]" = stack_55.flatten(-2)
        stack_55 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_196: "f32[1, 64, s27, 128]" = rot_x_55 * sin_30
        rot_x_55 = sin_30 = None
        k_embed_27: "f32[1, 64, s27, 128]" = mul_195 + mul_196
        mul_195 = mul_196 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_83: "f16[1, 64, s27, 128]" = q_embed_27.to(dtype=torch.float16)
        q_embed_27 = None
        key_states_83: "f16[1, 64, s27, 128]" = k_embed_27.to(dtype=torch.float16)
        k_embed_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_27: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_108: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_83,
                key_states_83,
                value_states_55,
                attn_mask=attention_mask_27,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_83 = key_states_83 = value_states_55 = attention_mask_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_112: "f16[1, s27, 64, 128]" = attn_output_108.transpose(1, 2)
        attn_output_108 = None
        attn_output_109: "f16[1, s27, 64, 128]" = transpose_112.contiguous()
        transpose_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_27: "f16[1, s27, 8192]" = attn_output_109.reshape(1, s27, -1)
        attn_output_109 = None
        attn_output_110: "f16[1, s27, 8192]" = reshape_27.contiguous()
        reshape_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_111: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_110,
            l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_110 = (
            l_self_modules_model_modules_layers_modules_27_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_193: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_138,
            l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_27: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_193)
        linear_193 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_194: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_138,
            l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_138 = (
            l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_197: "f16[1, s27, 22528]" = silu_27 * linear_194
        silu_27 = linear_194 = None
        down_proj_27: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_197,
            l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_197 = (
            l_self_modules_model_modules_layers_modules_27_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_139: "f16[1, s27, 8192]" = hidden_states_134 + attn_output_111
        hidden_states_134 = attn_output_111 = None
        hidden_states_139: "f16[1, s27, 8192]" = add_139 + down_proj_27
        add_139 = down_proj_27 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_140: "f32[1, s27, 8192]" = hidden_states_139.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_84: "f32[1, s27, 1]" = hidden_states_140.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_57: "f32[1, s27, 8192]" = hidden_states_140 - mean_84
        pow_29: "f32[1, s27, 8192]" = sub_57.pow(2)
        sub_57 = None
        variance_28: "f32[1, s27, 1]" = pow_29.mean(-1, keepdim=True)
        pow_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_58: "f32[1, s27, 8192]" = hidden_states_140 - mean_84
        hidden_states_140 = mean_84 = None
        add_141: "f32[1, s27, 1]" = variance_28 + 1e-05
        variance_28 = None
        rsqrt_28: "f32[1, s27, 1]" = torch.rsqrt(add_141)
        add_141 = None
        hidden_states_141: "f32[1, s27, 8192]" = sub_58 * rsqrt_28
        sub_58 = rsqrt_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_145: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_28_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_28_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_142: "f32[1, s27, 8192]" = to_145 * hidden_states_141
        to_145 = hidden_states_141 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_143: "f16[1, s27, 8192]" = hidden_states_142.to(torch.float16)
        hidden_states_142 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_196: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_143,
            l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_84: "f16[1, s27, 64, 128]" = linear_196.view((1, s27, -1, 128))
        linear_196 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_197: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_143,
            l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_84: "f16[1, s27, 64, 128]" = linear_197.view((1, s27, -1, 128))
        linear_197 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_198: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_143,
            l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_56: "f16[1, s27, 64, 128]" = linear_198.view((1, s27, -1, 128))
        linear_198 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_85: "f16[1, 64, s27, 128]" = query_states_84.transpose(1, 2)
        query_states_84 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_85: "f16[1, 64, s27, 128]" = key_states_84.transpose(1, 2)
        key_states_84 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_57: "f16[1, 64, s27, 128]" = value_states_56.transpose(1, 2)
        value_states_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_28: "f32[1, 64, s27, 128]" = query_states_85.float()
        query_states_85 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_28: "f32[1, 64, s27, 128]" = key_states_85.float()
        key_states_85 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_31: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_31: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_200: "f32[1, 64, s27, 128]" = q_28 * cos_31

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_56: "f32[1, 64, s27, 64]" = q_28[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_56: "f32[1, 64, s27, 64]" = q_28[(Ellipsis, slice(1, None, 2))]
        q_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_56: "f32[1, 64, s27, 64]" = -x2_56
        x2_56 = None
        stack_56: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_56, x1_56], dim=-1)
        neg_56 = x1_56 = None
        rot_x_56: "f32[1, 64, s27, 128]" = stack_56.flatten(-2)
        stack_56 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_201: "f32[1, 64, s27, 128]" = rot_x_56 * sin_31
        rot_x_56 = None
        q_embed_28: "f32[1, 64, s27, 128]" = mul_200 + mul_201
        mul_200 = mul_201 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_202: "f32[1, 64, s27, 128]" = k_28 * cos_31
        cos_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_57: "f32[1, 64, s27, 64]" = k_28[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_57: "f32[1, 64, s27, 64]" = k_28[(Ellipsis, slice(1, None, 2))]
        k_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_57: "f32[1, 64, s27, 64]" = -x2_57
        x2_57 = None
        stack_57: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_57, x1_57], dim=-1)
        neg_57 = x1_57 = None
        rot_x_57: "f32[1, 64, s27, 128]" = stack_57.flatten(-2)
        stack_57 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_203: "f32[1, 64, s27, 128]" = rot_x_57 * sin_31
        rot_x_57 = sin_31 = None
        k_embed_28: "f32[1, 64, s27, 128]" = mul_202 + mul_203
        mul_202 = mul_203 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_86: "f16[1, 64, s27, 128]" = q_embed_28.to(dtype=torch.float16)
        q_embed_28 = None
        key_states_86: "f16[1, 64, s27, 128]" = k_embed_28.to(dtype=torch.float16)
        k_embed_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_28: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_112: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_86,
                key_states_86,
                value_states_57,
                attn_mask=attention_mask_28,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_86 = key_states_86 = value_states_57 = attention_mask_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_116: "f16[1, s27, 64, 128]" = attn_output_112.transpose(1, 2)
        attn_output_112 = None
        attn_output_113: "f16[1, s27, 64, 128]" = transpose_116.contiguous()
        transpose_116 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_28: "f16[1, s27, 8192]" = attn_output_113.reshape(1, s27, -1)
        attn_output_113 = None
        attn_output_114: "f16[1, s27, 8192]" = reshape_28.contiguous()
        reshape_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_115: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_114,
            l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_114 = (
            l_self_modules_model_modules_layers_modules_28_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_200: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_143,
            l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_28: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_200)
        linear_200 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_201: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_143,
            l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_143 = (
            l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_204: "f16[1, s27, 22528]" = silu_28 * linear_201
        silu_28 = linear_201 = None
        down_proj_28: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_204,
            l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_204 = (
            l_self_modules_model_modules_layers_modules_28_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_144: "f16[1, s27, 8192]" = hidden_states_139 + attn_output_115
        hidden_states_139 = attn_output_115 = None
        hidden_states_144: "f16[1, s27, 8192]" = add_144 + down_proj_28
        add_144 = down_proj_28 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_145: "f32[1, s27, 8192]" = hidden_states_144.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_87: "f32[1, s27, 1]" = hidden_states_145.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_59: "f32[1, s27, 8192]" = hidden_states_145 - mean_87
        pow_30: "f32[1, s27, 8192]" = sub_59.pow(2)
        sub_59 = None
        variance_29: "f32[1, s27, 1]" = pow_30.mean(-1, keepdim=True)
        pow_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_60: "f32[1, s27, 8192]" = hidden_states_145 - mean_87
        hidden_states_145 = mean_87 = None
        add_146: "f32[1, s27, 1]" = variance_29 + 1e-05
        variance_29 = None
        rsqrt_29: "f32[1, s27, 1]" = torch.rsqrt(add_146)
        add_146 = None
        hidden_states_146: "f32[1, s27, 8192]" = sub_60 * rsqrt_29
        sub_60 = rsqrt_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_150: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_29_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_29_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_147: "f32[1, s27, 8192]" = to_150 * hidden_states_146
        to_150 = hidden_states_146 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_148: "f16[1, s27, 8192]" = hidden_states_147.to(torch.float16)
        hidden_states_147 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_203: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_148,
            l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_87: "f16[1, s27, 64, 128]" = linear_203.view((1, s27, -1, 128))
        linear_203 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_204: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_148,
            l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_87: "f16[1, s27, 64, 128]" = linear_204.view((1, s27, -1, 128))
        linear_204 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_205: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_148,
            l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_58: "f16[1, s27, 64, 128]" = linear_205.view((1, s27, -1, 128))
        linear_205 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_88: "f16[1, 64, s27, 128]" = query_states_87.transpose(1, 2)
        query_states_87 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_88: "f16[1, 64, s27, 128]" = key_states_87.transpose(1, 2)
        key_states_87 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_59: "f16[1, 64, s27, 128]" = value_states_58.transpose(1, 2)
        value_states_58 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_29: "f32[1, 64, s27, 128]" = query_states_88.float()
        query_states_88 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_29: "f32[1, 64, s27, 128]" = key_states_88.float()
        key_states_88 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_32: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_32: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_207: "f32[1, 64, s27, 128]" = q_29 * cos_32

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_58: "f32[1, 64, s27, 64]" = q_29[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_58: "f32[1, 64, s27, 64]" = q_29[(Ellipsis, slice(1, None, 2))]
        q_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_58: "f32[1, 64, s27, 64]" = -x2_58
        x2_58 = None
        stack_58: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_58, x1_58], dim=-1)
        neg_58 = x1_58 = None
        rot_x_58: "f32[1, 64, s27, 128]" = stack_58.flatten(-2)
        stack_58 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_208: "f32[1, 64, s27, 128]" = rot_x_58 * sin_32
        rot_x_58 = None
        q_embed_29: "f32[1, 64, s27, 128]" = mul_207 + mul_208
        mul_207 = mul_208 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_209: "f32[1, 64, s27, 128]" = k_29 * cos_32
        cos_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_59: "f32[1, 64, s27, 64]" = k_29[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_59: "f32[1, 64, s27, 64]" = k_29[(Ellipsis, slice(1, None, 2))]
        k_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_59: "f32[1, 64, s27, 64]" = -x2_59
        x2_59 = None
        stack_59: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_59, x1_59], dim=-1)
        neg_59 = x1_59 = None
        rot_x_59: "f32[1, 64, s27, 128]" = stack_59.flatten(-2)
        stack_59 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_210: "f32[1, 64, s27, 128]" = rot_x_59 * sin_32
        rot_x_59 = sin_32 = None
        k_embed_29: "f32[1, 64, s27, 128]" = mul_209 + mul_210
        mul_209 = mul_210 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_89: "f16[1, 64, s27, 128]" = q_embed_29.to(dtype=torch.float16)
        q_embed_29 = None
        key_states_89: "f16[1, 64, s27, 128]" = k_embed_29.to(dtype=torch.float16)
        k_embed_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_29: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_116: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_89,
                key_states_89,
                value_states_59,
                attn_mask=attention_mask_29,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_89 = key_states_89 = value_states_59 = attention_mask_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_120: "f16[1, s27, 64, 128]" = attn_output_116.transpose(1, 2)
        attn_output_116 = None
        attn_output_117: "f16[1, s27, 64, 128]" = transpose_120.contiguous()
        transpose_120 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_29: "f16[1, s27, 8192]" = attn_output_117.reshape(1, s27, -1)
        attn_output_117 = None
        attn_output_118: "f16[1, s27, 8192]" = reshape_29.contiguous()
        reshape_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_119: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_118,
            l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_118 = (
            l_self_modules_model_modules_layers_modules_29_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_207: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_148,
            l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_29: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_207)
        linear_207 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_208: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_148,
            l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_148 = (
            l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_211: "f16[1, s27, 22528]" = silu_29 * linear_208
        silu_29 = linear_208 = None
        down_proj_29: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_211,
            l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_211 = (
            l_self_modules_model_modules_layers_modules_29_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_149: "f16[1, s27, 8192]" = hidden_states_144 + attn_output_119
        hidden_states_144 = attn_output_119 = None
        hidden_states_149: "f16[1, s27, 8192]" = add_149 + down_proj_29
        add_149 = down_proj_29 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_150: "f32[1, s27, 8192]" = hidden_states_149.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_90: "f32[1, s27, 1]" = hidden_states_150.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_61: "f32[1, s27, 8192]" = hidden_states_150 - mean_90
        pow_31: "f32[1, s27, 8192]" = sub_61.pow(2)
        sub_61 = None
        variance_30: "f32[1, s27, 1]" = pow_31.mean(-1, keepdim=True)
        pow_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_62: "f32[1, s27, 8192]" = hidden_states_150 - mean_90
        hidden_states_150 = mean_90 = None
        add_151: "f32[1, s27, 1]" = variance_30 + 1e-05
        variance_30 = None
        rsqrt_30: "f32[1, s27, 1]" = torch.rsqrt(add_151)
        add_151 = None
        hidden_states_151: "f32[1, s27, 8192]" = sub_62 * rsqrt_30
        sub_62 = rsqrt_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_155: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_30_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_30_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_152: "f32[1, s27, 8192]" = to_155 * hidden_states_151
        to_155 = hidden_states_151 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_153: "f16[1, s27, 8192]" = hidden_states_152.to(torch.float16)
        hidden_states_152 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_210: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_153,
            l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_90: "f16[1, s27, 64, 128]" = linear_210.view((1, s27, -1, 128))
        linear_210 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_211: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_153,
            l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_90: "f16[1, s27, 64, 128]" = linear_211.view((1, s27, -1, 128))
        linear_211 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_212: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_153,
            l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_60: "f16[1, s27, 64, 128]" = linear_212.view((1, s27, -1, 128))
        linear_212 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_91: "f16[1, 64, s27, 128]" = query_states_90.transpose(1, 2)
        query_states_90 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_91: "f16[1, 64, s27, 128]" = key_states_90.transpose(1, 2)
        key_states_90 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_61: "f16[1, 64, s27, 128]" = value_states_60.transpose(1, 2)
        value_states_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_30: "f32[1, 64, s27, 128]" = query_states_91.float()
        query_states_91 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_30: "f32[1, 64, s27, 128]" = key_states_91.float()
        key_states_91 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_33: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_33: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_214: "f32[1, 64, s27, 128]" = q_30 * cos_33

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_60: "f32[1, 64, s27, 64]" = q_30[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_60: "f32[1, 64, s27, 64]" = q_30[(Ellipsis, slice(1, None, 2))]
        q_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_60: "f32[1, 64, s27, 64]" = -x2_60
        x2_60 = None
        stack_60: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_60, x1_60], dim=-1)
        neg_60 = x1_60 = None
        rot_x_60: "f32[1, 64, s27, 128]" = stack_60.flatten(-2)
        stack_60 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_215: "f32[1, 64, s27, 128]" = rot_x_60 * sin_33
        rot_x_60 = None
        q_embed_30: "f32[1, 64, s27, 128]" = mul_214 + mul_215
        mul_214 = mul_215 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_216: "f32[1, 64, s27, 128]" = k_30 * cos_33
        cos_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_61: "f32[1, 64, s27, 64]" = k_30[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_61: "f32[1, 64, s27, 64]" = k_30[(Ellipsis, slice(1, None, 2))]
        k_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_61: "f32[1, 64, s27, 64]" = -x2_61
        x2_61 = None
        stack_61: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_61, x1_61], dim=-1)
        neg_61 = x1_61 = None
        rot_x_61: "f32[1, 64, s27, 128]" = stack_61.flatten(-2)
        stack_61 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_217: "f32[1, 64, s27, 128]" = rot_x_61 * sin_33
        rot_x_61 = sin_33 = None
        k_embed_30: "f32[1, 64, s27, 128]" = mul_216 + mul_217
        mul_216 = mul_217 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_92: "f16[1, 64, s27, 128]" = q_embed_30.to(dtype=torch.float16)
        q_embed_30 = None
        key_states_92: "f16[1, 64, s27, 128]" = k_embed_30.to(dtype=torch.float16)
        k_embed_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_30: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_120: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_92,
                key_states_92,
                value_states_61,
                attn_mask=attention_mask_30,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_92 = key_states_92 = value_states_61 = attention_mask_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_124: "f16[1, s27, 64, 128]" = attn_output_120.transpose(1, 2)
        attn_output_120 = None
        attn_output_121: "f16[1, s27, 64, 128]" = transpose_124.contiguous()
        transpose_124 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_30: "f16[1, s27, 8192]" = attn_output_121.reshape(1, s27, -1)
        attn_output_121 = None
        attn_output_122: "f16[1, s27, 8192]" = reshape_30.contiguous()
        reshape_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_123: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_122,
            l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_122 = (
            l_self_modules_model_modules_layers_modules_30_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_214: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_153,
            l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_30: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_214)
        linear_214 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_215: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_153,
            l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_153 = (
            l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_218: "f16[1, s27, 22528]" = silu_30 * linear_215
        silu_30 = linear_215 = None
        down_proj_30: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_218,
            l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_218 = (
            l_self_modules_model_modules_layers_modules_30_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_154: "f16[1, s27, 8192]" = hidden_states_149 + attn_output_123
        hidden_states_149 = attn_output_123 = None
        hidden_states_154: "f16[1, s27, 8192]" = add_154 + down_proj_30
        add_154 = down_proj_30 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_155: "f32[1, s27, 8192]" = hidden_states_154.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_93: "f32[1, s27, 1]" = hidden_states_155.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_63: "f32[1, s27, 8192]" = hidden_states_155 - mean_93
        pow_32: "f32[1, s27, 8192]" = sub_63.pow(2)
        sub_63 = None
        variance_31: "f32[1, s27, 1]" = pow_32.mean(-1, keepdim=True)
        pow_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_64: "f32[1, s27, 8192]" = hidden_states_155 - mean_93
        hidden_states_155 = mean_93 = None
        add_156: "f32[1, s27, 1]" = variance_31 + 1e-05
        variance_31 = None
        rsqrt_31: "f32[1, s27, 1]" = torch.rsqrt(add_156)
        add_156 = None
        hidden_states_156: "f32[1, s27, 8192]" = sub_64 * rsqrt_31
        sub_64 = rsqrt_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_160: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_31_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_31_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_157: "f32[1, s27, 8192]" = to_160 * hidden_states_156
        to_160 = hidden_states_156 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_158: "f16[1, s27, 8192]" = hidden_states_157.to(torch.float16)
        hidden_states_157 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_217: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_158,
            l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_93: "f16[1, s27, 64, 128]" = linear_217.view((1, s27, -1, 128))
        linear_217 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_218: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_158,
            l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_93: "f16[1, s27, 64, 128]" = linear_218.view((1, s27, -1, 128))
        linear_218 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_219: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_158,
            l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_62: "f16[1, s27, 64, 128]" = linear_219.view((1, s27, -1, 128))
        linear_219 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_94: "f16[1, 64, s27, 128]" = query_states_93.transpose(1, 2)
        query_states_93 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_94: "f16[1, 64, s27, 128]" = key_states_93.transpose(1, 2)
        key_states_93 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_63: "f16[1, 64, s27, 128]" = value_states_62.transpose(1, 2)
        value_states_62 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_31: "f32[1, 64, s27, 128]" = query_states_94.float()
        query_states_94 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_31: "f32[1, 64, s27, 128]" = key_states_94.float()
        key_states_94 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_34: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_34: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_221: "f32[1, 64, s27, 128]" = q_31 * cos_34

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_62: "f32[1, 64, s27, 64]" = q_31[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_62: "f32[1, 64, s27, 64]" = q_31[(Ellipsis, slice(1, None, 2))]
        q_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_62: "f32[1, 64, s27, 64]" = -x2_62
        x2_62 = None
        stack_62: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_62, x1_62], dim=-1)
        neg_62 = x1_62 = None
        rot_x_62: "f32[1, 64, s27, 128]" = stack_62.flatten(-2)
        stack_62 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_222: "f32[1, 64, s27, 128]" = rot_x_62 * sin_34
        rot_x_62 = None
        q_embed_31: "f32[1, 64, s27, 128]" = mul_221 + mul_222
        mul_221 = mul_222 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_223: "f32[1, 64, s27, 128]" = k_31 * cos_34
        cos_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_63: "f32[1, 64, s27, 64]" = k_31[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_63: "f32[1, 64, s27, 64]" = k_31[(Ellipsis, slice(1, None, 2))]
        k_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_63: "f32[1, 64, s27, 64]" = -x2_63
        x2_63 = None
        stack_63: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_63, x1_63], dim=-1)
        neg_63 = x1_63 = None
        rot_x_63: "f32[1, 64, s27, 128]" = stack_63.flatten(-2)
        stack_63 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_224: "f32[1, 64, s27, 128]" = rot_x_63 * sin_34
        rot_x_63 = sin_34 = None
        k_embed_31: "f32[1, 64, s27, 128]" = mul_223 + mul_224
        mul_223 = mul_224 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_95: "f16[1, 64, s27, 128]" = q_embed_31.to(dtype=torch.float16)
        q_embed_31 = None
        key_states_95: "f16[1, 64, s27, 128]" = k_embed_31.to(dtype=torch.float16)
        k_embed_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_31: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_124: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_95,
                key_states_95,
                value_states_63,
                attn_mask=attention_mask_31,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_95 = key_states_95 = value_states_63 = attention_mask_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_128: "f16[1, s27, 64, 128]" = attn_output_124.transpose(1, 2)
        attn_output_124 = None
        attn_output_125: "f16[1, s27, 64, 128]" = transpose_128.contiguous()
        transpose_128 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_31: "f16[1, s27, 8192]" = attn_output_125.reshape(1, s27, -1)
        attn_output_125 = None
        attn_output_126: "f16[1, s27, 8192]" = reshape_31.contiguous()
        reshape_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_127: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_126,
            l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_126 = (
            l_self_modules_model_modules_layers_modules_31_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_221: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_158,
            l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_31: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_221)
        linear_221 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_222: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_158,
            l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_158 = (
            l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_225: "f16[1, s27, 22528]" = silu_31 * linear_222
        silu_31 = linear_222 = None
        down_proj_31: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_225,
            l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_225 = (
            l_self_modules_model_modules_layers_modules_31_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_159: "f16[1, s27, 8192]" = hidden_states_154 + attn_output_127
        hidden_states_154 = attn_output_127 = None
        hidden_states_159: "f16[1, s27, 8192]" = add_159 + down_proj_31
        add_159 = down_proj_31 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_160: "f32[1, s27, 8192]" = hidden_states_159.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_96: "f32[1, s27, 1]" = hidden_states_160.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_65: "f32[1, s27, 8192]" = hidden_states_160 - mean_96
        pow_33: "f32[1, s27, 8192]" = sub_65.pow(2)
        sub_65 = None
        variance_32: "f32[1, s27, 1]" = pow_33.mean(-1, keepdim=True)
        pow_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_66: "f32[1, s27, 8192]" = hidden_states_160 - mean_96
        hidden_states_160 = mean_96 = None
        add_161: "f32[1, s27, 1]" = variance_32 + 1e-05
        variance_32 = None
        rsqrt_32: "f32[1, s27, 1]" = torch.rsqrt(add_161)
        add_161 = None
        hidden_states_161: "f32[1, s27, 8192]" = sub_66 * rsqrt_32
        sub_66 = rsqrt_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_165: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_32_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_32_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_162: "f32[1, s27, 8192]" = to_165 * hidden_states_161
        to_165 = hidden_states_161 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_163: "f16[1, s27, 8192]" = hidden_states_162.to(torch.float16)
        hidden_states_162 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_224: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_163,
            l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_96: "f16[1, s27, 64, 128]" = linear_224.view((1, s27, -1, 128))
        linear_224 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_225: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_163,
            l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_96: "f16[1, s27, 64, 128]" = linear_225.view((1, s27, -1, 128))
        linear_225 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_226: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_163,
            l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_64: "f16[1, s27, 64, 128]" = linear_226.view((1, s27, -1, 128))
        linear_226 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_97: "f16[1, 64, s27, 128]" = query_states_96.transpose(1, 2)
        query_states_96 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_97: "f16[1, 64, s27, 128]" = key_states_96.transpose(1, 2)
        key_states_96 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_65: "f16[1, 64, s27, 128]" = value_states_64.transpose(1, 2)
        value_states_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_32: "f32[1, 64, s27, 128]" = query_states_97.float()
        query_states_97 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_32: "f32[1, 64, s27, 128]" = key_states_97.float()
        key_states_97 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_35: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_35: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_228: "f32[1, 64, s27, 128]" = q_32 * cos_35

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_64: "f32[1, 64, s27, 64]" = q_32[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_64: "f32[1, 64, s27, 64]" = q_32[(Ellipsis, slice(1, None, 2))]
        q_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_64: "f32[1, 64, s27, 64]" = -x2_64
        x2_64 = None
        stack_64: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_64, x1_64], dim=-1)
        neg_64 = x1_64 = None
        rot_x_64: "f32[1, 64, s27, 128]" = stack_64.flatten(-2)
        stack_64 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_229: "f32[1, 64, s27, 128]" = rot_x_64 * sin_35
        rot_x_64 = None
        q_embed_32: "f32[1, 64, s27, 128]" = mul_228 + mul_229
        mul_228 = mul_229 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_230: "f32[1, 64, s27, 128]" = k_32 * cos_35
        cos_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_65: "f32[1, 64, s27, 64]" = k_32[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_65: "f32[1, 64, s27, 64]" = k_32[(Ellipsis, slice(1, None, 2))]
        k_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_65: "f32[1, 64, s27, 64]" = -x2_65
        x2_65 = None
        stack_65: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_65, x1_65], dim=-1)
        neg_65 = x1_65 = None
        rot_x_65: "f32[1, 64, s27, 128]" = stack_65.flatten(-2)
        stack_65 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_231: "f32[1, 64, s27, 128]" = rot_x_65 * sin_35
        rot_x_65 = sin_35 = None
        k_embed_32: "f32[1, 64, s27, 128]" = mul_230 + mul_231
        mul_230 = mul_231 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_98: "f16[1, 64, s27, 128]" = q_embed_32.to(dtype=torch.float16)
        q_embed_32 = None
        key_states_98: "f16[1, 64, s27, 128]" = k_embed_32.to(dtype=torch.float16)
        k_embed_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_32: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_128: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_98,
                key_states_98,
                value_states_65,
                attn_mask=attention_mask_32,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_98 = key_states_98 = value_states_65 = attention_mask_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_132: "f16[1, s27, 64, 128]" = attn_output_128.transpose(1, 2)
        attn_output_128 = None
        attn_output_129: "f16[1, s27, 64, 128]" = transpose_132.contiguous()
        transpose_132 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_32: "f16[1, s27, 8192]" = attn_output_129.reshape(1, s27, -1)
        attn_output_129 = None
        attn_output_130: "f16[1, s27, 8192]" = reshape_32.contiguous()
        reshape_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_131: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_130,
            l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_130 = (
            l_self_modules_model_modules_layers_modules_32_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_228: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_163,
            l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_32: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_228)
        linear_228 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_229: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_163,
            l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_163 = (
            l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_232: "f16[1, s27, 22528]" = silu_32 * linear_229
        silu_32 = linear_229 = None
        down_proj_32: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_232,
            l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_232 = (
            l_self_modules_model_modules_layers_modules_32_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_164: "f16[1, s27, 8192]" = hidden_states_159 + attn_output_131
        hidden_states_159 = attn_output_131 = None
        hidden_states_164: "f16[1, s27, 8192]" = add_164 + down_proj_32
        add_164 = down_proj_32 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_165: "f32[1, s27, 8192]" = hidden_states_164.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_99: "f32[1, s27, 1]" = hidden_states_165.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_67: "f32[1, s27, 8192]" = hidden_states_165 - mean_99
        pow_34: "f32[1, s27, 8192]" = sub_67.pow(2)
        sub_67 = None
        variance_33: "f32[1, s27, 1]" = pow_34.mean(-1, keepdim=True)
        pow_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_68: "f32[1, s27, 8192]" = hidden_states_165 - mean_99
        hidden_states_165 = mean_99 = None
        add_166: "f32[1, s27, 1]" = variance_33 + 1e-05
        variance_33 = None
        rsqrt_33: "f32[1, s27, 1]" = torch.rsqrt(add_166)
        add_166 = None
        hidden_states_166: "f32[1, s27, 8192]" = sub_68 * rsqrt_33
        sub_68 = rsqrt_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_170: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_33_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_33_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_167: "f32[1, s27, 8192]" = to_170 * hidden_states_166
        to_170 = hidden_states_166 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_168: "f16[1, s27, 8192]" = hidden_states_167.to(torch.float16)
        hidden_states_167 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_231: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_168,
            l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_99: "f16[1, s27, 64, 128]" = linear_231.view((1, s27, -1, 128))
        linear_231 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_232: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_168,
            l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_99: "f16[1, s27, 64, 128]" = linear_232.view((1, s27, -1, 128))
        linear_232 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_233: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_168,
            l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_66: "f16[1, s27, 64, 128]" = linear_233.view((1, s27, -1, 128))
        linear_233 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_100: "f16[1, 64, s27, 128]" = query_states_99.transpose(1, 2)
        query_states_99 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_100: "f16[1, 64, s27, 128]" = key_states_99.transpose(1, 2)
        key_states_99 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_67: "f16[1, 64, s27, 128]" = value_states_66.transpose(1, 2)
        value_states_66 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_33: "f32[1, 64, s27, 128]" = query_states_100.float()
        query_states_100 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_33: "f32[1, 64, s27, 128]" = key_states_100.float()
        key_states_100 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_36: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_36: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_235: "f32[1, 64, s27, 128]" = q_33 * cos_36

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_66: "f32[1, 64, s27, 64]" = q_33[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_66: "f32[1, 64, s27, 64]" = q_33[(Ellipsis, slice(1, None, 2))]
        q_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_66: "f32[1, 64, s27, 64]" = -x2_66
        x2_66 = None
        stack_66: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_66, x1_66], dim=-1)
        neg_66 = x1_66 = None
        rot_x_66: "f32[1, 64, s27, 128]" = stack_66.flatten(-2)
        stack_66 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_236: "f32[1, 64, s27, 128]" = rot_x_66 * sin_36
        rot_x_66 = None
        q_embed_33: "f32[1, 64, s27, 128]" = mul_235 + mul_236
        mul_235 = mul_236 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_237: "f32[1, 64, s27, 128]" = k_33 * cos_36
        cos_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_67: "f32[1, 64, s27, 64]" = k_33[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_67: "f32[1, 64, s27, 64]" = k_33[(Ellipsis, slice(1, None, 2))]
        k_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_67: "f32[1, 64, s27, 64]" = -x2_67
        x2_67 = None
        stack_67: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_67, x1_67], dim=-1)
        neg_67 = x1_67 = None
        rot_x_67: "f32[1, 64, s27, 128]" = stack_67.flatten(-2)
        stack_67 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_238: "f32[1, 64, s27, 128]" = rot_x_67 * sin_36
        rot_x_67 = sin_36 = None
        k_embed_33: "f32[1, 64, s27, 128]" = mul_237 + mul_238
        mul_237 = mul_238 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_101: "f16[1, 64, s27, 128]" = q_embed_33.to(dtype=torch.float16)
        q_embed_33 = None
        key_states_101: "f16[1, 64, s27, 128]" = k_embed_33.to(dtype=torch.float16)
        k_embed_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_33: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_132: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_101,
                key_states_101,
                value_states_67,
                attn_mask=attention_mask_33,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_101 = key_states_101 = value_states_67 = attention_mask_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_136: "f16[1, s27, 64, 128]" = attn_output_132.transpose(1, 2)
        attn_output_132 = None
        attn_output_133: "f16[1, s27, 64, 128]" = transpose_136.contiguous()
        transpose_136 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_33: "f16[1, s27, 8192]" = attn_output_133.reshape(1, s27, -1)
        attn_output_133 = None
        attn_output_134: "f16[1, s27, 8192]" = reshape_33.contiguous()
        reshape_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_135: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_134,
            l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_134 = (
            l_self_modules_model_modules_layers_modules_33_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_235: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_168,
            l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_33: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_235)
        linear_235 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_236: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_168,
            l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_168 = (
            l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_239: "f16[1, s27, 22528]" = silu_33 * linear_236
        silu_33 = linear_236 = None
        down_proj_33: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_239,
            l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_239 = (
            l_self_modules_model_modules_layers_modules_33_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_169: "f16[1, s27, 8192]" = hidden_states_164 + attn_output_135
        hidden_states_164 = attn_output_135 = None
        hidden_states_169: "f16[1, s27, 8192]" = add_169 + down_proj_33
        add_169 = down_proj_33 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_170: "f32[1, s27, 8192]" = hidden_states_169.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_102: "f32[1, s27, 1]" = hidden_states_170.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_69: "f32[1, s27, 8192]" = hidden_states_170 - mean_102
        pow_35: "f32[1, s27, 8192]" = sub_69.pow(2)
        sub_69 = None
        variance_34: "f32[1, s27, 1]" = pow_35.mean(-1, keepdim=True)
        pow_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_70: "f32[1, s27, 8192]" = hidden_states_170 - mean_102
        hidden_states_170 = mean_102 = None
        add_171: "f32[1, s27, 1]" = variance_34 + 1e-05
        variance_34 = None
        rsqrt_34: "f32[1, s27, 1]" = torch.rsqrt(add_171)
        add_171 = None
        hidden_states_171: "f32[1, s27, 8192]" = sub_70 * rsqrt_34
        sub_70 = rsqrt_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_175: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_34_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_34_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_172: "f32[1, s27, 8192]" = to_175 * hidden_states_171
        to_175 = hidden_states_171 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_173: "f16[1, s27, 8192]" = hidden_states_172.to(torch.float16)
        hidden_states_172 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_238: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_173,
            l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_102: "f16[1, s27, 64, 128]" = linear_238.view((1, s27, -1, 128))
        linear_238 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_239: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_173,
            l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_102: "f16[1, s27, 64, 128]" = linear_239.view((1, s27, -1, 128))
        linear_239 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_240: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_173,
            l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_68: "f16[1, s27, 64, 128]" = linear_240.view((1, s27, -1, 128))
        linear_240 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_103: "f16[1, 64, s27, 128]" = query_states_102.transpose(1, 2)
        query_states_102 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_103: "f16[1, 64, s27, 128]" = key_states_102.transpose(1, 2)
        key_states_102 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_69: "f16[1, 64, s27, 128]" = value_states_68.transpose(1, 2)
        value_states_68 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_34: "f32[1, 64, s27, 128]" = query_states_103.float()
        query_states_103 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_34: "f32[1, 64, s27, 128]" = key_states_103.float()
        key_states_103 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_37: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_37: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_242: "f32[1, 64, s27, 128]" = q_34 * cos_37

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_68: "f32[1, 64, s27, 64]" = q_34[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_68: "f32[1, 64, s27, 64]" = q_34[(Ellipsis, slice(1, None, 2))]
        q_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_68: "f32[1, 64, s27, 64]" = -x2_68
        x2_68 = None
        stack_68: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_68, x1_68], dim=-1)
        neg_68 = x1_68 = None
        rot_x_68: "f32[1, 64, s27, 128]" = stack_68.flatten(-2)
        stack_68 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_243: "f32[1, 64, s27, 128]" = rot_x_68 * sin_37
        rot_x_68 = None
        q_embed_34: "f32[1, 64, s27, 128]" = mul_242 + mul_243
        mul_242 = mul_243 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_244: "f32[1, 64, s27, 128]" = k_34 * cos_37
        cos_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_69: "f32[1, 64, s27, 64]" = k_34[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_69: "f32[1, 64, s27, 64]" = k_34[(Ellipsis, slice(1, None, 2))]
        k_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_69: "f32[1, 64, s27, 64]" = -x2_69
        x2_69 = None
        stack_69: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_69, x1_69], dim=-1)
        neg_69 = x1_69 = None
        rot_x_69: "f32[1, 64, s27, 128]" = stack_69.flatten(-2)
        stack_69 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_245: "f32[1, 64, s27, 128]" = rot_x_69 * sin_37
        rot_x_69 = sin_37 = None
        k_embed_34: "f32[1, 64, s27, 128]" = mul_244 + mul_245
        mul_244 = mul_245 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_104: "f16[1, 64, s27, 128]" = q_embed_34.to(dtype=torch.float16)
        q_embed_34 = None
        key_states_104: "f16[1, 64, s27, 128]" = k_embed_34.to(dtype=torch.float16)
        k_embed_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_34: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_136: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_104,
                key_states_104,
                value_states_69,
                attn_mask=attention_mask_34,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_104 = key_states_104 = value_states_69 = attention_mask_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_140: "f16[1, s27, 64, 128]" = attn_output_136.transpose(1, 2)
        attn_output_136 = None
        attn_output_137: "f16[1, s27, 64, 128]" = transpose_140.contiguous()
        transpose_140 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_34: "f16[1, s27, 8192]" = attn_output_137.reshape(1, s27, -1)
        attn_output_137 = None
        attn_output_138: "f16[1, s27, 8192]" = reshape_34.contiguous()
        reshape_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_139: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_138,
            l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_138 = (
            l_self_modules_model_modules_layers_modules_34_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_242: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_173,
            l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_34: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_242)
        linear_242 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_243: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_173,
            l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_173 = (
            l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_246: "f16[1, s27, 22528]" = silu_34 * linear_243
        silu_34 = linear_243 = None
        down_proj_34: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_246,
            l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_246 = (
            l_self_modules_model_modules_layers_modules_34_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_174: "f16[1, s27, 8192]" = hidden_states_169 + attn_output_139
        hidden_states_169 = attn_output_139 = None
        hidden_states_174: "f16[1, s27, 8192]" = add_174 + down_proj_34
        add_174 = down_proj_34 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_175: "f32[1, s27, 8192]" = hidden_states_174.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_105: "f32[1, s27, 1]" = hidden_states_175.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_71: "f32[1, s27, 8192]" = hidden_states_175 - mean_105
        pow_36: "f32[1, s27, 8192]" = sub_71.pow(2)
        sub_71 = None
        variance_35: "f32[1, s27, 1]" = pow_36.mean(-1, keepdim=True)
        pow_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_72: "f32[1, s27, 8192]" = hidden_states_175 - mean_105
        hidden_states_175 = mean_105 = None
        add_176: "f32[1, s27, 1]" = variance_35 + 1e-05
        variance_35 = None
        rsqrt_35: "f32[1, s27, 1]" = torch.rsqrt(add_176)
        add_176 = None
        hidden_states_176: "f32[1, s27, 8192]" = sub_72 * rsqrt_35
        sub_72 = rsqrt_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_180: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_35_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_35_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_177: "f32[1, s27, 8192]" = to_180 * hidden_states_176
        to_180 = hidden_states_176 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_178: "f16[1, s27, 8192]" = hidden_states_177.to(torch.float16)
        hidden_states_177 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_245: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_178,
            l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_105: "f16[1, s27, 64, 128]" = linear_245.view((1, s27, -1, 128))
        linear_245 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_246: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_178,
            l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_105: "f16[1, s27, 64, 128]" = linear_246.view((1, s27, -1, 128))
        linear_246 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_247: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_178,
            l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_70: "f16[1, s27, 64, 128]" = linear_247.view((1, s27, -1, 128))
        linear_247 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_106: "f16[1, 64, s27, 128]" = query_states_105.transpose(1, 2)
        query_states_105 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_106: "f16[1, 64, s27, 128]" = key_states_105.transpose(1, 2)
        key_states_105 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_71: "f16[1, 64, s27, 128]" = value_states_70.transpose(1, 2)
        value_states_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_35: "f32[1, 64, s27, 128]" = query_states_106.float()
        query_states_106 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_35: "f32[1, 64, s27, 128]" = key_states_106.float()
        key_states_106 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_38: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_38: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_249: "f32[1, 64, s27, 128]" = q_35 * cos_38

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_70: "f32[1, 64, s27, 64]" = q_35[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_70: "f32[1, 64, s27, 64]" = q_35[(Ellipsis, slice(1, None, 2))]
        q_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_70: "f32[1, 64, s27, 64]" = -x2_70
        x2_70 = None
        stack_70: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_70, x1_70], dim=-1)
        neg_70 = x1_70 = None
        rot_x_70: "f32[1, 64, s27, 128]" = stack_70.flatten(-2)
        stack_70 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_250: "f32[1, 64, s27, 128]" = rot_x_70 * sin_38
        rot_x_70 = None
        q_embed_35: "f32[1, 64, s27, 128]" = mul_249 + mul_250
        mul_249 = mul_250 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_251: "f32[1, 64, s27, 128]" = k_35 * cos_38
        cos_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_71: "f32[1, 64, s27, 64]" = k_35[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_71: "f32[1, 64, s27, 64]" = k_35[(Ellipsis, slice(1, None, 2))]
        k_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_71: "f32[1, 64, s27, 64]" = -x2_71
        x2_71 = None
        stack_71: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_71, x1_71], dim=-1)
        neg_71 = x1_71 = None
        rot_x_71: "f32[1, 64, s27, 128]" = stack_71.flatten(-2)
        stack_71 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_252: "f32[1, 64, s27, 128]" = rot_x_71 * sin_38
        rot_x_71 = sin_38 = None
        k_embed_35: "f32[1, 64, s27, 128]" = mul_251 + mul_252
        mul_251 = mul_252 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_107: "f16[1, 64, s27, 128]" = q_embed_35.to(dtype=torch.float16)
        q_embed_35 = None
        key_states_107: "f16[1, 64, s27, 128]" = k_embed_35.to(dtype=torch.float16)
        k_embed_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_35: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_140: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_107,
                key_states_107,
                value_states_71,
                attn_mask=attention_mask_35,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_107 = key_states_107 = value_states_71 = attention_mask_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_144: "f16[1, s27, 64, 128]" = attn_output_140.transpose(1, 2)
        attn_output_140 = None
        attn_output_141: "f16[1, s27, 64, 128]" = transpose_144.contiguous()
        transpose_144 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_35: "f16[1, s27, 8192]" = attn_output_141.reshape(1, s27, -1)
        attn_output_141 = None
        attn_output_142: "f16[1, s27, 8192]" = reshape_35.contiguous()
        reshape_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_143: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_142,
            l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_142 = (
            l_self_modules_model_modules_layers_modules_35_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_249: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_178,
            l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_35: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_249)
        linear_249 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_250: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_178,
            l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_178 = (
            l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_253: "f16[1, s27, 22528]" = silu_35 * linear_250
        silu_35 = linear_250 = None
        down_proj_35: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_253,
            l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_253 = (
            l_self_modules_model_modules_layers_modules_35_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_179: "f16[1, s27, 8192]" = hidden_states_174 + attn_output_143
        hidden_states_174 = attn_output_143 = None
        hidden_states_179: "f16[1, s27, 8192]" = add_179 + down_proj_35
        add_179 = down_proj_35 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_180: "f32[1, s27, 8192]" = hidden_states_179.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_108: "f32[1, s27, 1]" = hidden_states_180.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_73: "f32[1, s27, 8192]" = hidden_states_180 - mean_108
        pow_37: "f32[1, s27, 8192]" = sub_73.pow(2)
        sub_73 = None
        variance_36: "f32[1, s27, 1]" = pow_37.mean(-1, keepdim=True)
        pow_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_74: "f32[1, s27, 8192]" = hidden_states_180 - mean_108
        hidden_states_180 = mean_108 = None
        add_181: "f32[1, s27, 1]" = variance_36 + 1e-05
        variance_36 = None
        rsqrt_36: "f32[1, s27, 1]" = torch.rsqrt(add_181)
        add_181 = None
        hidden_states_181: "f32[1, s27, 8192]" = sub_74 * rsqrt_36
        sub_74 = rsqrt_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_185: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_36_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_36_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_182: "f32[1, s27, 8192]" = to_185 * hidden_states_181
        to_185 = hidden_states_181 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_183: "f16[1, s27, 8192]" = hidden_states_182.to(torch.float16)
        hidden_states_182 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_252: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_183,
            l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_108: "f16[1, s27, 64, 128]" = linear_252.view((1, s27, -1, 128))
        linear_252 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_253: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_183,
            l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_108: "f16[1, s27, 64, 128]" = linear_253.view((1, s27, -1, 128))
        linear_253 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_254: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_183,
            l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_72: "f16[1, s27, 64, 128]" = linear_254.view((1, s27, -1, 128))
        linear_254 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_109: "f16[1, 64, s27, 128]" = query_states_108.transpose(1, 2)
        query_states_108 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_109: "f16[1, 64, s27, 128]" = key_states_108.transpose(1, 2)
        key_states_108 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_73: "f16[1, 64, s27, 128]" = value_states_72.transpose(1, 2)
        value_states_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_36: "f32[1, 64, s27, 128]" = query_states_109.float()
        query_states_109 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_36: "f32[1, 64, s27, 128]" = key_states_109.float()
        key_states_109 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_39: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_39: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_256: "f32[1, 64, s27, 128]" = q_36 * cos_39

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_72: "f32[1, 64, s27, 64]" = q_36[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_72: "f32[1, 64, s27, 64]" = q_36[(Ellipsis, slice(1, None, 2))]
        q_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_72: "f32[1, 64, s27, 64]" = -x2_72
        x2_72 = None
        stack_72: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_72, x1_72], dim=-1)
        neg_72 = x1_72 = None
        rot_x_72: "f32[1, 64, s27, 128]" = stack_72.flatten(-2)
        stack_72 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_257: "f32[1, 64, s27, 128]" = rot_x_72 * sin_39
        rot_x_72 = None
        q_embed_36: "f32[1, 64, s27, 128]" = mul_256 + mul_257
        mul_256 = mul_257 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_258: "f32[1, 64, s27, 128]" = k_36 * cos_39
        cos_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_73: "f32[1, 64, s27, 64]" = k_36[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_73: "f32[1, 64, s27, 64]" = k_36[(Ellipsis, slice(1, None, 2))]
        k_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_73: "f32[1, 64, s27, 64]" = -x2_73
        x2_73 = None
        stack_73: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_73, x1_73], dim=-1)
        neg_73 = x1_73 = None
        rot_x_73: "f32[1, 64, s27, 128]" = stack_73.flatten(-2)
        stack_73 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_259: "f32[1, 64, s27, 128]" = rot_x_73 * sin_39
        rot_x_73 = sin_39 = None
        k_embed_36: "f32[1, 64, s27, 128]" = mul_258 + mul_259
        mul_258 = mul_259 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_110: "f16[1, 64, s27, 128]" = q_embed_36.to(dtype=torch.float16)
        q_embed_36 = None
        key_states_110: "f16[1, 64, s27, 128]" = k_embed_36.to(dtype=torch.float16)
        k_embed_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_36: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_144: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_110,
                key_states_110,
                value_states_73,
                attn_mask=attention_mask_36,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_110 = key_states_110 = value_states_73 = attention_mask_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_148: "f16[1, s27, 64, 128]" = attn_output_144.transpose(1, 2)
        attn_output_144 = None
        attn_output_145: "f16[1, s27, 64, 128]" = transpose_148.contiguous()
        transpose_148 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_36: "f16[1, s27, 8192]" = attn_output_145.reshape(1, s27, -1)
        attn_output_145 = None
        attn_output_146: "f16[1, s27, 8192]" = reshape_36.contiguous()
        reshape_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_147: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_146,
            l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_146 = (
            l_self_modules_model_modules_layers_modules_36_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_256: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_183,
            l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_36: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_256)
        linear_256 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_257: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_183,
            l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_183 = (
            l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_260: "f16[1, s27, 22528]" = silu_36 * linear_257
        silu_36 = linear_257 = None
        down_proj_36: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_260,
            l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_260 = (
            l_self_modules_model_modules_layers_modules_36_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_184: "f16[1, s27, 8192]" = hidden_states_179 + attn_output_147
        hidden_states_179 = attn_output_147 = None
        hidden_states_184: "f16[1, s27, 8192]" = add_184 + down_proj_36
        add_184 = down_proj_36 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_185: "f32[1, s27, 8192]" = hidden_states_184.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_111: "f32[1, s27, 1]" = hidden_states_185.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_75: "f32[1, s27, 8192]" = hidden_states_185 - mean_111
        pow_38: "f32[1, s27, 8192]" = sub_75.pow(2)
        sub_75 = None
        variance_37: "f32[1, s27, 1]" = pow_38.mean(-1, keepdim=True)
        pow_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_76: "f32[1, s27, 8192]" = hidden_states_185 - mean_111
        hidden_states_185 = mean_111 = None
        add_186: "f32[1, s27, 1]" = variance_37 + 1e-05
        variance_37 = None
        rsqrt_37: "f32[1, s27, 1]" = torch.rsqrt(add_186)
        add_186 = None
        hidden_states_186: "f32[1, s27, 8192]" = sub_76 * rsqrt_37
        sub_76 = rsqrt_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_190: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_37_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_37_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_187: "f32[1, s27, 8192]" = to_190 * hidden_states_186
        to_190 = hidden_states_186 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_188: "f16[1, s27, 8192]" = hidden_states_187.to(torch.float16)
        hidden_states_187 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_259: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_188,
            l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_111: "f16[1, s27, 64, 128]" = linear_259.view((1, s27, -1, 128))
        linear_259 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_260: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_188,
            l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_111: "f16[1, s27, 64, 128]" = linear_260.view((1, s27, -1, 128))
        linear_260 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_261: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_188,
            l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_74: "f16[1, s27, 64, 128]" = linear_261.view((1, s27, -1, 128))
        linear_261 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_112: "f16[1, 64, s27, 128]" = query_states_111.transpose(1, 2)
        query_states_111 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_112: "f16[1, 64, s27, 128]" = key_states_111.transpose(1, 2)
        key_states_111 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_75: "f16[1, 64, s27, 128]" = value_states_74.transpose(1, 2)
        value_states_74 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_37: "f32[1, 64, s27, 128]" = query_states_112.float()
        query_states_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_37: "f32[1, 64, s27, 128]" = key_states_112.float()
        key_states_112 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_40: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_40: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_263: "f32[1, 64, s27, 128]" = q_37 * cos_40

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_74: "f32[1, 64, s27, 64]" = q_37[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_74: "f32[1, 64, s27, 64]" = q_37[(Ellipsis, slice(1, None, 2))]
        q_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_74: "f32[1, 64, s27, 64]" = -x2_74
        x2_74 = None
        stack_74: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_74, x1_74], dim=-1)
        neg_74 = x1_74 = None
        rot_x_74: "f32[1, 64, s27, 128]" = stack_74.flatten(-2)
        stack_74 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_264: "f32[1, 64, s27, 128]" = rot_x_74 * sin_40
        rot_x_74 = None
        q_embed_37: "f32[1, 64, s27, 128]" = mul_263 + mul_264
        mul_263 = mul_264 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_265: "f32[1, 64, s27, 128]" = k_37 * cos_40
        cos_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_75: "f32[1, 64, s27, 64]" = k_37[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_75: "f32[1, 64, s27, 64]" = k_37[(Ellipsis, slice(1, None, 2))]
        k_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_75: "f32[1, 64, s27, 64]" = -x2_75
        x2_75 = None
        stack_75: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_75, x1_75], dim=-1)
        neg_75 = x1_75 = None
        rot_x_75: "f32[1, 64, s27, 128]" = stack_75.flatten(-2)
        stack_75 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_266: "f32[1, 64, s27, 128]" = rot_x_75 * sin_40
        rot_x_75 = sin_40 = None
        k_embed_37: "f32[1, 64, s27, 128]" = mul_265 + mul_266
        mul_265 = mul_266 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_113: "f16[1, 64, s27, 128]" = q_embed_37.to(dtype=torch.float16)
        q_embed_37 = None
        key_states_113: "f16[1, 64, s27, 128]" = k_embed_37.to(dtype=torch.float16)
        k_embed_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_37: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_148: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_113,
                key_states_113,
                value_states_75,
                attn_mask=attention_mask_37,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_113 = key_states_113 = value_states_75 = attention_mask_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_152: "f16[1, s27, 64, 128]" = attn_output_148.transpose(1, 2)
        attn_output_148 = None
        attn_output_149: "f16[1, s27, 64, 128]" = transpose_152.contiguous()
        transpose_152 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_37: "f16[1, s27, 8192]" = attn_output_149.reshape(1, s27, -1)
        attn_output_149 = None
        attn_output_150: "f16[1, s27, 8192]" = reshape_37.contiguous()
        reshape_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_151: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_150,
            l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_150 = (
            l_self_modules_model_modules_layers_modules_37_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_263: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_188,
            l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_37: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_263)
        linear_263 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_264: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_188,
            l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_188 = (
            l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_267: "f16[1, s27, 22528]" = silu_37 * linear_264
        silu_37 = linear_264 = None
        down_proj_37: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_267,
            l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_267 = (
            l_self_modules_model_modules_layers_modules_37_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_189: "f16[1, s27, 8192]" = hidden_states_184 + attn_output_151
        hidden_states_184 = attn_output_151 = None
        hidden_states_189: "f16[1, s27, 8192]" = add_189 + down_proj_37
        add_189 = down_proj_37 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_190: "f32[1, s27, 8192]" = hidden_states_189.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_114: "f32[1, s27, 1]" = hidden_states_190.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_77: "f32[1, s27, 8192]" = hidden_states_190 - mean_114
        pow_39: "f32[1, s27, 8192]" = sub_77.pow(2)
        sub_77 = None
        variance_38: "f32[1, s27, 1]" = pow_39.mean(-1, keepdim=True)
        pow_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_78: "f32[1, s27, 8192]" = hidden_states_190 - mean_114
        hidden_states_190 = mean_114 = None
        add_191: "f32[1, s27, 1]" = variance_38 + 1e-05
        variance_38 = None
        rsqrt_38: "f32[1, s27, 1]" = torch.rsqrt(add_191)
        add_191 = None
        hidden_states_191: "f32[1, s27, 8192]" = sub_78 * rsqrt_38
        sub_78 = rsqrt_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_195: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_38_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_38_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_192: "f32[1, s27, 8192]" = to_195 * hidden_states_191
        to_195 = hidden_states_191 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_193: "f16[1, s27, 8192]" = hidden_states_192.to(torch.float16)
        hidden_states_192 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_266: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_193,
            l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_114: "f16[1, s27, 64, 128]" = linear_266.view((1, s27, -1, 128))
        linear_266 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_267: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_193,
            l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_114: "f16[1, s27, 64, 128]" = linear_267.view((1, s27, -1, 128))
        linear_267 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_268: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_193,
            l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_76: "f16[1, s27, 64, 128]" = linear_268.view((1, s27, -1, 128))
        linear_268 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_115: "f16[1, 64, s27, 128]" = query_states_114.transpose(1, 2)
        query_states_114 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_115: "f16[1, 64, s27, 128]" = key_states_114.transpose(1, 2)
        key_states_114 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_77: "f16[1, 64, s27, 128]" = value_states_76.transpose(1, 2)
        value_states_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_38: "f32[1, 64, s27, 128]" = query_states_115.float()
        query_states_115 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_38: "f32[1, 64, s27, 128]" = key_states_115.float()
        key_states_115 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_41: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_41: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_270: "f32[1, 64, s27, 128]" = q_38 * cos_41

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_76: "f32[1, 64, s27, 64]" = q_38[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_76: "f32[1, 64, s27, 64]" = q_38[(Ellipsis, slice(1, None, 2))]
        q_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_76: "f32[1, 64, s27, 64]" = -x2_76
        x2_76 = None
        stack_76: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_76, x1_76], dim=-1)
        neg_76 = x1_76 = None
        rot_x_76: "f32[1, 64, s27, 128]" = stack_76.flatten(-2)
        stack_76 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_271: "f32[1, 64, s27, 128]" = rot_x_76 * sin_41
        rot_x_76 = None
        q_embed_38: "f32[1, 64, s27, 128]" = mul_270 + mul_271
        mul_270 = mul_271 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_272: "f32[1, 64, s27, 128]" = k_38 * cos_41
        cos_41 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_77: "f32[1, 64, s27, 64]" = k_38[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_77: "f32[1, 64, s27, 64]" = k_38[(Ellipsis, slice(1, None, 2))]
        k_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_77: "f32[1, 64, s27, 64]" = -x2_77
        x2_77 = None
        stack_77: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_77, x1_77], dim=-1)
        neg_77 = x1_77 = None
        rot_x_77: "f32[1, 64, s27, 128]" = stack_77.flatten(-2)
        stack_77 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_273: "f32[1, 64, s27, 128]" = rot_x_77 * sin_41
        rot_x_77 = sin_41 = None
        k_embed_38: "f32[1, 64, s27, 128]" = mul_272 + mul_273
        mul_272 = mul_273 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_116: "f16[1, 64, s27, 128]" = q_embed_38.to(dtype=torch.float16)
        q_embed_38 = None
        key_states_116: "f16[1, 64, s27, 128]" = k_embed_38.to(dtype=torch.float16)
        k_embed_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_38: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_152: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_116,
                key_states_116,
                value_states_77,
                attn_mask=attention_mask_38,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_116 = key_states_116 = value_states_77 = attention_mask_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_156: "f16[1, s27, 64, 128]" = attn_output_152.transpose(1, 2)
        attn_output_152 = None
        attn_output_153: "f16[1, s27, 64, 128]" = transpose_156.contiguous()
        transpose_156 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_38: "f16[1, s27, 8192]" = attn_output_153.reshape(1, s27, -1)
        attn_output_153 = None
        attn_output_154: "f16[1, s27, 8192]" = reshape_38.contiguous()
        reshape_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_155: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_154,
            l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_154 = (
            l_self_modules_model_modules_layers_modules_38_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_270: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_193,
            l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_38: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_270)
        linear_270 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_271: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_193,
            l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_193 = (
            l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_274: "f16[1, s27, 22528]" = silu_38 * linear_271
        silu_38 = linear_271 = None
        down_proj_38: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_274,
            l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_274 = (
            l_self_modules_model_modules_layers_modules_38_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_194: "f16[1, s27, 8192]" = hidden_states_189 + attn_output_155
        hidden_states_189 = attn_output_155 = None
        hidden_states_194: "f16[1, s27, 8192]" = add_194 + down_proj_38
        add_194 = down_proj_38 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_195: "f32[1, s27, 8192]" = hidden_states_194.to(torch.float32)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_117: "f32[1, s27, 1]" = hidden_states_195.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_79: "f32[1, s27, 8192]" = hidden_states_195 - mean_117
        pow_40: "f32[1, s27, 8192]" = sub_79.pow(2)
        sub_79 = None
        variance_39: "f32[1, s27, 1]" = pow_40.mean(-1, keepdim=True)
        pow_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_80: "f32[1, s27, 8192]" = hidden_states_195 - mean_117
        hidden_states_195 = mean_117 = None
        add_196: "f32[1, s27, 1]" = variance_39 + 1e-05
        variance_39 = None
        rsqrt_39: "f32[1, s27, 1]" = torch.rsqrt(add_196)
        add_196 = None
        hidden_states_196: "f32[1, s27, 8192]" = sub_80 * rsqrt_39
        sub_80 = rsqrt_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_200: "f32[8192]" = (
            l_self_modules_model_modules_layers_modules_39_modules_input_layernorm_parameters_weight_.to(
                torch.float32
            )
        )
        l_self_modules_model_modules_layers_modules_39_modules_input_layernorm_parameters_weight_ = (
            None
        )
        hidden_states_197: "f32[1, s27, 8192]" = to_200 * hidden_states_196
        to_200 = hidden_states_196 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_198: "f16[1, s27, 8192]" = hidden_states_197.to(torch.float16)
        hidden_states_197 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_273: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_198,
            l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_q_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_q_proj_parameters_weight_ = (
            None
        )
        query_states_117: "f16[1, s27, 64, 128]" = linear_273.view((1, s27, -1, 128))
        linear_273 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_274: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_198,
            l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_k_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_k_proj_parameters_weight_ = (
            None
        )
        key_states_117: "f16[1, s27, 64, 128]" = linear_274.view((1, s27, -1, 128))
        linear_274 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_275: "f16[1, s27, 8192]" = torch._C._nn.linear(
            hidden_states_198,
            l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_v_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_v_proj_parameters_weight_ = (
            None
        )
        value_states_78: "f16[1, s27, 64, 128]" = linear_275.view((1, s27, -1, 128))
        linear_275 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_118: "f16[1, 64, s27, 128]" = query_states_117.transpose(1, 2)
        query_states_117 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_118: "f16[1, 64, s27, 128]" = key_states_117.transpose(1, 2)
        key_states_117 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_79: "f16[1, 64, s27, 128]" = value_states_78.transpose(1, 2)
        value_states_78 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_39: "f32[1, 64, s27, 128]" = query_states_118.float()
        query_states_118 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_39: "f32[1, 64, s27, 128]" = key_states_118.float()
        key_states_118 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_42: "f16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        cos_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_42: "f16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        sin_2 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_277: "f32[1, 64, s27, 128]" = q_39 * cos_42

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_78: "f32[1, 64, s27, 64]" = q_39[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_78: "f32[1, 64, s27, 64]" = q_39[(Ellipsis, slice(1, None, 2))]
        q_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_78: "f32[1, 64, s27, 64]" = -x2_78
        x2_78 = None
        stack_78: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_78, x1_78], dim=-1)
        neg_78 = x1_78 = None
        rot_x_78: "f32[1, 64, s27, 128]" = stack_78.flatten(-2)
        stack_78 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_278: "f32[1, 64, s27, 128]" = rot_x_78 * sin_42
        rot_x_78 = None
        q_embed_39: "f32[1, 64, s27, 128]" = mul_277 + mul_278
        mul_277 = mul_278 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_279: "f32[1, 64, s27, 128]" = k_39 * cos_42
        cos_42 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_79: "f32[1, 64, s27, 64]" = k_39[(Ellipsis, slice(None, None, 2))]

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_79: "f32[1, 64, s27, 64]" = k_39[(Ellipsis, slice(1, None, 2))]
        k_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_79: "f32[1, 64, s27, 64]" = -x2_79
        x2_79 = None
        stack_79: "f32[1, 64, s27, 64, 2]" = torch.stack([neg_79, x1_79], dim=-1)
        neg_79 = x1_79 = None
        rot_x_79: "f32[1, 64, s27, 128]" = stack_79.flatten(-2)
        stack_79 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_280: "f32[1, 64, s27, 128]" = rot_x_79 * sin_42
        rot_x_79 = sin_42 = None
        k_embed_39: "f32[1, 64, s27, 128]" = mul_279 + mul_280
        mul_279 = mul_280 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_119: "f16[1, 64, s27, 128]" = q_embed_39.to(dtype=torch.float16)
        q_embed_39 = None
        key_states_119: "f16[1, 64, s27, 128]" = k_embed_39.to(dtype=torch.float16)
        k_embed_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_39: "b8[1, 1, s27, s27]" = causal_mask[
            (
                slice(None, None, None),
                slice(None, None, None),
                slice(None, None, None),
                slice(None, s27, None),
            )
        ]
        causal_mask = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_156: "f16[1, 64, s27, 128]" = (
            torch._C._nn.scaled_dot_product_attention(
                query_states_119,
                key_states_119,
                value_states_79,
                attn_mask=attention_mask_39,
                dropout_p=0.0,
                scale=0.08838834764831845,
                is_causal=False,
            )
        )
        query_states_119 = key_states_119 = value_states_79 = attention_mask_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_160: "f16[1, s27, 64, 128]" = attn_output_156.transpose(1, 2)
        attn_output_156 = None
        attn_output_157: "f16[1, s27, 64, 128]" = transpose_160.contiguous()
        transpose_160 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_39: "f16[1, s27, 8192]" = attn_output_157.reshape(1, s27, -1)
        attn_output_157 = s27 = None
        attn_output_158: "f16[1, s27, 8192]" = reshape_39.contiguous()
        reshape_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_159: "f16[1, s27, 8192]" = torch._C._nn.linear(
            attn_output_158,
            l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_,
            None,
        )
        attn_output_158 = (
            l_self_modules_model_modules_layers_modules_39_modules_self_attn_modules_o_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_277: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_198,
            l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_gate_proj_parameters_weight_,
            None,
        )
        l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_gate_proj_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_39: "f16[1, s27, 22528]" = torch.nn.functional.silu(linear_277)
        linear_277 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_278: "f16[1, s27, 22528]" = torch._C._nn.linear(
            hidden_states_198,
            l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_up_proj_parameters_weight_,
            None,
        )
        hidden_states_198 = (
            l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_up_proj_parameters_weight_
        ) = None
        mul_281: "f16[1, s27, 22528]" = silu_39 * linear_278
        silu_39 = linear_278 = None
        down_proj_39: "f16[1, s27, 8192]" = torch._C._nn.linear(
            mul_281,
            l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_,
            None,
        )
        mul_281 = (
            l_self_modules_model_modules_layers_modules_39_modules_mlp_modules_down_proj_parameters_weight_
        ) = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_199: "f16[1, s27, 8192]" = hidden_states_194 + attn_output_159
        hidden_states_194 = attn_output_159 = None
        hidden_states_199: "f16[1, s27, 8192]" = add_199 + down_proj_39
        add_199 = down_proj_39 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_200: "f32[1, s27, 8192]" = hidden_states_199.to(torch.float32)
        hidden_states_199 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_120: "f32[1, s27, 1]" = hidden_states_200.mean(-1, keepdim=True)

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_81: "f32[1, s27, 8192]" = hidden_states_200 - mean_120
        pow_41: "f32[1, s27, 8192]" = sub_81.pow(2)
        sub_81 = None
        variance_40: "f32[1, s27, 1]" = pow_41.mean(-1, keepdim=True)
        pow_41 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_82: "f32[1, s27, 8192]" = hidden_states_200 - mean_120
        hidden_states_200 = mean_120 = None
        add_201: "f32[1, s27, 1]" = variance_40 + 1e-05
        variance_40 = None
        rsqrt_40: "f32[1, s27, 1]" = torch.rsqrt(add_201)
        add_201 = None
        hidden_states_201: "f32[1, s27, 8192]" = sub_82 * rsqrt_40
        sub_82 = rsqrt_40 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_205: "f32[8192]" = l_self_modules_model_modules_norm_parameters_weight_.to(
            torch.float32
        )
        l_self_modules_model_modules_norm_parameters_weight_ = None
        hidden_states_202: "f32[1, s27, 8192]" = to_205 * hidden_states_201
        to_205 = hidden_states_201 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_203: "f16[1, s27, 8192]" = hidden_states_202.to(torch.float16)
        hidden_states_202 = None

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:518 in forward, code: logits = self.lm_head(hidden_states[:, slice_indices, :])
        getitem_980: "f16[1, s27, 8192]" = hidden_states_203[
            (slice(None, None, None), slice(0, None, None), slice(None, None, None))
        ]
        hidden_states_203 = None
        logits: "f16[1, s27, 256000]" = torch._C._nn.linear(
            getitem_980,
            l_self_modules_model_modules_embed_tokens_parameters_weight_,
            None,
        )
        getitem_980 = l_self_modules_model_modules_embed_tokens_parameters_weight_ = (
            None
        )

        # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:519 in forward, code: logits = logits * self.logit_scale  # main diff from Llama
        logits_1: "f16[1, s27, 256000]" = logits * 0.0625
        logits = None
        return (logits_1,)
