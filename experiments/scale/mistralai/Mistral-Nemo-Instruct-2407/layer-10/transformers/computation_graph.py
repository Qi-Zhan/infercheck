class GraphModule(torch.nn.Module):
    def forward(self, s27: "Sym(s27)", L_kwargs_input_ids_: "i64[1, s27]", L_self_modules_embed_tokens_parameters_weight_: "bf16[131072, 5120]", s70: "Sym(s27)", L_kwargs_position_ids_: "i64[1, s27]", L_self_modules_rotary_emb_buffers_inv_freq_: "f32[64]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[4096, 5120]", L_self_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[1024, 5120]", L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[5120, 4096]", L_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_: "bf16[5120]", L_self_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_: "bf16[14336, 5120]", L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_: "bf16[5120, 14336]", L_self_modules_norm_parameters_weight_: "bf16[5120]"):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_self_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:341 in forward, code: inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds: "bf16[1, s27, 5120]" = torch.nn.functional.embedding(l_kwargs_input_ids_, l_self_modules_embed_tokens_parameters_weight_, None, None, 2.0, False, False);  l_kwargs_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:348 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s27]" = torch.arange(0, s27, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_11: "i64[1, 1]" = l_kwargs_position_ids_[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_11 - 1;  getitem_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s27]" = torch.diff(l_kwargs_position_ids_, prepend = first_dummy_value, dim = -1);  first_dummy_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s27]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s27]" = ne.cumsum(-1);  ne = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s27]" = torch.arange(s27, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s27]" = kv_arange;  kv_arange = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:386 in sdpa_mask_recent_torch, code: batch_arange = torch.arange(batch_size, device=cache_position.device)
        batch_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:387 in sdpa_mask_recent_torch, code: head_arange = torch.arange(1, device=cache_position.device)
        head_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child: "i64[]" = torch._functorch.predispatch._add_batch_dim(batch_arange, 0, 1);  batch_arange = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_1 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_1 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_1 = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_1: "i64[]" = torch._functorch.predispatch._add_batch_dim(head_arange, 0, 2);  head_arange = child_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_2 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_2 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_2 = torch._functorch.predispatch._vmap_increment_nesting(s27, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._functorch.predispatch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._functorch.predispatch._vmap_increment_nesting(s27, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._functorch.predispatch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype = torch.bool)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to: "b8[]" = le.to(device(type='cpu'));  le = None
        result_1: "b8[]" = result.__and__(to);  result = to = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:99 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2]);  child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3]);  packed_sequence_mask = child = child_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1);  index = index_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = eq.to(device(type='cpu'));  eq = None
        result_2: "b8[]" = result_1.__and__(to_1);  result_1 = to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[s27]" = torch._functorch.predispatch._remove_batch_dim(result_2, 4, s27, 0);  result_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs, 3, s27, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_1, 2, 1, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_2, 1, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:293 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        getitem_16: "f32[1, 64, 1]" = l_self_modules_rotary_emb_buffers_inv_freq_[(None, slice(None, None, None), None)];  l_self_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 64, 1]" = getitem_16.float();  getitem_16 = None
        expand: "f32[1, 64, 1]" = float_1.expand(1, -1, 1);  float_1 = None
        inv_freq_expanded: "f32[1, 64, 1]" = expand.to(device(type='cpu'));  expand = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:294 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s27]" = l_kwargs_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s27]" = getitem_19.float();  getitem_19 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:298 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 64, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[1, 1, s27]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 64, s27]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[1, s27, 64]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:299 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[1, s27, 128]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:300 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s27, 128]" = emb.cos()
        cos_1: "f32[1, s27, 128]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:301 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s27, 128]" = emb.sin();  emb = None
        sin_1: "f32[1, s27, 128]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:303 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "bf16[1, s27, 128]" = cos_1.to(dtype = torch.bfloat16);  cos_1 = None
        sin_2: "bf16[1, s27, 128]" = sin_1.to(dtype = torch.bfloat16);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states: "f32[1, s27, 5120]" = inputs_embeds.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_1: "f32[1, s27, 5120]" = hidden_states.pow(2)
        variance: "f32[1, s27, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_1: "f32[1, s27, 1]" = variance + 1e-05;  variance = None
        rsqrt: "f32[1, s27, 1]" = torch.rsqrt(add_1);  add_1 = None
        hidden_states_1: "f32[1, s27, 5120]" = hidden_states * rsqrt;  hidden_states = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_6: "bf16[1, s27, 5120]" = hidden_states_1.to(torch.bfloat16);  hidden_states_1 = None
        hidden_states_2: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ * to_6;  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = to_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view: "bf16[1, s27, 32, 128]" = linear.view((1, s27, -1, 128));  linear = None
        query_states: "bf16[1, 32, s27, 128]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_1: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_1: "bf16[1, s27, 8, 128]" = linear_1.view((1, s27, -1, 128));  linear_1 = None
        key_states: "bf16[1, 8, s27, 128]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_2: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_2: "bf16[1, s27, 8, 128]" = linear_2.view((1, s27, -1, 128));  linear_2 = None
        value_states: "bf16[1, 8, s27, 128]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_4: "bf16[1, 32, s27, 128]" = query_states * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1: "bf16[1, 32, s27, 64]" = query_states[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2: "bf16[1, 32, s27, 64]" = query_states[(Ellipsis, slice(64, None, None))];  query_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "bf16[1, 32, s27, 64]" = -x2;  x2 = None
        cat_1: "bf16[1, 32, s27, 128]" = torch.cat((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "bf16[1, 32, s27, 128]" = cat_1 * sin_3;  cat_1 = None
        q_embed: "bf16[1, 32, s27, 128]" = mul_4 + mul_5;  mul_4 = mul_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_6: "bf16[1, 8, s27, 128]" = key_states * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_1: "bf16[1, 8, s27, 64]" = key_states[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_1: "bf16[1, 8, s27, 64]" = key_states[(Ellipsis, slice(64, None, None))];  key_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "bf16[1, 8, s27, 64]" = -x2_1;  x2_1 = None
        cat_2: "bf16[1, 8, s27, 128]" = torch.cat((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "bf16[1, 8, s27, 128]" = cat_2 * sin_3;  cat_2 = sin_3 = None
        k_embed: "bf16[1, 8, s27, 128]" = mul_6 + mul_7;  mul_6 = mul_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_47: "bf16[1, 8, 1, s27, 128]" = k_embed[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed = None
        hidden_states_3: "bf16[1, 8, 4, s27, 128]" = getitem_47.expand(1, 8, 4, s27, 128);  getitem_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key: "bf16[1, 32, s27, 128]" = hidden_states_3.reshape(1, 32, s27, 128);  hidden_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_52: "bf16[1, 8, 1, s27, 128]" = value_states[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states = None
        hidden_states_4: "bf16[1, 8, 4, s27, 128]" = getitem_52.expand(1, 8, 4, s27, 128);  getitem_52 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value: "bf16[1, 32, s27, 128]" = hidden_states_4.reshape(1, 32, s27, 128);  hidden_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed, key, value, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed = key = value = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "bf16[1, s27, 32, 128]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "bf16[1, s27, 32, 128]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_2: "bf16[1, s27, 4096]" = attn_output_1.reshape(1, s27, -1);  attn_output_1 = None
        attn_output_2: "bf16[1, s27, 4096]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_2, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_5: "bf16[1, s27, 5120]" = inputs_embeds + attn_output_3;  inputs_embeds = attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_6: "f32[1, s27, 5120]" = hidden_states_5.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, s27, 5120]" = hidden_states_6.pow(2)
        variance_1: "f32[1, s27, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_5: "f32[1, s27, 1]" = variance_1 + 1e-05;  variance_1 = None
        rsqrt_1: "f32[1, s27, 1]" = torch.rsqrt(add_5);  add_5 = None
        hidden_states_7: "f32[1, s27, 5120]" = hidden_states_6 * rsqrt_1;  hidden_states_6 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_8: "bf16[1, s27, 5120]" = hidden_states_7.to(torch.bfloat16);  hidden_states_7 = None
        hidden_states_8: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ * to_8;  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = to_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_4: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_4);  linear_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_5: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_8 = l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_10: "bf16[1, s27, 14336]" = silu * linear_5;  silu = linear_5 = None
        down_proj: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_10, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_10 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_9: "bf16[1, s27, 5120]" = hidden_states_5 + down_proj;  hidden_states_5 = down_proj = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_10: "f32[1, s27, 5120]" = hidden_states_9.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, s27, 5120]" = hidden_states_10.pow(2)
        variance_2: "f32[1, s27, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_7: "f32[1, s27, 1]" = variance_2 + 1e-05;  variance_2 = None
        rsqrt_2: "f32[1, s27, 1]" = torch.rsqrt(add_7);  add_7 = None
        hidden_states_11: "f32[1, s27, 5120]" = hidden_states_10 * rsqrt_2;  hidden_states_10 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_10: "bf16[1, s27, 5120]" = hidden_states_11.to(torch.bfloat16);  hidden_states_11 = None
        hidden_states_12: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ * to_10;  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = to_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_7: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_12, l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_3: "bf16[1, s27, 32, 128]" = linear_7.view((1, s27, -1, 128));  linear_7 = None
        query_states_1: "bf16[1, 32, s27, 128]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_8: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_12, l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_4: "bf16[1, s27, 8, 128]" = linear_8.view((1, s27, -1, 128));  linear_8 = None
        key_states_1: "bf16[1, 8, s27, 128]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_9: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_12, l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_12 = l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_5: "bf16[1, s27, 8, 128]" = linear_9.view((1, s27, -1, 128));  linear_9 = None
        value_states_1: "bf16[1, 8, s27, 128]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_13: "bf16[1, 32, s27, 128]" = query_states_1 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_2: "bf16[1, 32, s27, 64]" = query_states_1[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_2: "bf16[1, 32, s27, 64]" = query_states_1[(Ellipsis, slice(64, None, None))];  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "bf16[1, 32, s27, 64]" = -x2_2;  x2_2 = None
        cat_3: "bf16[1, 32, s27, 128]" = torch.cat((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_14: "bf16[1, 32, s27, 128]" = cat_3 * sin_4;  cat_3 = None
        q_embed_1: "bf16[1, 32, s27, 128]" = mul_13 + mul_14;  mul_13 = mul_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_15: "bf16[1, 8, s27, 128]" = key_states_1 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_3: "bf16[1, 8, s27, 64]" = key_states_1[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_3: "bf16[1, 8, s27, 64]" = key_states_1[(Ellipsis, slice(64, None, None))];  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "bf16[1, 8, s27, 64]" = -x2_3;  x2_3 = None
        cat_4: "bf16[1, 8, s27, 128]" = torch.cat((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_16: "bf16[1, 8, s27, 128]" = cat_4 * sin_4;  cat_4 = sin_4 = None
        k_embed_1: "bf16[1, 8, s27, 128]" = mul_15 + mul_16;  mul_15 = mul_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_89: "bf16[1, 8, 1, s27, 128]" = k_embed_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_1 = None
        hidden_states_13: "bf16[1, 8, 4, s27, 128]" = getitem_89.expand(1, 8, 4, s27, 128);  getitem_89 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_1: "bf16[1, 32, s27, 128]" = hidden_states_13.reshape(1, 32, s27, 128);  hidden_states_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_94: "bf16[1, 8, 1, s27, 128]" = value_states_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_1 = None
        hidden_states_14: "bf16[1, 8, 4, s27, 128]" = getitem_94.expand(1, 8, 4, s27, 128);  getitem_94 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_1: "bf16[1, 32, s27, 128]" = hidden_states_14.reshape(1, 32, s27, 128);  hidden_states_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_1, key_1, value_1, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_1 = key_1 = value_1 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "bf16[1, s27, 32, 128]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "bf16[1, s27, 32, 128]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_5: "bf16[1, s27, 4096]" = attn_output_5.reshape(1, s27, -1);  attn_output_5 = None
        attn_output_6: "bf16[1, s27, 4096]" = reshape_5.contiguous();  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_6, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_6 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_15: "bf16[1, s27, 5120]" = hidden_states_9 + attn_output_7;  hidden_states_9 = attn_output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_16: "f32[1, s27, 5120]" = hidden_states_15.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_4: "f32[1, s27, 5120]" = hidden_states_16.pow(2)
        variance_3: "f32[1, s27, 1]" = pow_4.mean(-1, keepdim = True);  pow_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_11: "f32[1, s27, 1]" = variance_3 + 1e-05;  variance_3 = None
        rsqrt_3: "f32[1, s27, 1]" = torch.rsqrt(add_11);  add_11 = None
        hidden_states_17: "f32[1, s27, 5120]" = hidden_states_16 * rsqrt_3;  hidden_states_16 = rsqrt_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_12: "bf16[1, s27, 5120]" = hidden_states_17.to(torch.bfloat16);  hidden_states_17 = None
        hidden_states_18: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ * to_12;  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = to_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_11: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_18, l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_1: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_11);  linear_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_12: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_18, l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_18 = l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_19: "bf16[1, s27, 14336]" = silu_1 * linear_12;  silu_1 = linear_12 = None
        down_proj_1: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_19, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_19 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_19: "bf16[1, s27, 5120]" = hidden_states_15 + down_proj_1;  hidden_states_15 = down_proj_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_20: "f32[1, s27, 5120]" = hidden_states_19.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_5: "f32[1, s27, 5120]" = hidden_states_20.pow(2)
        variance_4: "f32[1, s27, 1]" = pow_5.mean(-1, keepdim = True);  pow_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_13: "f32[1, s27, 1]" = variance_4 + 1e-05;  variance_4 = None
        rsqrt_4: "f32[1, s27, 1]" = torch.rsqrt(add_13);  add_13 = None
        hidden_states_21: "f32[1, s27, 5120]" = hidden_states_20 * rsqrt_4;  hidden_states_20 = rsqrt_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_14: "bf16[1, s27, 5120]" = hidden_states_21.to(torch.bfloat16);  hidden_states_21 = None
        hidden_states_22: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ * to_14;  l_self_modules_layers_modules_2_modules_input_layernorm_parameters_weight_ = to_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_14: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_22, l_self_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_2_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_6: "bf16[1, s27, 32, 128]" = linear_14.view((1, s27, -1, 128));  linear_14 = None
        query_states_2: "bf16[1, 32, s27, 128]" = view_6.transpose(1, 2);  view_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_15: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_22, l_self_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_2_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_7: "bf16[1, s27, 8, 128]" = linear_15.view((1, s27, -1, 128));  linear_15 = None
        key_states_2: "bf16[1, 8, s27, 128]" = view_7.transpose(1, 2);  view_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_16: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_22, l_self_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_22 = l_self_modules_layers_modules_2_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_8: "bf16[1, s27, 8, 128]" = linear_16.view((1, s27, -1, 128));  linear_16 = None
        value_states_2: "bf16[1, 8, s27, 128]" = view_8.transpose(1, 2);  view_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_5: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_5: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_22: "bf16[1, 32, s27, 128]" = query_states_2 * cos_5
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_4: "bf16[1, 32, s27, 64]" = query_states_2[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_4: "bf16[1, 32, s27, 64]" = query_states_2[(Ellipsis, slice(64, None, None))];  query_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_4: "bf16[1, 32, s27, 64]" = -x2_4;  x2_4 = None
        cat_5: "bf16[1, 32, s27, 128]" = torch.cat((neg_4, x1_4), dim = -1);  neg_4 = x1_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_23: "bf16[1, 32, s27, 128]" = cat_5 * sin_5;  cat_5 = None
        q_embed_2: "bf16[1, 32, s27, 128]" = mul_22 + mul_23;  mul_22 = mul_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_24: "bf16[1, 8, s27, 128]" = key_states_2 * cos_5;  cos_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_5: "bf16[1, 8, s27, 64]" = key_states_2[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_5: "bf16[1, 8, s27, 64]" = key_states_2[(Ellipsis, slice(64, None, None))];  key_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_5: "bf16[1, 8, s27, 64]" = -x2_5;  x2_5 = None
        cat_6: "bf16[1, 8, s27, 128]" = torch.cat((neg_5, x1_5), dim = -1);  neg_5 = x1_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_25: "bf16[1, 8, s27, 128]" = cat_6 * sin_5;  cat_6 = sin_5 = None
        k_embed_2: "bf16[1, 8, s27, 128]" = mul_24 + mul_25;  mul_24 = mul_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_131: "bf16[1, 8, 1, s27, 128]" = k_embed_2[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_2 = None
        hidden_states_23: "bf16[1, 8, 4, s27, 128]" = getitem_131.expand(1, 8, 4, s27, 128);  getitem_131 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_2: "bf16[1, 32, s27, 128]" = hidden_states_23.reshape(1, 32, s27, 128);  hidden_states_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_136: "bf16[1, 8, 1, s27, 128]" = value_states_2[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_2 = None
        hidden_states_24: "bf16[1, 8, 4, s27, 128]" = getitem_136.expand(1, 8, 4, s27, 128);  getitem_136 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_2: "bf16[1, 32, s27, 128]" = hidden_states_24.reshape(1, 32, s27, 128);  hidden_states_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_2: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_8: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_2, key_2, value_2, attn_mask = attention_mask_2, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_2 = key_2 = value_2 = attention_mask_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_12: "bf16[1, s27, 32, 128]" = attn_output_8.transpose(1, 2);  attn_output_8 = None
        attn_output_9: "bf16[1, s27, 32, 128]" = transpose_12.contiguous();  transpose_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_8: "bf16[1, s27, 4096]" = attn_output_9.reshape(1, s27, -1);  attn_output_9 = None
        attn_output_10: "bf16[1, s27, 4096]" = reshape_8.contiguous();  reshape_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_11: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_10, l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_10 = l_self_modules_layers_modules_2_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_25: "bf16[1, s27, 5120]" = hidden_states_19 + attn_output_11;  hidden_states_19 = attn_output_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_26: "f32[1, s27, 5120]" = hidden_states_25.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_6: "f32[1, s27, 5120]" = hidden_states_26.pow(2)
        variance_5: "f32[1, s27, 1]" = pow_6.mean(-1, keepdim = True);  pow_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_17: "f32[1, s27, 1]" = variance_5 + 1e-05;  variance_5 = None
        rsqrt_5: "f32[1, s27, 1]" = torch.rsqrt(add_17);  add_17 = None
        hidden_states_27: "f32[1, s27, 5120]" = hidden_states_26 * rsqrt_5;  hidden_states_26 = rsqrt_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_16: "bf16[1, s27, 5120]" = hidden_states_27.to(torch.bfloat16);  hidden_states_27 = None
        hidden_states_28: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ * to_16;  l_self_modules_layers_modules_2_modules_post_attention_layernorm_parameters_weight_ = to_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_18: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_28, l_self_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_2_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_2: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_18);  linear_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_19: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_28, l_self_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_28 = l_self_modules_layers_modules_2_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_28: "bf16[1, s27, 14336]" = silu_2 * linear_19;  silu_2 = linear_19 = None
        down_proj_2: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_28, l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_28 = l_self_modules_layers_modules_2_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_29: "bf16[1, s27, 5120]" = hidden_states_25 + down_proj_2;  hidden_states_25 = down_proj_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_30: "f32[1, s27, 5120]" = hidden_states_29.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_7: "f32[1, s27, 5120]" = hidden_states_30.pow(2)
        variance_6: "f32[1, s27, 1]" = pow_7.mean(-1, keepdim = True);  pow_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_19: "f32[1, s27, 1]" = variance_6 + 1e-05;  variance_6 = None
        rsqrt_6: "f32[1, s27, 1]" = torch.rsqrt(add_19);  add_19 = None
        hidden_states_31: "f32[1, s27, 5120]" = hidden_states_30 * rsqrt_6;  hidden_states_30 = rsqrt_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_18: "bf16[1, s27, 5120]" = hidden_states_31.to(torch.bfloat16);  hidden_states_31 = None
        hidden_states_32: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ * to_18;  l_self_modules_layers_modules_3_modules_input_layernorm_parameters_weight_ = to_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_21: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_32, l_self_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_3_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_9: "bf16[1, s27, 32, 128]" = linear_21.view((1, s27, -1, 128));  linear_21 = None
        query_states_3: "bf16[1, 32, s27, 128]" = view_9.transpose(1, 2);  view_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_22: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_32, l_self_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_3_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_10: "bf16[1, s27, 8, 128]" = linear_22.view((1, s27, -1, 128));  linear_22 = None
        key_states_3: "bf16[1, 8, s27, 128]" = view_10.transpose(1, 2);  view_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_23: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_32, l_self_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_32 = l_self_modules_layers_modules_3_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_11: "bf16[1, s27, 8, 128]" = linear_23.view((1, s27, -1, 128));  linear_23 = None
        value_states_3: "bf16[1, 8, s27, 128]" = view_11.transpose(1, 2);  view_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_6: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_6: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_31: "bf16[1, 32, s27, 128]" = query_states_3 * cos_6
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_6: "bf16[1, 32, s27, 64]" = query_states_3[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_6: "bf16[1, 32, s27, 64]" = query_states_3[(Ellipsis, slice(64, None, None))];  query_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_6: "bf16[1, 32, s27, 64]" = -x2_6;  x2_6 = None
        cat_7: "bf16[1, 32, s27, 128]" = torch.cat((neg_6, x1_6), dim = -1);  neg_6 = x1_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_32: "bf16[1, 32, s27, 128]" = cat_7 * sin_6;  cat_7 = None
        q_embed_3: "bf16[1, 32, s27, 128]" = mul_31 + mul_32;  mul_31 = mul_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_33: "bf16[1, 8, s27, 128]" = key_states_3 * cos_6;  cos_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_7: "bf16[1, 8, s27, 64]" = key_states_3[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_7: "bf16[1, 8, s27, 64]" = key_states_3[(Ellipsis, slice(64, None, None))];  key_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_7: "bf16[1, 8, s27, 64]" = -x2_7;  x2_7 = None
        cat_8: "bf16[1, 8, s27, 128]" = torch.cat((neg_7, x1_7), dim = -1);  neg_7 = x1_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_34: "bf16[1, 8, s27, 128]" = cat_8 * sin_6;  cat_8 = sin_6 = None
        k_embed_3: "bf16[1, 8, s27, 128]" = mul_33 + mul_34;  mul_33 = mul_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_173: "bf16[1, 8, 1, s27, 128]" = k_embed_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_3 = None
        hidden_states_33: "bf16[1, 8, 4, s27, 128]" = getitem_173.expand(1, 8, 4, s27, 128);  getitem_173 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_3: "bf16[1, 32, s27, 128]" = hidden_states_33.reshape(1, 32, s27, 128);  hidden_states_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_178: "bf16[1, 8, 1, s27, 128]" = value_states_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_3 = None
        hidden_states_34: "bf16[1, 8, 4, s27, 128]" = getitem_178.expand(1, 8, 4, s27, 128);  getitem_178 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_3: "bf16[1, 32, s27, 128]" = hidden_states_34.reshape(1, 32, s27, 128);  hidden_states_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_3: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_12: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_3, key_3, value_3, attn_mask = attention_mask_3, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_3 = key_3 = value_3 = attention_mask_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_16: "bf16[1, s27, 32, 128]" = attn_output_12.transpose(1, 2);  attn_output_12 = None
        attn_output_13: "bf16[1, s27, 32, 128]" = transpose_16.contiguous();  transpose_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_11: "bf16[1, s27, 4096]" = attn_output_13.reshape(1, s27, -1);  attn_output_13 = None
        attn_output_14: "bf16[1, s27, 4096]" = reshape_11.contiguous();  reshape_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_15: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_14, l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_14 = l_self_modules_layers_modules_3_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_35: "bf16[1, s27, 5120]" = hidden_states_29 + attn_output_15;  hidden_states_29 = attn_output_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_36: "f32[1, s27, 5120]" = hidden_states_35.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_8: "f32[1, s27, 5120]" = hidden_states_36.pow(2)
        variance_7: "f32[1, s27, 1]" = pow_8.mean(-1, keepdim = True);  pow_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_23: "f32[1, s27, 1]" = variance_7 + 1e-05;  variance_7 = None
        rsqrt_7: "f32[1, s27, 1]" = torch.rsqrt(add_23);  add_23 = None
        hidden_states_37: "f32[1, s27, 5120]" = hidden_states_36 * rsqrt_7;  hidden_states_36 = rsqrt_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_20: "bf16[1, s27, 5120]" = hidden_states_37.to(torch.bfloat16);  hidden_states_37 = None
        hidden_states_38: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ * to_20;  l_self_modules_layers_modules_3_modules_post_attention_layernorm_parameters_weight_ = to_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_25: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_38, l_self_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_3_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_3: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_25);  linear_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_26: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_38, l_self_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_38 = l_self_modules_layers_modules_3_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_37: "bf16[1, s27, 14336]" = silu_3 * linear_26;  silu_3 = linear_26 = None
        down_proj_3: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_37, l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_37 = l_self_modules_layers_modules_3_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_39: "bf16[1, s27, 5120]" = hidden_states_35 + down_proj_3;  hidden_states_35 = down_proj_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_40: "f32[1, s27, 5120]" = hidden_states_39.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_9: "f32[1, s27, 5120]" = hidden_states_40.pow(2)
        variance_8: "f32[1, s27, 1]" = pow_9.mean(-1, keepdim = True);  pow_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_25: "f32[1, s27, 1]" = variance_8 + 1e-05;  variance_8 = None
        rsqrt_8: "f32[1, s27, 1]" = torch.rsqrt(add_25);  add_25 = None
        hidden_states_41: "f32[1, s27, 5120]" = hidden_states_40 * rsqrt_8;  hidden_states_40 = rsqrt_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_22: "bf16[1, s27, 5120]" = hidden_states_41.to(torch.bfloat16);  hidden_states_41 = None
        hidden_states_42: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ * to_22;  l_self_modules_layers_modules_4_modules_input_layernorm_parameters_weight_ = to_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_28: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_42, l_self_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_4_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_12: "bf16[1, s27, 32, 128]" = linear_28.view((1, s27, -1, 128));  linear_28 = None
        query_states_4: "bf16[1, 32, s27, 128]" = view_12.transpose(1, 2);  view_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_29: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_42, l_self_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_4_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_13: "bf16[1, s27, 8, 128]" = linear_29.view((1, s27, -1, 128));  linear_29 = None
        key_states_4: "bf16[1, 8, s27, 128]" = view_13.transpose(1, 2);  view_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_30: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_42, l_self_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_42 = l_self_modules_layers_modules_4_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_14: "bf16[1, s27, 8, 128]" = linear_30.view((1, s27, -1, 128));  linear_30 = None
        value_states_4: "bf16[1, 8, s27, 128]" = view_14.transpose(1, 2);  view_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_7: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_7: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_40: "bf16[1, 32, s27, 128]" = query_states_4 * cos_7
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_8: "bf16[1, 32, s27, 64]" = query_states_4[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_8: "bf16[1, 32, s27, 64]" = query_states_4[(Ellipsis, slice(64, None, None))];  query_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_8: "bf16[1, 32, s27, 64]" = -x2_8;  x2_8 = None
        cat_9: "bf16[1, 32, s27, 128]" = torch.cat((neg_8, x1_8), dim = -1);  neg_8 = x1_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_41: "bf16[1, 32, s27, 128]" = cat_9 * sin_7;  cat_9 = None
        q_embed_4: "bf16[1, 32, s27, 128]" = mul_40 + mul_41;  mul_40 = mul_41 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_42: "bf16[1, 8, s27, 128]" = key_states_4 * cos_7;  cos_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_9: "bf16[1, 8, s27, 64]" = key_states_4[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_9: "bf16[1, 8, s27, 64]" = key_states_4[(Ellipsis, slice(64, None, None))];  key_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_9: "bf16[1, 8, s27, 64]" = -x2_9;  x2_9 = None
        cat_10: "bf16[1, 8, s27, 128]" = torch.cat((neg_9, x1_9), dim = -1);  neg_9 = x1_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_43: "bf16[1, 8, s27, 128]" = cat_10 * sin_7;  cat_10 = sin_7 = None
        k_embed_4: "bf16[1, 8, s27, 128]" = mul_42 + mul_43;  mul_42 = mul_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_215: "bf16[1, 8, 1, s27, 128]" = k_embed_4[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_4 = None
        hidden_states_43: "bf16[1, 8, 4, s27, 128]" = getitem_215.expand(1, 8, 4, s27, 128);  getitem_215 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_4: "bf16[1, 32, s27, 128]" = hidden_states_43.reshape(1, 32, s27, 128);  hidden_states_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_220: "bf16[1, 8, 1, s27, 128]" = value_states_4[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_4 = None
        hidden_states_44: "bf16[1, 8, 4, s27, 128]" = getitem_220.expand(1, 8, 4, s27, 128);  getitem_220 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_4: "bf16[1, 32, s27, 128]" = hidden_states_44.reshape(1, 32, s27, 128);  hidden_states_44 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_4: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_16: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_4, key_4, value_4, attn_mask = attention_mask_4, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_4 = key_4 = value_4 = attention_mask_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_20: "bf16[1, s27, 32, 128]" = attn_output_16.transpose(1, 2);  attn_output_16 = None
        attn_output_17: "bf16[1, s27, 32, 128]" = transpose_20.contiguous();  transpose_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_14: "bf16[1, s27, 4096]" = attn_output_17.reshape(1, s27, -1);  attn_output_17 = None
        attn_output_18: "bf16[1, s27, 4096]" = reshape_14.contiguous();  reshape_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_19: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_18, l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_18 = l_self_modules_layers_modules_4_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_45: "bf16[1, s27, 5120]" = hidden_states_39 + attn_output_19;  hidden_states_39 = attn_output_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_46: "f32[1, s27, 5120]" = hidden_states_45.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_10: "f32[1, s27, 5120]" = hidden_states_46.pow(2)
        variance_9: "f32[1, s27, 1]" = pow_10.mean(-1, keepdim = True);  pow_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_29: "f32[1, s27, 1]" = variance_9 + 1e-05;  variance_9 = None
        rsqrt_9: "f32[1, s27, 1]" = torch.rsqrt(add_29);  add_29 = None
        hidden_states_47: "f32[1, s27, 5120]" = hidden_states_46 * rsqrt_9;  hidden_states_46 = rsqrt_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_24: "bf16[1, s27, 5120]" = hidden_states_47.to(torch.bfloat16);  hidden_states_47 = None
        hidden_states_48: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ * to_24;  l_self_modules_layers_modules_4_modules_post_attention_layernorm_parameters_weight_ = to_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_32: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_48, l_self_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_4_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_4: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_32);  linear_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_33: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_48, l_self_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_48 = l_self_modules_layers_modules_4_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_46: "bf16[1, s27, 14336]" = silu_4 * linear_33;  silu_4 = linear_33 = None
        down_proj_4: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_46, l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_46 = l_self_modules_layers_modules_4_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_49: "bf16[1, s27, 5120]" = hidden_states_45 + down_proj_4;  hidden_states_45 = down_proj_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_50: "f32[1, s27, 5120]" = hidden_states_49.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_11: "f32[1, s27, 5120]" = hidden_states_50.pow(2)
        variance_10: "f32[1, s27, 1]" = pow_11.mean(-1, keepdim = True);  pow_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_31: "f32[1, s27, 1]" = variance_10 + 1e-05;  variance_10 = None
        rsqrt_10: "f32[1, s27, 1]" = torch.rsqrt(add_31);  add_31 = None
        hidden_states_51: "f32[1, s27, 5120]" = hidden_states_50 * rsqrt_10;  hidden_states_50 = rsqrt_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_26: "bf16[1, s27, 5120]" = hidden_states_51.to(torch.bfloat16);  hidden_states_51 = None
        hidden_states_52: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ * to_26;  l_self_modules_layers_modules_5_modules_input_layernorm_parameters_weight_ = to_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_35: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_52, l_self_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_5_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_15: "bf16[1, s27, 32, 128]" = linear_35.view((1, s27, -1, 128));  linear_35 = None
        query_states_5: "bf16[1, 32, s27, 128]" = view_15.transpose(1, 2);  view_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_36: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_52, l_self_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_5_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_16: "bf16[1, s27, 8, 128]" = linear_36.view((1, s27, -1, 128));  linear_36 = None
        key_states_5: "bf16[1, 8, s27, 128]" = view_16.transpose(1, 2);  view_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_37: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_52, l_self_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_52 = l_self_modules_layers_modules_5_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_17: "bf16[1, s27, 8, 128]" = linear_37.view((1, s27, -1, 128));  linear_37 = None
        value_states_5: "bf16[1, 8, s27, 128]" = view_17.transpose(1, 2);  view_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_8: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_8: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_49: "bf16[1, 32, s27, 128]" = query_states_5 * cos_8
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_10: "bf16[1, 32, s27, 64]" = query_states_5[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_10: "bf16[1, 32, s27, 64]" = query_states_5[(Ellipsis, slice(64, None, None))];  query_states_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_10: "bf16[1, 32, s27, 64]" = -x2_10;  x2_10 = None
        cat_11: "bf16[1, 32, s27, 128]" = torch.cat((neg_10, x1_10), dim = -1);  neg_10 = x1_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_50: "bf16[1, 32, s27, 128]" = cat_11 * sin_8;  cat_11 = None
        q_embed_5: "bf16[1, 32, s27, 128]" = mul_49 + mul_50;  mul_49 = mul_50 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_51: "bf16[1, 8, s27, 128]" = key_states_5 * cos_8;  cos_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_11: "bf16[1, 8, s27, 64]" = key_states_5[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_11: "bf16[1, 8, s27, 64]" = key_states_5[(Ellipsis, slice(64, None, None))];  key_states_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_11: "bf16[1, 8, s27, 64]" = -x2_11;  x2_11 = None
        cat_12: "bf16[1, 8, s27, 128]" = torch.cat((neg_11, x1_11), dim = -1);  neg_11 = x1_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_52: "bf16[1, 8, s27, 128]" = cat_12 * sin_8;  cat_12 = sin_8 = None
        k_embed_5: "bf16[1, 8, s27, 128]" = mul_51 + mul_52;  mul_51 = mul_52 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_257: "bf16[1, 8, 1, s27, 128]" = k_embed_5[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_5 = None
        hidden_states_53: "bf16[1, 8, 4, s27, 128]" = getitem_257.expand(1, 8, 4, s27, 128);  getitem_257 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_5: "bf16[1, 32, s27, 128]" = hidden_states_53.reshape(1, 32, s27, 128);  hidden_states_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_262: "bf16[1, 8, 1, s27, 128]" = value_states_5[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_5 = None
        hidden_states_54: "bf16[1, 8, 4, s27, 128]" = getitem_262.expand(1, 8, 4, s27, 128);  getitem_262 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_5: "bf16[1, 32, s27, 128]" = hidden_states_54.reshape(1, 32, s27, 128);  hidden_states_54 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_5: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_20: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_5, key_5, value_5, attn_mask = attention_mask_5, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_5 = key_5 = value_5 = attention_mask_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_24: "bf16[1, s27, 32, 128]" = attn_output_20.transpose(1, 2);  attn_output_20 = None
        attn_output_21: "bf16[1, s27, 32, 128]" = transpose_24.contiguous();  transpose_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_17: "bf16[1, s27, 4096]" = attn_output_21.reshape(1, s27, -1);  attn_output_21 = None
        attn_output_22: "bf16[1, s27, 4096]" = reshape_17.contiguous();  reshape_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_23: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_22, l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_22 = l_self_modules_layers_modules_5_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_55: "bf16[1, s27, 5120]" = hidden_states_49 + attn_output_23;  hidden_states_49 = attn_output_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_56: "f32[1, s27, 5120]" = hidden_states_55.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_12: "f32[1, s27, 5120]" = hidden_states_56.pow(2)
        variance_11: "f32[1, s27, 1]" = pow_12.mean(-1, keepdim = True);  pow_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_35: "f32[1, s27, 1]" = variance_11 + 1e-05;  variance_11 = None
        rsqrt_11: "f32[1, s27, 1]" = torch.rsqrt(add_35);  add_35 = None
        hidden_states_57: "f32[1, s27, 5120]" = hidden_states_56 * rsqrt_11;  hidden_states_56 = rsqrt_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_28: "bf16[1, s27, 5120]" = hidden_states_57.to(torch.bfloat16);  hidden_states_57 = None
        hidden_states_58: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ * to_28;  l_self_modules_layers_modules_5_modules_post_attention_layernorm_parameters_weight_ = to_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_39: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_58, l_self_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_5_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_5: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_39);  linear_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_40: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_58, l_self_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_58 = l_self_modules_layers_modules_5_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_55: "bf16[1, s27, 14336]" = silu_5 * linear_40;  silu_5 = linear_40 = None
        down_proj_5: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_55, l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_55 = l_self_modules_layers_modules_5_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_59: "bf16[1, s27, 5120]" = hidden_states_55 + down_proj_5;  hidden_states_55 = down_proj_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_60: "f32[1, s27, 5120]" = hidden_states_59.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_13: "f32[1, s27, 5120]" = hidden_states_60.pow(2)
        variance_12: "f32[1, s27, 1]" = pow_13.mean(-1, keepdim = True);  pow_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_37: "f32[1, s27, 1]" = variance_12 + 1e-05;  variance_12 = None
        rsqrt_12: "f32[1, s27, 1]" = torch.rsqrt(add_37);  add_37 = None
        hidden_states_61: "f32[1, s27, 5120]" = hidden_states_60 * rsqrt_12;  hidden_states_60 = rsqrt_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_30: "bf16[1, s27, 5120]" = hidden_states_61.to(torch.bfloat16);  hidden_states_61 = None
        hidden_states_62: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ * to_30;  l_self_modules_layers_modules_6_modules_input_layernorm_parameters_weight_ = to_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_42: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_62, l_self_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_6_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_18: "bf16[1, s27, 32, 128]" = linear_42.view((1, s27, -1, 128));  linear_42 = None
        query_states_6: "bf16[1, 32, s27, 128]" = view_18.transpose(1, 2);  view_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_43: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_62, l_self_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_6_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_19: "bf16[1, s27, 8, 128]" = linear_43.view((1, s27, -1, 128));  linear_43 = None
        key_states_6: "bf16[1, 8, s27, 128]" = view_19.transpose(1, 2);  view_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_44: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_62, l_self_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_62 = l_self_modules_layers_modules_6_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_20: "bf16[1, s27, 8, 128]" = linear_44.view((1, s27, -1, 128));  linear_44 = None
        value_states_6: "bf16[1, 8, s27, 128]" = view_20.transpose(1, 2);  view_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_9: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_9: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_58: "bf16[1, 32, s27, 128]" = query_states_6 * cos_9
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_12: "bf16[1, 32, s27, 64]" = query_states_6[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_12: "bf16[1, 32, s27, 64]" = query_states_6[(Ellipsis, slice(64, None, None))];  query_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_12: "bf16[1, 32, s27, 64]" = -x2_12;  x2_12 = None
        cat_13: "bf16[1, 32, s27, 128]" = torch.cat((neg_12, x1_12), dim = -1);  neg_12 = x1_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_59: "bf16[1, 32, s27, 128]" = cat_13 * sin_9;  cat_13 = None
        q_embed_6: "bf16[1, 32, s27, 128]" = mul_58 + mul_59;  mul_58 = mul_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_60: "bf16[1, 8, s27, 128]" = key_states_6 * cos_9;  cos_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_13: "bf16[1, 8, s27, 64]" = key_states_6[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_13: "bf16[1, 8, s27, 64]" = key_states_6[(Ellipsis, slice(64, None, None))];  key_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_13: "bf16[1, 8, s27, 64]" = -x2_13;  x2_13 = None
        cat_14: "bf16[1, 8, s27, 128]" = torch.cat((neg_13, x1_13), dim = -1);  neg_13 = x1_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_61: "bf16[1, 8, s27, 128]" = cat_14 * sin_9;  cat_14 = sin_9 = None
        k_embed_6: "bf16[1, 8, s27, 128]" = mul_60 + mul_61;  mul_60 = mul_61 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_299: "bf16[1, 8, 1, s27, 128]" = k_embed_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_6 = None
        hidden_states_63: "bf16[1, 8, 4, s27, 128]" = getitem_299.expand(1, 8, 4, s27, 128);  getitem_299 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_6: "bf16[1, 32, s27, 128]" = hidden_states_63.reshape(1, 32, s27, 128);  hidden_states_63 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_304: "bf16[1, 8, 1, s27, 128]" = value_states_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_6 = None
        hidden_states_64: "bf16[1, 8, 4, s27, 128]" = getitem_304.expand(1, 8, 4, s27, 128);  getitem_304 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_6: "bf16[1, 32, s27, 128]" = hidden_states_64.reshape(1, 32, s27, 128);  hidden_states_64 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_6: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_24: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_6, key_6, value_6, attn_mask = attention_mask_6, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_6 = key_6 = value_6 = attention_mask_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_28: "bf16[1, s27, 32, 128]" = attn_output_24.transpose(1, 2);  attn_output_24 = None
        attn_output_25: "bf16[1, s27, 32, 128]" = transpose_28.contiguous();  transpose_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_20: "bf16[1, s27, 4096]" = attn_output_25.reshape(1, s27, -1);  attn_output_25 = None
        attn_output_26: "bf16[1, s27, 4096]" = reshape_20.contiguous();  reshape_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_27: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_26, l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_26 = l_self_modules_layers_modules_6_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_65: "bf16[1, s27, 5120]" = hidden_states_59 + attn_output_27;  hidden_states_59 = attn_output_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_66: "f32[1, s27, 5120]" = hidden_states_65.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_14: "f32[1, s27, 5120]" = hidden_states_66.pow(2)
        variance_13: "f32[1, s27, 1]" = pow_14.mean(-1, keepdim = True);  pow_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_41: "f32[1, s27, 1]" = variance_13 + 1e-05;  variance_13 = None
        rsqrt_13: "f32[1, s27, 1]" = torch.rsqrt(add_41);  add_41 = None
        hidden_states_67: "f32[1, s27, 5120]" = hidden_states_66 * rsqrt_13;  hidden_states_66 = rsqrt_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_32: "bf16[1, s27, 5120]" = hidden_states_67.to(torch.bfloat16);  hidden_states_67 = None
        hidden_states_68: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ * to_32;  l_self_modules_layers_modules_6_modules_post_attention_layernorm_parameters_weight_ = to_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_46: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_68, l_self_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_6_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_6: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_46);  linear_46 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_47: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_68, l_self_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_68 = l_self_modules_layers_modules_6_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_64: "bf16[1, s27, 14336]" = silu_6 * linear_47;  silu_6 = linear_47 = None
        down_proj_6: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_64, l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_64 = l_self_modules_layers_modules_6_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_69: "bf16[1, s27, 5120]" = hidden_states_65 + down_proj_6;  hidden_states_65 = down_proj_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_70: "f32[1, s27, 5120]" = hidden_states_69.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_15: "f32[1, s27, 5120]" = hidden_states_70.pow(2)
        variance_14: "f32[1, s27, 1]" = pow_15.mean(-1, keepdim = True);  pow_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_43: "f32[1, s27, 1]" = variance_14 + 1e-05;  variance_14 = None
        rsqrt_14: "f32[1, s27, 1]" = torch.rsqrt(add_43);  add_43 = None
        hidden_states_71: "f32[1, s27, 5120]" = hidden_states_70 * rsqrt_14;  hidden_states_70 = rsqrt_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_34: "bf16[1, s27, 5120]" = hidden_states_71.to(torch.bfloat16);  hidden_states_71 = None
        hidden_states_72: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ * to_34;  l_self_modules_layers_modules_7_modules_input_layernorm_parameters_weight_ = to_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_49: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_72, l_self_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_7_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_21: "bf16[1, s27, 32, 128]" = linear_49.view((1, s27, -1, 128));  linear_49 = None
        query_states_7: "bf16[1, 32, s27, 128]" = view_21.transpose(1, 2);  view_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_50: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_72, l_self_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_7_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_22: "bf16[1, s27, 8, 128]" = linear_50.view((1, s27, -1, 128));  linear_50 = None
        key_states_7: "bf16[1, 8, s27, 128]" = view_22.transpose(1, 2);  view_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_51: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_72, l_self_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_72 = l_self_modules_layers_modules_7_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_23: "bf16[1, s27, 8, 128]" = linear_51.view((1, s27, -1, 128));  linear_51 = None
        value_states_7: "bf16[1, 8, s27, 128]" = view_23.transpose(1, 2);  view_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_10: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_10: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_67: "bf16[1, 32, s27, 128]" = query_states_7 * cos_10
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_14: "bf16[1, 32, s27, 64]" = query_states_7[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_14: "bf16[1, 32, s27, 64]" = query_states_7[(Ellipsis, slice(64, None, None))];  query_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_14: "bf16[1, 32, s27, 64]" = -x2_14;  x2_14 = None
        cat_15: "bf16[1, 32, s27, 128]" = torch.cat((neg_14, x1_14), dim = -1);  neg_14 = x1_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_68: "bf16[1, 32, s27, 128]" = cat_15 * sin_10;  cat_15 = None
        q_embed_7: "bf16[1, 32, s27, 128]" = mul_67 + mul_68;  mul_67 = mul_68 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_69: "bf16[1, 8, s27, 128]" = key_states_7 * cos_10;  cos_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_15: "bf16[1, 8, s27, 64]" = key_states_7[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_15: "bf16[1, 8, s27, 64]" = key_states_7[(Ellipsis, slice(64, None, None))];  key_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_15: "bf16[1, 8, s27, 64]" = -x2_15;  x2_15 = None
        cat_16: "bf16[1, 8, s27, 128]" = torch.cat((neg_15, x1_15), dim = -1);  neg_15 = x1_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_70: "bf16[1, 8, s27, 128]" = cat_16 * sin_10;  cat_16 = sin_10 = None
        k_embed_7: "bf16[1, 8, s27, 128]" = mul_69 + mul_70;  mul_69 = mul_70 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_341: "bf16[1, 8, 1, s27, 128]" = k_embed_7[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_7 = None
        hidden_states_73: "bf16[1, 8, 4, s27, 128]" = getitem_341.expand(1, 8, 4, s27, 128);  getitem_341 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_7: "bf16[1, 32, s27, 128]" = hidden_states_73.reshape(1, 32, s27, 128);  hidden_states_73 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_346: "bf16[1, 8, 1, s27, 128]" = value_states_7[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_7 = None
        hidden_states_74: "bf16[1, 8, 4, s27, 128]" = getitem_346.expand(1, 8, 4, s27, 128);  getitem_346 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_7: "bf16[1, 32, s27, 128]" = hidden_states_74.reshape(1, 32, s27, 128);  hidden_states_74 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_7: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_28: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_7, key_7, value_7, attn_mask = attention_mask_7, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_7 = key_7 = value_7 = attention_mask_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_32: "bf16[1, s27, 32, 128]" = attn_output_28.transpose(1, 2);  attn_output_28 = None
        attn_output_29: "bf16[1, s27, 32, 128]" = transpose_32.contiguous();  transpose_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_23: "bf16[1, s27, 4096]" = attn_output_29.reshape(1, s27, -1);  attn_output_29 = None
        attn_output_30: "bf16[1, s27, 4096]" = reshape_23.contiguous();  reshape_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_31: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_30, l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_30 = l_self_modules_layers_modules_7_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_75: "bf16[1, s27, 5120]" = hidden_states_69 + attn_output_31;  hidden_states_69 = attn_output_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_76: "f32[1, s27, 5120]" = hidden_states_75.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_16: "f32[1, s27, 5120]" = hidden_states_76.pow(2)
        variance_15: "f32[1, s27, 1]" = pow_16.mean(-1, keepdim = True);  pow_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_47: "f32[1, s27, 1]" = variance_15 + 1e-05;  variance_15 = None
        rsqrt_15: "f32[1, s27, 1]" = torch.rsqrt(add_47);  add_47 = None
        hidden_states_77: "f32[1, s27, 5120]" = hidden_states_76 * rsqrt_15;  hidden_states_76 = rsqrt_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_36: "bf16[1, s27, 5120]" = hidden_states_77.to(torch.bfloat16);  hidden_states_77 = None
        hidden_states_78: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ * to_36;  l_self_modules_layers_modules_7_modules_post_attention_layernorm_parameters_weight_ = to_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_53: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_78, l_self_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_7_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_7: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_53);  linear_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_54: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_78, l_self_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_78 = l_self_modules_layers_modules_7_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_73: "bf16[1, s27, 14336]" = silu_7 * linear_54;  silu_7 = linear_54 = None
        down_proj_7: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_73, l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_73 = l_self_modules_layers_modules_7_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_79: "bf16[1, s27, 5120]" = hidden_states_75 + down_proj_7;  hidden_states_75 = down_proj_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_80: "f32[1, s27, 5120]" = hidden_states_79.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_17: "f32[1, s27, 5120]" = hidden_states_80.pow(2)
        variance_16: "f32[1, s27, 1]" = pow_17.mean(-1, keepdim = True);  pow_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_49: "f32[1, s27, 1]" = variance_16 + 1e-05;  variance_16 = None
        rsqrt_16: "f32[1, s27, 1]" = torch.rsqrt(add_49);  add_49 = None
        hidden_states_81: "f32[1, s27, 5120]" = hidden_states_80 * rsqrt_16;  hidden_states_80 = rsqrt_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_38: "bf16[1, s27, 5120]" = hidden_states_81.to(torch.bfloat16);  hidden_states_81 = None
        hidden_states_82: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ * to_38;  l_self_modules_layers_modules_8_modules_input_layernorm_parameters_weight_ = to_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_56: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_82, l_self_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_8_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_24: "bf16[1, s27, 32, 128]" = linear_56.view((1, s27, -1, 128));  linear_56 = None
        query_states_8: "bf16[1, 32, s27, 128]" = view_24.transpose(1, 2);  view_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_57: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_82, l_self_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_8_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_25: "bf16[1, s27, 8, 128]" = linear_57.view((1, s27, -1, 128));  linear_57 = None
        key_states_8: "bf16[1, 8, s27, 128]" = view_25.transpose(1, 2);  view_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_58: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_82, l_self_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_82 = l_self_modules_layers_modules_8_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_26: "bf16[1, s27, 8, 128]" = linear_58.view((1, s27, -1, 128));  linear_58 = None
        value_states_8: "bf16[1, 8, s27, 128]" = view_26.transpose(1, 2);  view_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_11: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_11: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_76: "bf16[1, 32, s27, 128]" = query_states_8 * cos_11
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_16: "bf16[1, 32, s27, 64]" = query_states_8[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_16: "bf16[1, 32, s27, 64]" = query_states_8[(Ellipsis, slice(64, None, None))];  query_states_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_16: "bf16[1, 32, s27, 64]" = -x2_16;  x2_16 = None
        cat_17: "bf16[1, 32, s27, 128]" = torch.cat((neg_16, x1_16), dim = -1);  neg_16 = x1_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_77: "bf16[1, 32, s27, 128]" = cat_17 * sin_11;  cat_17 = None
        q_embed_8: "bf16[1, 32, s27, 128]" = mul_76 + mul_77;  mul_76 = mul_77 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_78: "bf16[1, 8, s27, 128]" = key_states_8 * cos_11;  cos_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_17: "bf16[1, 8, s27, 64]" = key_states_8[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_17: "bf16[1, 8, s27, 64]" = key_states_8[(Ellipsis, slice(64, None, None))];  key_states_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_17: "bf16[1, 8, s27, 64]" = -x2_17;  x2_17 = None
        cat_18: "bf16[1, 8, s27, 128]" = torch.cat((neg_17, x1_17), dim = -1);  neg_17 = x1_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_79: "bf16[1, 8, s27, 128]" = cat_18 * sin_11;  cat_18 = sin_11 = None
        k_embed_8: "bf16[1, 8, s27, 128]" = mul_78 + mul_79;  mul_78 = mul_79 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_383: "bf16[1, 8, 1, s27, 128]" = k_embed_8[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_8 = None
        hidden_states_83: "bf16[1, 8, 4, s27, 128]" = getitem_383.expand(1, 8, 4, s27, 128);  getitem_383 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_8: "bf16[1, 32, s27, 128]" = hidden_states_83.reshape(1, 32, s27, 128);  hidden_states_83 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_388: "bf16[1, 8, 1, s27, 128]" = value_states_8[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_8 = None
        hidden_states_84: "bf16[1, 8, 4, s27, 128]" = getitem_388.expand(1, 8, 4, s27, 128);  getitem_388 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_8: "bf16[1, 32, s27, 128]" = hidden_states_84.reshape(1, 32, s27, 128);  hidden_states_84 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_8: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_32: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_8, key_8, value_8, attn_mask = attention_mask_8, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_8 = key_8 = value_8 = attention_mask_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_36: "bf16[1, s27, 32, 128]" = attn_output_32.transpose(1, 2);  attn_output_32 = None
        attn_output_33: "bf16[1, s27, 32, 128]" = transpose_36.contiguous();  transpose_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_26: "bf16[1, s27, 4096]" = attn_output_33.reshape(1, s27, -1);  attn_output_33 = None
        attn_output_34: "bf16[1, s27, 4096]" = reshape_26.contiguous();  reshape_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_35: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_34, l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_34 = l_self_modules_layers_modules_8_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_85: "bf16[1, s27, 5120]" = hidden_states_79 + attn_output_35;  hidden_states_79 = attn_output_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_86: "f32[1, s27, 5120]" = hidden_states_85.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_18: "f32[1, s27, 5120]" = hidden_states_86.pow(2)
        variance_17: "f32[1, s27, 1]" = pow_18.mean(-1, keepdim = True);  pow_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_53: "f32[1, s27, 1]" = variance_17 + 1e-05;  variance_17 = None
        rsqrt_17: "f32[1, s27, 1]" = torch.rsqrt(add_53);  add_53 = None
        hidden_states_87: "f32[1, s27, 5120]" = hidden_states_86 * rsqrt_17;  hidden_states_86 = rsqrt_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_40: "bf16[1, s27, 5120]" = hidden_states_87.to(torch.bfloat16);  hidden_states_87 = None
        hidden_states_88: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ * to_40;  l_self_modules_layers_modules_8_modules_post_attention_layernorm_parameters_weight_ = to_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_60: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_88, l_self_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_8_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_8: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_60);  linear_60 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_61: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_88, l_self_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_88 = l_self_modules_layers_modules_8_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_82: "bf16[1, s27, 14336]" = silu_8 * linear_61;  silu_8 = linear_61 = None
        down_proj_8: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_82, l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_82 = l_self_modules_layers_modules_8_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_89: "bf16[1, s27, 5120]" = hidden_states_85 + down_proj_8;  hidden_states_85 = down_proj_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_90: "f32[1, s27, 5120]" = hidden_states_89.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_19: "f32[1, s27, 5120]" = hidden_states_90.pow(2)
        variance_18: "f32[1, s27, 1]" = pow_19.mean(-1, keepdim = True);  pow_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_55: "f32[1, s27, 1]" = variance_18 + 1e-05;  variance_18 = None
        rsqrt_18: "f32[1, s27, 1]" = torch.rsqrt(add_55);  add_55 = None
        hidden_states_91: "f32[1, s27, 5120]" = hidden_states_90 * rsqrt_18;  hidden_states_90 = rsqrt_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_42: "bf16[1, s27, 5120]" = hidden_states_91.to(torch.bfloat16);  hidden_states_91 = None
        hidden_states_92: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ * to_42;  l_self_modules_layers_modules_9_modules_input_layernorm_parameters_weight_ = to_42 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:153 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_63: "bf16[1, s27, 4096]" = torch._C._nn.linear(hidden_states_92, l_self_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_9_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_27: "bf16[1, s27, 32, 128]" = linear_63.view((1, s27, -1, 128));  linear_63 = None
        query_states_9: "bf16[1, 32, s27, 128]" = view_27.transpose(1, 2);  view_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:154 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_64: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_92, l_self_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_9_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_28: "bf16[1, s27, 8, 128]" = linear_64.view((1, s27, -1, 128));  linear_64 = None
        key_states_9: "bf16[1, 8, s27, 128]" = view_28.transpose(1, 2);  view_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:155 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_65: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_92, l_self_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_92 = l_self_modules_layers_modules_9_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_29: "bf16[1, s27, 8, 128]" = linear_65.view((1, s27, -1, 128));  linear_65 = None
        value_states_9: "bf16[1, 8, s27, 128]" = view_29.transpose(1, 2);  view_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:78 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_12: "bf16[1, 1, s27, 128]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:79 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_12: "bf16[1, 1, s27, 128]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_85: "bf16[1, 32, s27, 128]" = query_states_9 * cos_12
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_18: "bf16[1, 32, s27, 64]" = query_states_9[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_18: "bf16[1, 32, s27, 64]" = query_states_9[(Ellipsis, slice(64, None, None))];  query_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_18: "bf16[1, 32, s27, 64]" = -x2_18;  x2_18 = None
        cat_19: "bf16[1, 32, s27, 128]" = torch.cat((neg_18, x1_18), dim = -1);  neg_18 = x1_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:80 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_86: "bf16[1, 32, s27, 128]" = cat_19 * sin_12;  cat_19 = None
        q_embed_9: "bf16[1, 32, s27, 128]" = mul_85 + mul_86;  mul_85 = mul_86 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_87: "bf16[1, 8, s27, 128]" = key_states_9 * cos_12;  cos_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:53 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_19: "bf16[1, 8, s27, 64]" = key_states_9[(Ellipsis, slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:54 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_19: "bf16[1, 8, s27, 64]" = key_states_9[(Ellipsis, slice(64, None, None))];  key_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:55 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_19: "bf16[1, 8, s27, 64]" = -x2_19;  x2_19 = None
        cat_20: "bf16[1, 8, s27, 128]" = torch.cat((neg_19, x1_19), dim = -1);  neg_19 = x1_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:81 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_88: "bf16[1, 8, s27, 128]" = cat_20 * sin_12;  cat_20 = sin_12 = None
        k_embed_9: "bf16[1, 8, s27, 128]" = mul_87 + mul_88;  mul_87 = mul_88 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_425: "bf16[1, 8, 1, s27, 128]" = k_embed_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_9 = None
        hidden_states_93: "bf16[1, 8, 4, s27, 128]" = getitem_425.expand(1, 8, 4, s27, 128);  getitem_425 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_9: "bf16[1, 32, s27, 128]" = hidden_states_93.reshape(1, 32, s27, 128);  hidden_states_93 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_430: "bf16[1, 8, 1, s27, 128]" = value_states_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_9 = None
        hidden_states_94: "bf16[1, 8, 4, s27, 128]" = getitem_430.expand(1, 8, 4, s27, 128);  getitem_430 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_9: "bf16[1, 32, s27, 128]" = hidden_states_94.reshape(1, 32, s27, 128);  hidden_states_94 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_9: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_36: "bf16[1, 32, s27, 128]" = torch._C._nn.scaled_dot_product_attention(q_embed_9, key_9, value_9, attn_mask = attention_mask_9, dropout_p = 0.0, scale = 0.08838834764831845, is_causal = False);  q_embed_9 = key_9 = value_9 = attention_mask_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_40: "bf16[1, s27, 32, 128]" = attn_output_36.transpose(1, 2);  attn_output_36 = None
        attn_output_37: "bf16[1, s27, 32, 128]" = transpose_40.contiguous();  transpose_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:181 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_29: "bf16[1, s27, 4096]" = attn_output_37.reshape(1, s27, -1);  attn_output_37 = None
        attn_output_38: "bf16[1, s27, 4096]" = reshape_29.contiguous();  reshape_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:182 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_39: "bf16[1, s27, 5120]" = torch._C._nn.linear(attn_output_38, l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_38 = l_self_modules_layers_modules_9_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:241 in forward, code: hidden_states = residual + hidden_states
        hidden_states_95: "bf16[1, s27, 5120]" = hidden_states_89 + attn_output_39;  hidden_states_89 = attn_output_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_96: "f32[1, s27, 5120]" = hidden_states_95.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_20: "f32[1, s27, 5120]" = hidden_states_96.pow(2)
        variance_19: "f32[1, s27, 1]" = pow_20.mean(-1, keepdim = True);  pow_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_59: "f32[1, s27, 1]" = variance_19 + 1e-05;  variance_19 = None
        rsqrt_19: "f32[1, s27, 1]" = torch.rsqrt(add_59);  add_59 = None
        hidden_states_97: "f32[1, s27, 5120]" = hidden_states_96 * rsqrt_19;  hidden_states_96 = rsqrt_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_44: "bf16[1, s27, 5120]" = hidden_states_97.to(torch.bfloat16);  hidden_states_97 = None
        hidden_states_98: "bf16[1, s27, 5120]" = l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ * to_44;  l_self_modules_layers_modules_9_modules_post_attention_layernorm_parameters_weight_ = to_44 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_67: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_98, l_self_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_9_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_9: "bf16[1, s27, 14336]" = torch.nn.functional.silu(linear_67);  linear_67 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:47 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_68: "bf16[1, s27, 14336]" = torch._C._nn.linear(hidden_states_98, l_self_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_98 = l_self_modules_layers_modules_9_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_91: "bf16[1, s27, 14336]" = silu_9 * linear_68;  silu_9 = linear_68 = None
        down_proj_9: "bf16[1, s27, 5120]" = torch._C._nn.linear(mul_91, l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_91 = l_self_modules_layers_modules_9_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:247 in forward, code: hidden_states = residual + hidden_states
        hidden_states_99: "bf16[1, s27, 5120]" = hidden_states_95 + down_proj_9;  hidden_states_95 = down_proj_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_400: "f32[1, s27, 5120]" = hidden_states_99.to(torch.float32);  hidden_states_99 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_81: "f32[1, s27, 5120]" = hidden_states_400.pow(2)
        variance_80: "f32[1, s27, 1]" = pow_81.mean(-1, keepdim = True);  pow_81 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_241: "f32[1, s27, 1]" = variance_80 + 1e-05;  variance_80 = None
        rsqrt_80: "f32[1, s27, 1]" = torch.rsqrt(add_241);  add_241 = None
        hidden_states_401: "f32[1, s27, 5120]" = hidden_states_400 * rsqrt_80;  hidden_states_400 = rsqrt_80 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/mistral/modeling_mistral.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_166: "bf16[1, s27, 5120]" = hidden_states_401.to(torch.bfloat16);  hidden_states_401 = None
        hidden_states_402: "bf16[1, s27, 5120]" = l_self_modules_norm_parameters_weight_ * to_166;  l_self_modules_norm_parameters_weight_ = to_166 = None
        return (hidden_states_402,)
        
