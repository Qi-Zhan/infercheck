class GraphModule(torch.nn.Module):
    def forward(self, s70: "Sym(s70)", L_input_ids_: "i64[1, s70]", L_self_modules_wte_parameters_weight_: "f32[50257, 768]", s9: "Sym(s70)", L_position_ids_: "i64[1, s70]", L_self_modules_wpe_parameters_weight_: "f32[1024, 768]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_0_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_1_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_2_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_3_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_4_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_5_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_6_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_7_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_8_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_9_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_10_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "f32[768]", L_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "f32[768]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "f32[2304]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "f32[768, 2304]", L_self_modules_h_modules_11_modules_attn_buffers_bias_: "b8[1, 1, 1024, 1024]", L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "f32[768, 768]", L_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "f32[768]", L_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "f32[768]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "f32[3072]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "f32[768, 3072]", L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_: "f32[768]", L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "f32[3072, 768]", L_self_modules_ln_f_parameters_weight_: "f32[768]", L_self_modules_ln_f_parameters_bias_: "f32[768]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_wpe_parameters_weight_ = L_self_modules_wpe_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_buffers_bias_ = L_self_modules_h_modules_0_modules_attn_buffers_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_buffers_bias_ = L_self_modules_h_modules_1_modules_attn_buffers_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_buffers_bias_ = L_self_modules_h_modules_2_modules_attn_buffers_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_buffers_bias_ = L_self_modules_h_modules_3_modules_attn_buffers_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_buffers_bias_ = L_self_modules_h_modules_4_modules_attn_buffers_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_buffers_bias_ = L_self_modules_h_modules_5_modules_attn_buffers_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_buffers_bias_ = L_self_modules_h_modules_6_modules_attn_buffers_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_buffers_bias_ = L_self_modules_h_modules_7_modules_attn_buffers_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_8_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_8_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_8_modules_attn_buffers_bias_ = L_self_modules_h_modules_8_modules_attn_buffers_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_8_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_8_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_9_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_9_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_9_modules_attn_buffers_bias_ = L_self_modules_h_modules_9_modules_attn_buffers_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_9_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_9_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_10_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_10_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_10_modules_attn_buffers_bias_ = L_self_modules_h_modules_10_modules_attn_buffers_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_10_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_10_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_11_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_11_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_11_modules_attn_buffers_bias_ = L_self_modules_h_modules_11_modules_attn_buffers_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_11_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_11_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:819 in forward, code: input_ids = input_ids.view(-1, input_shape[-1])
        input_ids: "i64[1, s70]" = l_input_ids_.view(-1, s70);  l_input_ids_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:855 in forward, code: inputs_embeds = self.wte(input_ids)
        inputs_embeds: "f32[1, s70, 768]" = torch.nn.functional.embedding(input_ids, l_self_modules_wte_parameters_weight_, None, None, 2.0, False, False);  input_ids = l_self_modules_wte_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:859 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s70]" = torch.arange(0, s70, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:865 in forward, code: position_embeds = self.wpe(position_ids)
        position_embeds: "f32[1, s70, 768]" = torch.nn.functional.embedding(l_position_ids_, l_self_modules_wpe_parameters_weight_, None, None, 2.0, False, False);  l_self_modules_wpe_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:866 in forward, code: hidden_states = inputs_embeds + position_embeds.to(inputs_embeds.device)
        to: "f32[1, s70, 768]" = position_embeds.to(device(type='cpu'));  position_embeds = None
        hidden_states: "f32[1, s70, 768]" = inputs_embeds + to;  inputs_embeds = to = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_15: "i64[1, 1]" = l_position_ids_[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_15 - 1;  getitem_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s70]" = torch.diff(l_position_ids_, prepend = first_dummy_value, dim = -1);  l_position_ids_ = first_dummy_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s70]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s70]" = ne.cumsum(-1);  ne = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s70]" = torch.arange(s70, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s70]" = kv_arange;  kv_arange = None
        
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
        _vmap_increment_nesting_2 = torch._functorch.predispatch._vmap_increment_nesting(s70, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._functorch.predispatch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._functorch.predispatch._vmap_increment_nesting(s70, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._functorch.predispatch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype = torch.bool)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = le.to(device(type='cpu'));  le = None
        result_1: "b8[]" = result.__and__(to_1);  result = to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:99 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2]);  child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3]);  packed_sequence_mask = child = child_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1);  index = index_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_2: "b8[]" = eq.to(device(type='cpu'));  eq = None
        result_2: "b8[]" = result_1.__and__(to_2);  result_1 = to_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[s70]" = torch._functorch.predispatch._remove_batch_dim(result_2, 4, s70, 0);  result_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[s70, s70]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs, 3, s70, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, s70, s70]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_1, 2, 1, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, s70, s70]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_2, 1, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:521 in eager_mask, code: mask = torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=dtype), min_dtype)
        tensor: "f32[]" = torch.tensor(0.0, device = device(type='cpu'), dtype = torch.float32)
        mask: "f32[1, 1, s70, s70]" = torch.where(causal_mask, tensor, -3.4028234663852886e+38);  causal_mask = tensor = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:909 in forward, code: hidden_states = self.drop(hidden_states)
        hidden_states_1: "f32[1, s70, 768]" = torch.nn.functional.dropout(hidden_states, 0.1, False, False);  hidden_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_2: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_1, (768,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_1: "f32[s70, 768]" = hidden_states_2.view(-1, 768);  hidden_states_2 = None
        x: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_, view_1, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = view_1 = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_11 = torch.Size([1, s70, 2304])
        x_1: "f32[1, s70, 2304]" = x.view(size_11);  x = size_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split = x_1.split(768, dim = 2);  x_1 = None
        query_states: "f32[1, s70, 768]" = split[0]
        key_states: "f32[1, s70, 768]" = split[1]
        value_states: "f32[1, s70, 768]" = split[2];  split = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_3: "f32[1, s70, 12, 64]" = key_states.view((1, s70, -1, 64));  key_states = None
        key_states_1: "f32[1, 12, s70, 64]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_4: "f32[1, s70, 12, 64]" = value_states.view((1, s70, -1, 64));  value_states = None
        value_states_1: "f32[1, 12, s70, 64]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_5: "f32[1, s70, 12, 64]" = query_states.view((1, s70, -1, 64));  query_states = None
        query_states_1: "f32[1, 12, s70, 64]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_3: "f32[1, 12, 64, s70]" = key_states_1.transpose(-1, -2);  key_states_1 = None
        attn_weights: "f32[1, 12, s70, s70]" = torch.matmul(query_states_1, transpose_3);  query_states_1 = transpose_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_1: "Sym(0)" = s70 - s70
        causal_mask_1: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_0_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_1, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_0_modules_attn_buffers_bias_ = sub_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_3: "f32[1, 12, s70, s70]" = attn_weights.to(torch.float32);  attn_weights = None
        attn_weights_1: "f32[1, 12, s70, s70]" = torch.where(causal_mask_1, to_3, mask_value);  causal_mask_1 = to_3 = mask_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_2: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_2: "f32[1, 12, s70, s70]" = attn_weights_1 + causal_mask_2;  attn_weights_1 = causal_mask_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_3: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_2, dim = -1);  attn_weights_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_4: "f32[1, 12, s70, s70]" = attn_weights_3.type(torch.float32);  attn_weights_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_5: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_4, 0.1, False, False);  attn_weights_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_5, value_states_1);  attn_weights_5 = value_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_1: "f32[1, s70, 12, 64]" = attn_output.transpose(1, 2);  attn_output = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape: "f32[1, s70, 768]" = attn_output_1.reshape(1, s70, -1);  attn_output_1 = None
        attn_output_2: "f32[1, s70, 768]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_6: "f32[s70, 768]" = attn_output_2.view(-1, 768);  attn_output_2 = None
        x_2: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_, view_6, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = view_6 = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_19 = torch.Size([1, s70, 768])
        x_3: "f32[1, s70, 768]" = x_2.view(size_19);  x_2 = size_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_3: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_3, 0.1, False, False);  x_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_3: "f32[1, s70, 768]" = attn_output_3 + hidden_states_1;  attn_output_3 = hidden_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_4: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_3, (768,), l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_8: "f32[s70, 768]" = hidden_states_4.view(-1, 768);  hidden_states_4 = None
        x_4: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_, view_8, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = view_8 = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_21 = torch.Size([1, s70, 3072])
        x_5: "f32[1, s70, 3072]" = x_4.view(size_21);  x_4 = size_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul: "f32[1, s70, 3072]" = 0.5 * x_5
        pow_1: "f32[1, s70, 3072]" = torch.pow(x_5, 3.0)
        mul_1: "f32[1, s70, 3072]" = 0.044715 * pow_1;  pow_1 = None
        add_4: "f32[1, s70, 3072]" = x_5 + mul_1;  x_5 = mul_1 = None
        mul_2: "f32[1, s70, 3072]" = 0.7978845608028654 * add_4;  add_4 = None
        tanh: "f32[1, s70, 3072]" = torch.tanh(mul_2);  mul_2 = None
        add_5: "f32[1, s70, 3072]" = 1.0 + tanh;  tanh = None
        hidden_states_5: "f32[1, s70, 3072]" = mul * add_5;  mul = add_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_10: "f32[s70, 3072]" = hidden_states_5.view(-1, 3072);  hidden_states_5 = None
        x_6: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_, view_10, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = view_10 = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_23 = torch.Size([1, s70, 768])
        x_7: "f32[1, s70, 768]" = x_6.view(size_23);  x_6 = size_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_6: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_7, 0.1, False, False);  x_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_7: "f32[1, s70, 768]" = hidden_states_3 + hidden_states_6;  hidden_states_3 = hidden_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_8: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_7, (768,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_12: "f32[s70, 768]" = hidden_states_8.view(-1, 768);  hidden_states_8 = None
        x_8: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_, view_12, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = view_12 = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_25 = torch.Size([1, s70, 2304])
        x_9: "f32[1, s70, 2304]" = x_8.view(size_25);  x_8 = size_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_1 = x_9.split(768, dim = 2);  x_9 = None
        query_states_2: "f32[1, s70, 768]" = split_1[0]
        key_states_2: "f32[1, s70, 768]" = split_1[1]
        value_states_2: "f32[1, s70, 768]" = split_1[2];  split_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_14: "f32[1, s70, 12, 64]" = key_states_2.view((1, s70, -1, 64));  key_states_2 = None
        key_states_3: "f32[1, 12, s70, 64]" = view_14.transpose(1, 2);  view_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_15: "f32[1, s70, 12, 64]" = value_states_2.view((1, s70, -1, 64));  value_states_2 = None
        value_states_3: "f32[1, 12, s70, 64]" = view_15.transpose(1, 2);  view_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_16: "f32[1, s70, 12, 64]" = query_states_2.view((1, s70, -1, 64));  query_states_2 = None
        query_states_3: "f32[1, 12, s70, 64]" = view_16.transpose(1, 2);  view_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_8: "f32[1, 12, 64, s70]" = key_states_3.transpose(-1, -2);  key_states_3 = None
        attn_weights_6: "f32[1, 12, s70, s70]" = torch.matmul(query_states_3, transpose_8);  query_states_3 = transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_2: "Sym(0)" = s70 - s70
        causal_mask_3: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_1_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_2, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_1_modules_attn_buffers_bias_ = sub_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_1: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_4: "f32[1, 12, s70, s70]" = attn_weights_6.to(torch.float32);  attn_weights_6 = None
        attn_weights_7: "f32[1, 12, s70, s70]" = torch.where(causal_mask_3, to_4, mask_value_1);  causal_mask_3 = to_4 = mask_value_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_4: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_8: "f32[1, 12, s70, s70]" = attn_weights_7 + causal_mask_4;  attn_weights_7 = causal_mask_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_9: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_8, dim = -1);  attn_weights_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_10: "f32[1, 12, s70, s70]" = attn_weights_9.type(torch.float32);  attn_weights_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_11: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_10, 0.1, False, False);  attn_weights_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_4: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_11, value_states_3);  attn_weights_11 = value_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_5: "f32[1, s70, 12, 64]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_1: "f32[1, s70, 768]" = attn_output_5.reshape(1, s70, -1);  attn_output_5 = None
        attn_output_6: "f32[1, s70, 768]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_17: "f32[s70, 768]" = attn_output_6.view(-1, 768);  attn_output_6 = None
        x_10: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_, view_17, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = view_17 = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_33 = torch.Size([1, s70, 768])
        x_11: "f32[1, s70, 768]" = x_10.view(size_33);  x_10 = size_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_7: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_11, 0.1, False, False);  x_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_9: "f32[1, s70, 768]" = attn_output_7 + hidden_states_7;  attn_output_7 = hidden_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_10: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_9, (768,), l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_19: "f32[s70, 768]" = hidden_states_10.view(-1, 768);  hidden_states_10 = None
        x_12: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_, view_19, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = view_19 = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_35 = torch.Size([1, s70, 3072])
        x_13: "f32[1, s70, 3072]" = x_12.view(size_35);  x_12 = size_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_4: "f32[1, s70, 3072]" = 0.5 * x_13
        pow_2: "f32[1, s70, 3072]" = torch.pow(x_13, 3.0)
        mul_5: "f32[1, s70, 3072]" = 0.044715 * pow_2;  pow_2 = None
        add_9: "f32[1, s70, 3072]" = x_13 + mul_5;  x_13 = mul_5 = None
        mul_6: "f32[1, s70, 3072]" = 0.7978845608028654 * add_9;  add_9 = None
        tanh_1: "f32[1, s70, 3072]" = torch.tanh(mul_6);  mul_6 = None
        add_10: "f32[1, s70, 3072]" = 1.0 + tanh_1;  tanh_1 = None
        hidden_states_11: "f32[1, s70, 3072]" = mul_4 * add_10;  mul_4 = add_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_21: "f32[s70, 3072]" = hidden_states_11.view(-1, 3072);  hidden_states_11 = None
        x_14: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_, view_21, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = view_21 = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_37 = torch.Size([1, s70, 768])
        x_15: "f32[1, s70, 768]" = x_14.view(size_37);  x_14 = size_37 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_12: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_15, 0.1, False, False);  x_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_13: "f32[1, s70, 768]" = hidden_states_9 + hidden_states_12;  hidden_states_9 = hidden_states_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_14: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_13, (768,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_23: "f32[s70, 768]" = hidden_states_14.view(-1, 768);  hidden_states_14 = None
        x_16: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_, view_23, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = view_23 = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_39 = torch.Size([1, s70, 2304])
        x_17: "f32[1, s70, 2304]" = x_16.view(size_39);  x_16 = size_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_2 = x_17.split(768, dim = 2);  x_17 = None
        query_states_4: "f32[1, s70, 768]" = split_2[0]
        key_states_4: "f32[1, s70, 768]" = split_2[1]
        value_states_4: "f32[1, s70, 768]" = split_2[2];  split_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_25: "f32[1, s70, 12, 64]" = key_states_4.view((1, s70, -1, 64));  key_states_4 = None
        key_states_5: "f32[1, 12, s70, 64]" = view_25.transpose(1, 2);  view_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_26: "f32[1, s70, 12, 64]" = value_states_4.view((1, s70, -1, 64));  value_states_4 = None
        value_states_5: "f32[1, 12, s70, 64]" = view_26.transpose(1, 2);  view_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_27: "f32[1, s70, 12, 64]" = query_states_4.view((1, s70, -1, 64));  query_states_4 = None
        query_states_5: "f32[1, 12, s70, 64]" = view_27.transpose(1, 2);  view_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_13: "f32[1, 12, 64, s70]" = key_states_5.transpose(-1, -2);  key_states_5 = None
        attn_weights_12: "f32[1, 12, s70, s70]" = torch.matmul(query_states_5, transpose_13);  query_states_5 = transpose_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_3: "Sym(0)" = s70 - s70
        causal_mask_5: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_2_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_3, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_2_modules_attn_buffers_bias_ = sub_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_2: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_5: "f32[1, 12, s70, s70]" = attn_weights_12.to(torch.float32);  attn_weights_12 = None
        attn_weights_13: "f32[1, 12, s70, s70]" = torch.where(causal_mask_5, to_5, mask_value_2);  causal_mask_5 = to_5 = mask_value_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_6: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_14: "f32[1, 12, s70, s70]" = attn_weights_13 + causal_mask_6;  attn_weights_13 = causal_mask_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_15: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_14, dim = -1);  attn_weights_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_16: "f32[1, 12, s70, s70]" = attn_weights_15.type(torch.float32);  attn_weights_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_17: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_16, 0.1, False, False);  attn_weights_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_8: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_17, value_states_5);  attn_weights_17 = value_states_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_9: "f32[1, s70, 12, 64]" = attn_output_8.transpose(1, 2);  attn_output_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_2: "f32[1, s70, 768]" = attn_output_9.reshape(1, s70, -1);  attn_output_9 = None
        attn_output_10: "f32[1, s70, 768]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_28: "f32[s70, 768]" = attn_output_10.view(-1, 768);  attn_output_10 = None
        x_18: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_, view_28, l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = view_28 = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_47 = torch.Size([1, s70, 768])
        x_19: "f32[1, s70, 768]" = x_18.view(size_47);  x_18 = size_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_11: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_19, 0.1, False, False);  x_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_15: "f32[1, s70, 768]" = attn_output_11 + hidden_states_13;  attn_output_11 = hidden_states_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_16: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_15, (768,), l_self_modules_h_modules_2_modules_ln_2_parameters_weight_, l_self_modules_h_modules_2_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_30: "f32[s70, 768]" = hidden_states_16.view(-1, 768);  hidden_states_16 = None
        x_20: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_, view_30, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = view_30 = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_49 = torch.Size([1, s70, 3072])
        x_21: "f32[1, s70, 3072]" = x_20.view(size_49);  x_20 = size_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_8: "f32[1, s70, 3072]" = 0.5 * x_21
        pow_3: "f32[1, s70, 3072]" = torch.pow(x_21, 3.0)
        mul_9: "f32[1, s70, 3072]" = 0.044715 * pow_3;  pow_3 = None
        add_14: "f32[1, s70, 3072]" = x_21 + mul_9;  x_21 = mul_9 = None
        mul_10: "f32[1, s70, 3072]" = 0.7978845608028654 * add_14;  add_14 = None
        tanh_2: "f32[1, s70, 3072]" = torch.tanh(mul_10);  mul_10 = None
        add_15: "f32[1, s70, 3072]" = 1.0 + tanh_2;  tanh_2 = None
        hidden_states_17: "f32[1, s70, 3072]" = mul_8 * add_15;  mul_8 = add_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_32: "f32[s70, 3072]" = hidden_states_17.view(-1, 3072);  hidden_states_17 = None
        x_22: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_, view_32, l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_ = view_32 = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_51 = torch.Size([1, s70, 768])
        x_23: "f32[1, s70, 768]" = x_22.view(size_51);  x_22 = size_51 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_18: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_23, 0.1, False, False);  x_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_19: "f32[1, s70, 768]" = hidden_states_15 + hidden_states_18;  hidden_states_15 = hidden_states_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_20: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_19, (768,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_34: "f32[s70, 768]" = hidden_states_20.view(-1, 768);  hidden_states_20 = None
        x_24: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_, view_34, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = view_34 = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_53 = torch.Size([1, s70, 2304])
        x_25: "f32[1, s70, 2304]" = x_24.view(size_53);  x_24 = size_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_3 = x_25.split(768, dim = 2);  x_25 = None
        query_states_6: "f32[1, s70, 768]" = split_3[0]
        key_states_6: "f32[1, s70, 768]" = split_3[1]
        value_states_6: "f32[1, s70, 768]" = split_3[2];  split_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_36: "f32[1, s70, 12, 64]" = key_states_6.view((1, s70, -1, 64));  key_states_6 = None
        key_states_7: "f32[1, 12, s70, 64]" = view_36.transpose(1, 2);  view_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_37: "f32[1, s70, 12, 64]" = value_states_6.view((1, s70, -1, 64));  value_states_6 = None
        value_states_7: "f32[1, 12, s70, 64]" = view_37.transpose(1, 2);  view_37 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_38: "f32[1, s70, 12, 64]" = query_states_6.view((1, s70, -1, 64));  query_states_6 = None
        query_states_7: "f32[1, 12, s70, 64]" = view_38.transpose(1, 2);  view_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_18: "f32[1, 12, 64, s70]" = key_states_7.transpose(-1, -2);  key_states_7 = None
        attn_weights_18: "f32[1, 12, s70, s70]" = torch.matmul(query_states_7, transpose_18);  query_states_7 = transpose_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_4: "Sym(0)" = s70 - s70
        causal_mask_7: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_3_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_4, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_3_modules_attn_buffers_bias_ = sub_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_3: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_6: "f32[1, 12, s70, s70]" = attn_weights_18.to(torch.float32);  attn_weights_18 = None
        attn_weights_19: "f32[1, 12, s70, s70]" = torch.where(causal_mask_7, to_6, mask_value_3);  causal_mask_7 = to_6 = mask_value_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_8: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_20: "f32[1, 12, s70, s70]" = attn_weights_19 + causal_mask_8;  attn_weights_19 = causal_mask_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_21: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_20, dim = -1);  attn_weights_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_22: "f32[1, 12, s70, s70]" = attn_weights_21.type(torch.float32);  attn_weights_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_23: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_22, 0.1, False, False);  attn_weights_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_12: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_23, value_states_7);  attn_weights_23 = value_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_13: "f32[1, s70, 12, 64]" = attn_output_12.transpose(1, 2);  attn_output_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_3: "f32[1, s70, 768]" = attn_output_13.reshape(1, s70, -1);  attn_output_13 = None
        attn_output_14: "f32[1, s70, 768]" = reshape_3.contiguous();  reshape_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_39: "f32[s70, 768]" = attn_output_14.view(-1, 768);  attn_output_14 = None
        x_26: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_, view_39, l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = view_39 = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_61 = torch.Size([1, s70, 768])
        x_27: "f32[1, s70, 768]" = x_26.view(size_61);  x_26 = size_61 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_15: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_27, 0.1, False, False);  x_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_21: "f32[1, s70, 768]" = attn_output_15 + hidden_states_19;  attn_output_15 = hidden_states_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_22: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_21, (768,), l_self_modules_h_modules_3_modules_ln_2_parameters_weight_, l_self_modules_h_modules_3_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_41: "f32[s70, 768]" = hidden_states_22.view(-1, 768);  hidden_states_22 = None
        x_28: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_, view_41, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = view_41 = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_63 = torch.Size([1, s70, 3072])
        x_29: "f32[1, s70, 3072]" = x_28.view(size_63);  x_28 = size_63 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_12: "f32[1, s70, 3072]" = 0.5 * x_29
        pow_4: "f32[1, s70, 3072]" = torch.pow(x_29, 3.0)
        mul_13: "f32[1, s70, 3072]" = 0.044715 * pow_4;  pow_4 = None
        add_19: "f32[1, s70, 3072]" = x_29 + mul_13;  x_29 = mul_13 = None
        mul_14: "f32[1, s70, 3072]" = 0.7978845608028654 * add_19;  add_19 = None
        tanh_3: "f32[1, s70, 3072]" = torch.tanh(mul_14);  mul_14 = None
        add_20: "f32[1, s70, 3072]" = 1.0 + tanh_3;  tanh_3 = None
        hidden_states_23: "f32[1, s70, 3072]" = mul_12 * add_20;  mul_12 = add_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_43: "f32[s70, 3072]" = hidden_states_23.view(-1, 3072);  hidden_states_23 = None
        x_30: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_, view_43, l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_ = view_43 = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_65 = torch.Size([1, s70, 768])
        x_31: "f32[1, s70, 768]" = x_30.view(size_65);  x_30 = size_65 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_24: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_31, 0.1, False, False);  x_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_25: "f32[1, s70, 768]" = hidden_states_21 + hidden_states_24;  hidden_states_21 = hidden_states_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_26: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_25, (768,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_45: "f32[s70, 768]" = hidden_states_26.view(-1, 768);  hidden_states_26 = None
        x_32: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_, view_45, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = view_45 = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_67 = torch.Size([1, s70, 2304])
        x_33: "f32[1, s70, 2304]" = x_32.view(size_67);  x_32 = size_67 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_4 = x_33.split(768, dim = 2);  x_33 = None
        query_states_8: "f32[1, s70, 768]" = split_4[0]
        key_states_8: "f32[1, s70, 768]" = split_4[1]
        value_states_8: "f32[1, s70, 768]" = split_4[2];  split_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_47: "f32[1, s70, 12, 64]" = key_states_8.view((1, s70, -1, 64));  key_states_8 = None
        key_states_9: "f32[1, 12, s70, 64]" = view_47.transpose(1, 2);  view_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_48: "f32[1, s70, 12, 64]" = value_states_8.view((1, s70, -1, 64));  value_states_8 = None
        value_states_9: "f32[1, 12, s70, 64]" = view_48.transpose(1, 2);  view_48 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_49: "f32[1, s70, 12, 64]" = query_states_8.view((1, s70, -1, 64));  query_states_8 = None
        query_states_9: "f32[1, 12, s70, 64]" = view_49.transpose(1, 2);  view_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_23: "f32[1, 12, 64, s70]" = key_states_9.transpose(-1, -2);  key_states_9 = None
        attn_weights_24: "f32[1, 12, s70, s70]" = torch.matmul(query_states_9, transpose_23);  query_states_9 = transpose_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_5: "Sym(0)" = s70 - s70
        causal_mask_9: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_4_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_5, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_4_modules_attn_buffers_bias_ = sub_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_4: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_7: "f32[1, 12, s70, s70]" = attn_weights_24.to(torch.float32);  attn_weights_24 = None
        attn_weights_25: "f32[1, 12, s70, s70]" = torch.where(causal_mask_9, to_7, mask_value_4);  causal_mask_9 = to_7 = mask_value_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_10: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_26: "f32[1, 12, s70, s70]" = attn_weights_25 + causal_mask_10;  attn_weights_25 = causal_mask_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_27: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_26, dim = -1);  attn_weights_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_28: "f32[1, 12, s70, s70]" = attn_weights_27.type(torch.float32);  attn_weights_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_29: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_28, 0.1, False, False);  attn_weights_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_16: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_29, value_states_9);  attn_weights_29 = value_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_17: "f32[1, s70, 12, 64]" = attn_output_16.transpose(1, 2);  attn_output_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_4: "f32[1, s70, 768]" = attn_output_17.reshape(1, s70, -1);  attn_output_17 = None
        attn_output_18: "f32[1, s70, 768]" = reshape_4.contiguous();  reshape_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_50: "f32[s70, 768]" = attn_output_18.view(-1, 768);  attn_output_18 = None
        x_34: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_, view_50, l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = view_50 = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_75 = torch.Size([1, s70, 768])
        x_35: "f32[1, s70, 768]" = x_34.view(size_75);  x_34 = size_75 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_19: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_35, 0.1, False, False);  x_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_27: "f32[1, s70, 768]" = attn_output_19 + hidden_states_25;  attn_output_19 = hidden_states_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_28: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_27, (768,), l_self_modules_h_modules_4_modules_ln_2_parameters_weight_, l_self_modules_h_modules_4_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_52: "f32[s70, 768]" = hidden_states_28.view(-1, 768);  hidden_states_28 = None
        x_36: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_, view_52, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = view_52 = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_77 = torch.Size([1, s70, 3072])
        x_37: "f32[1, s70, 3072]" = x_36.view(size_77);  x_36 = size_77 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_16: "f32[1, s70, 3072]" = 0.5 * x_37
        pow_5: "f32[1, s70, 3072]" = torch.pow(x_37, 3.0)
        mul_17: "f32[1, s70, 3072]" = 0.044715 * pow_5;  pow_5 = None
        add_24: "f32[1, s70, 3072]" = x_37 + mul_17;  x_37 = mul_17 = None
        mul_18: "f32[1, s70, 3072]" = 0.7978845608028654 * add_24;  add_24 = None
        tanh_4: "f32[1, s70, 3072]" = torch.tanh(mul_18);  mul_18 = None
        add_25: "f32[1, s70, 3072]" = 1.0 + tanh_4;  tanh_4 = None
        hidden_states_29: "f32[1, s70, 3072]" = mul_16 * add_25;  mul_16 = add_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_54: "f32[s70, 3072]" = hidden_states_29.view(-1, 3072);  hidden_states_29 = None
        x_38: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_, view_54, l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_ = view_54 = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_79 = torch.Size([1, s70, 768])
        x_39: "f32[1, s70, 768]" = x_38.view(size_79);  x_38 = size_79 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_30: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_39, 0.1, False, False);  x_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_31: "f32[1, s70, 768]" = hidden_states_27 + hidden_states_30;  hidden_states_27 = hidden_states_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_32: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_31, (768,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_56: "f32[s70, 768]" = hidden_states_32.view(-1, 768);  hidden_states_32 = None
        x_40: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_, view_56, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = view_56 = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_81 = torch.Size([1, s70, 2304])
        x_41: "f32[1, s70, 2304]" = x_40.view(size_81);  x_40 = size_81 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_5 = x_41.split(768, dim = 2);  x_41 = None
        query_states_10: "f32[1, s70, 768]" = split_5[0]
        key_states_10: "f32[1, s70, 768]" = split_5[1]
        value_states_10: "f32[1, s70, 768]" = split_5[2];  split_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_58: "f32[1, s70, 12, 64]" = key_states_10.view((1, s70, -1, 64));  key_states_10 = None
        key_states_11: "f32[1, 12, s70, 64]" = view_58.transpose(1, 2);  view_58 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_59: "f32[1, s70, 12, 64]" = value_states_10.view((1, s70, -1, 64));  value_states_10 = None
        value_states_11: "f32[1, 12, s70, 64]" = view_59.transpose(1, 2);  view_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_60: "f32[1, s70, 12, 64]" = query_states_10.view((1, s70, -1, 64));  query_states_10 = None
        query_states_11: "f32[1, 12, s70, 64]" = view_60.transpose(1, 2);  view_60 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_28: "f32[1, 12, 64, s70]" = key_states_11.transpose(-1, -2);  key_states_11 = None
        attn_weights_30: "f32[1, 12, s70, s70]" = torch.matmul(query_states_11, transpose_28);  query_states_11 = transpose_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_6: "Sym(0)" = s70 - s70
        causal_mask_11: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_5_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_6, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_5_modules_attn_buffers_bias_ = sub_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_5: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_8: "f32[1, 12, s70, s70]" = attn_weights_30.to(torch.float32);  attn_weights_30 = None
        attn_weights_31: "f32[1, 12, s70, s70]" = torch.where(causal_mask_11, to_8, mask_value_5);  causal_mask_11 = to_8 = mask_value_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_12: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_32: "f32[1, 12, s70, s70]" = attn_weights_31 + causal_mask_12;  attn_weights_31 = causal_mask_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_33: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_32, dim = -1);  attn_weights_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_34: "f32[1, 12, s70, s70]" = attn_weights_33.type(torch.float32);  attn_weights_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_35: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_34, 0.1, False, False);  attn_weights_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_20: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_35, value_states_11);  attn_weights_35 = value_states_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_21: "f32[1, s70, 12, 64]" = attn_output_20.transpose(1, 2);  attn_output_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_5: "f32[1, s70, 768]" = attn_output_21.reshape(1, s70, -1);  attn_output_21 = None
        attn_output_22: "f32[1, s70, 768]" = reshape_5.contiguous();  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_61: "f32[s70, 768]" = attn_output_22.view(-1, 768);  attn_output_22 = None
        x_42: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_, view_61, l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = view_61 = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_89 = torch.Size([1, s70, 768])
        x_43: "f32[1, s70, 768]" = x_42.view(size_89);  x_42 = size_89 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_23: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_43, 0.1, False, False);  x_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_33: "f32[1, s70, 768]" = attn_output_23 + hidden_states_31;  attn_output_23 = hidden_states_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_34: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_33, (768,), l_self_modules_h_modules_5_modules_ln_2_parameters_weight_, l_self_modules_h_modules_5_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_63: "f32[s70, 768]" = hidden_states_34.view(-1, 768);  hidden_states_34 = None
        x_44: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_, view_63, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = view_63 = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_91 = torch.Size([1, s70, 3072])
        x_45: "f32[1, s70, 3072]" = x_44.view(size_91);  x_44 = size_91 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_20: "f32[1, s70, 3072]" = 0.5 * x_45
        pow_6: "f32[1, s70, 3072]" = torch.pow(x_45, 3.0)
        mul_21: "f32[1, s70, 3072]" = 0.044715 * pow_6;  pow_6 = None
        add_29: "f32[1, s70, 3072]" = x_45 + mul_21;  x_45 = mul_21 = None
        mul_22: "f32[1, s70, 3072]" = 0.7978845608028654 * add_29;  add_29 = None
        tanh_5: "f32[1, s70, 3072]" = torch.tanh(mul_22);  mul_22 = None
        add_30: "f32[1, s70, 3072]" = 1.0 + tanh_5;  tanh_5 = None
        hidden_states_35: "f32[1, s70, 3072]" = mul_20 * add_30;  mul_20 = add_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_65: "f32[s70, 3072]" = hidden_states_35.view(-1, 3072);  hidden_states_35 = None
        x_46: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_, view_65, l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_ = view_65 = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_93 = torch.Size([1, s70, 768])
        x_47: "f32[1, s70, 768]" = x_46.view(size_93);  x_46 = size_93 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_36: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_47, 0.1, False, False);  x_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_37: "f32[1, s70, 768]" = hidden_states_33 + hidden_states_36;  hidden_states_33 = hidden_states_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_38: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_37, (768,), l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_67: "f32[s70, 768]" = hidden_states_38.view(-1, 768);  hidden_states_38 = None
        x_48: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_, view_67, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = view_67 = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_95 = torch.Size([1, s70, 2304])
        x_49: "f32[1, s70, 2304]" = x_48.view(size_95);  x_48 = size_95 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_6 = x_49.split(768, dim = 2);  x_49 = None
        query_states_12: "f32[1, s70, 768]" = split_6[0]
        key_states_12: "f32[1, s70, 768]" = split_6[1]
        value_states_12: "f32[1, s70, 768]" = split_6[2];  split_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_69: "f32[1, s70, 12, 64]" = key_states_12.view((1, s70, -1, 64));  key_states_12 = None
        key_states_13: "f32[1, 12, s70, 64]" = view_69.transpose(1, 2);  view_69 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_70: "f32[1, s70, 12, 64]" = value_states_12.view((1, s70, -1, 64));  value_states_12 = None
        value_states_13: "f32[1, 12, s70, 64]" = view_70.transpose(1, 2);  view_70 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_71: "f32[1, s70, 12, 64]" = query_states_12.view((1, s70, -1, 64));  query_states_12 = None
        query_states_13: "f32[1, 12, s70, 64]" = view_71.transpose(1, 2);  view_71 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_33: "f32[1, 12, 64, s70]" = key_states_13.transpose(-1, -2);  key_states_13 = None
        attn_weights_36: "f32[1, 12, s70, s70]" = torch.matmul(query_states_13, transpose_33);  query_states_13 = transpose_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_7: "Sym(0)" = s70 - s70
        causal_mask_13: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_6_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_7, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_6_modules_attn_buffers_bias_ = sub_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_6: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_9: "f32[1, 12, s70, s70]" = attn_weights_36.to(torch.float32);  attn_weights_36 = None
        attn_weights_37: "f32[1, 12, s70, s70]" = torch.where(causal_mask_13, to_9, mask_value_6);  causal_mask_13 = to_9 = mask_value_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_14: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_38: "f32[1, 12, s70, s70]" = attn_weights_37 + causal_mask_14;  attn_weights_37 = causal_mask_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_39: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_38, dim = -1);  attn_weights_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_40: "f32[1, 12, s70, s70]" = attn_weights_39.type(torch.float32);  attn_weights_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_41: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_40, 0.1, False, False);  attn_weights_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_24: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_41, value_states_13);  attn_weights_41 = value_states_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_25: "f32[1, s70, 12, 64]" = attn_output_24.transpose(1, 2);  attn_output_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_6: "f32[1, s70, 768]" = attn_output_25.reshape(1, s70, -1);  attn_output_25 = None
        attn_output_26: "f32[1, s70, 768]" = reshape_6.contiguous();  reshape_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_72: "f32[s70, 768]" = attn_output_26.view(-1, 768);  attn_output_26 = None
        x_50: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_, view_72, l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_ = view_72 = l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_103 = torch.Size([1, s70, 768])
        x_51: "f32[1, s70, 768]" = x_50.view(size_103);  x_50 = size_103 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_27: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_51, 0.1, False, False);  x_51 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_39: "f32[1, s70, 768]" = attn_output_27 + hidden_states_37;  attn_output_27 = hidden_states_37 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_40: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_39, (768,), l_self_modules_h_modules_6_modules_ln_2_parameters_weight_, l_self_modules_h_modules_6_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_74: "f32[s70, 768]" = hidden_states_40.view(-1, 768);  hidden_states_40 = None
        x_52: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_, view_74, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = view_74 = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_105 = torch.Size([1, s70, 3072])
        x_53: "f32[1, s70, 3072]" = x_52.view(size_105);  x_52 = size_105 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_24: "f32[1, s70, 3072]" = 0.5 * x_53
        pow_7: "f32[1, s70, 3072]" = torch.pow(x_53, 3.0)
        mul_25: "f32[1, s70, 3072]" = 0.044715 * pow_7;  pow_7 = None
        add_34: "f32[1, s70, 3072]" = x_53 + mul_25;  x_53 = mul_25 = None
        mul_26: "f32[1, s70, 3072]" = 0.7978845608028654 * add_34;  add_34 = None
        tanh_6: "f32[1, s70, 3072]" = torch.tanh(mul_26);  mul_26 = None
        add_35: "f32[1, s70, 3072]" = 1.0 + tanh_6;  tanh_6 = None
        hidden_states_41: "f32[1, s70, 3072]" = mul_24 * add_35;  mul_24 = add_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_76: "f32[s70, 3072]" = hidden_states_41.view(-1, 3072);  hidden_states_41 = None
        x_54: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_, view_76, l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_ = view_76 = l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_107 = torch.Size([1, s70, 768])
        x_55: "f32[1, s70, 768]" = x_54.view(size_107);  x_54 = size_107 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_42: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_55, 0.1, False, False);  x_55 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_43: "f32[1, s70, 768]" = hidden_states_39 + hidden_states_42;  hidden_states_39 = hidden_states_42 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_44: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_43, (768,), l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_78: "f32[s70, 768]" = hidden_states_44.view(-1, 768);  hidden_states_44 = None
        x_56: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_, view_78, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = view_78 = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_109 = torch.Size([1, s70, 2304])
        x_57: "f32[1, s70, 2304]" = x_56.view(size_109);  x_56 = size_109 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_7 = x_57.split(768, dim = 2);  x_57 = None
        query_states_14: "f32[1, s70, 768]" = split_7[0]
        key_states_14: "f32[1, s70, 768]" = split_7[1]
        value_states_14: "f32[1, s70, 768]" = split_7[2];  split_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_80: "f32[1, s70, 12, 64]" = key_states_14.view((1, s70, -1, 64));  key_states_14 = None
        key_states_15: "f32[1, 12, s70, 64]" = view_80.transpose(1, 2);  view_80 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_81: "f32[1, s70, 12, 64]" = value_states_14.view((1, s70, -1, 64));  value_states_14 = None
        value_states_15: "f32[1, 12, s70, 64]" = view_81.transpose(1, 2);  view_81 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_82: "f32[1, s70, 12, 64]" = query_states_14.view((1, s70, -1, 64));  query_states_14 = None
        query_states_15: "f32[1, 12, s70, 64]" = view_82.transpose(1, 2);  view_82 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_38: "f32[1, 12, 64, s70]" = key_states_15.transpose(-1, -2);  key_states_15 = None
        attn_weights_42: "f32[1, 12, s70, s70]" = torch.matmul(query_states_15, transpose_38);  query_states_15 = transpose_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_8: "Sym(0)" = s70 - s70
        causal_mask_15: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_7_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_8, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_7_modules_attn_buffers_bias_ = sub_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_7: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_10: "f32[1, 12, s70, s70]" = attn_weights_42.to(torch.float32);  attn_weights_42 = None
        attn_weights_43: "f32[1, 12, s70, s70]" = torch.where(causal_mask_15, to_10, mask_value_7);  causal_mask_15 = to_10 = mask_value_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_16: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_44: "f32[1, 12, s70, s70]" = attn_weights_43 + causal_mask_16;  attn_weights_43 = causal_mask_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_45: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_44, dim = -1);  attn_weights_44 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_46: "f32[1, 12, s70, s70]" = attn_weights_45.type(torch.float32);  attn_weights_45 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_47: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_46, 0.1, False, False);  attn_weights_46 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_28: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_47, value_states_15);  attn_weights_47 = value_states_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_29: "f32[1, s70, 12, 64]" = attn_output_28.transpose(1, 2);  attn_output_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_7: "f32[1, s70, 768]" = attn_output_29.reshape(1, s70, -1);  attn_output_29 = None
        attn_output_30: "f32[1, s70, 768]" = reshape_7.contiguous();  reshape_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_83: "f32[s70, 768]" = attn_output_30.view(-1, 768);  attn_output_30 = None
        x_58: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_, view_83, l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_ = view_83 = l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_117 = torch.Size([1, s70, 768])
        x_59: "f32[1, s70, 768]" = x_58.view(size_117);  x_58 = size_117 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_31: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_59, 0.1, False, False);  x_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_45: "f32[1, s70, 768]" = attn_output_31 + hidden_states_43;  attn_output_31 = hidden_states_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_46: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_45, (768,), l_self_modules_h_modules_7_modules_ln_2_parameters_weight_, l_self_modules_h_modules_7_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_85: "f32[s70, 768]" = hidden_states_46.view(-1, 768);  hidden_states_46 = None
        x_60: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_, view_85, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = view_85 = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_119 = torch.Size([1, s70, 3072])
        x_61: "f32[1, s70, 3072]" = x_60.view(size_119);  x_60 = size_119 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_28: "f32[1, s70, 3072]" = 0.5 * x_61
        pow_8: "f32[1, s70, 3072]" = torch.pow(x_61, 3.0)
        mul_29: "f32[1, s70, 3072]" = 0.044715 * pow_8;  pow_8 = None
        add_39: "f32[1, s70, 3072]" = x_61 + mul_29;  x_61 = mul_29 = None
        mul_30: "f32[1, s70, 3072]" = 0.7978845608028654 * add_39;  add_39 = None
        tanh_7: "f32[1, s70, 3072]" = torch.tanh(mul_30);  mul_30 = None
        add_40: "f32[1, s70, 3072]" = 1.0 + tanh_7;  tanh_7 = None
        hidden_states_47: "f32[1, s70, 3072]" = mul_28 * add_40;  mul_28 = add_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_87: "f32[s70, 3072]" = hidden_states_47.view(-1, 3072);  hidden_states_47 = None
        x_62: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_, view_87, l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_ = view_87 = l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_121 = torch.Size([1, s70, 768])
        x_63: "f32[1, s70, 768]" = x_62.view(size_121);  x_62 = size_121 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_48: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_63, 0.1, False, False);  x_63 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_49: "f32[1, s70, 768]" = hidden_states_45 + hidden_states_48;  hidden_states_45 = hidden_states_48 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_50: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_49, (768,), l_self_modules_h_modules_8_modules_ln_1_parameters_weight_, l_self_modules_h_modules_8_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_89: "f32[s70, 768]" = hidden_states_50.view(-1, 768);  hidden_states_50 = None
        x_64: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_, view_89, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = view_89 = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_123 = torch.Size([1, s70, 2304])
        x_65: "f32[1, s70, 2304]" = x_64.view(size_123);  x_64 = size_123 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_8 = x_65.split(768, dim = 2);  x_65 = None
        query_states_16: "f32[1, s70, 768]" = split_8[0]
        key_states_16: "f32[1, s70, 768]" = split_8[1]
        value_states_16: "f32[1, s70, 768]" = split_8[2];  split_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_91: "f32[1, s70, 12, 64]" = key_states_16.view((1, s70, -1, 64));  key_states_16 = None
        key_states_17: "f32[1, 12, s70, 64]" = view_91.transpose(1, 2);  view_91 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_92: "f32[1, s70, 12, 64]" = value_states_16.view((1, s70, -1, 64));  value_states_16 = None
        value_states_17: "f32[1, 12, s70, 64]" = view_92.transpose(1, 2);  view_92 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_93: "f32[1, s70, 12, 64]" = query_states_16.view((1, s70, -1, 64));  query_states_16 = None
        query_states_17: "f32[1, 12, s70, 64]" = view_93.transpose(1, 2);  view_93 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_43: "f32[1, 12, 64, s70]" = key_states_17.transpose(-1, -2);  key_states_17 = None
        attn_weights_48: "f32[1, 12, s70, s70]" = torch.matmul(query_states_17, transpose_43);  query_states_17 = transpose_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_9: "Sym(0)" = s70 - s70
        causal_mask_17: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_8_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_9, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_8_modules_attn_buffers_bias_ = sub_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_8: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_11: "f32[1, 12, s70, s70]" = attn_weights_48.to(torch.float32);  attn_weights_48 = None
        attn_weights_49: "f32[1, 12, s70, s70]" = torch.where(causal_mask_17, to_11, mask_value_8);  causal_mask_17 = to_11 = mask_value_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_18: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_50: "f32[1, 12, s70, s70]" = attn_weights_49 + causal_mask_18;  attn_weights_49 = causal_mask_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_51: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_50, dim = -1);  attn_weights_50 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_52: "f32[1, 12, s70, s70]" = attn_weights_51.type(torch.float32);  attn_weights_51 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_53: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_52, 0.1, False, False);  attn_weights_52 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_32: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_53, value_states_17);  attn_weights_53 = value_states_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_33: "f32[1, s70, 12, 64]" = attn_output_32.transpose(1, 2);  attn_output_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_8: "f32[1, s70, 768]" = attn_output_33.reshape(1, s70, -1);  attn_output_33 = None
        attn_output_34: "f32[1, s70, 768]" = reshape_8.contiguous();  reshape_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_94: "f32[s70, 768]" = attn_output_34.view(-1, 768);  attn_output_34 = None
        x_66: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_, view_94, l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_ = view_94 = l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_131 = torch.Size([1, s70, 768])
        x_67: "f32[1, s70, 768]" = x_66.view(size_131);  x_66 = size_131 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_35: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_67, 0.1, False, False);  x_67 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_51: "f32[1, s70, 768]" = attn_output_35 + hidden_states_49;  attn_output_35 = hidden_states_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_52: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_51, (768,), l_self_modules_h_modules_8_modules_ln_2_parameters_weight_, l_self_modules_h_modules_8_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_96: "f32[s70, 768]" = hidden_states_52.view(-1, 768);  hidden_states_52 = None
        x_68: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_, view_96, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = view_96 = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_133 = torch.Size([1, s70, 3072])
        x_69: "f32[1, s70, 3072]" = x_68.view(size_133);  x_68 = size_133 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_32: "f32[1, s70, 3072]" = 0.5 * x_69
        pow_9: "f32[1, s70, 3072]" = torch.pow(x_69, 3.0)
        mul_33: "f32[1, s70, 3072]" = 0.044715 * pow_9;  pow_9 = None
        add_44: "f32[1, s70, 3072]" = x_69 + mul_33;  x_69 = mul_33 = None
        mul_34: "f32[1, s70, 3072]" = 0.7978845608028654 * add_44;  add_44 = None
        tanh_8: "f32[1, s70, 3072]" = torch.tanh(mul_34);  mul_34 = None
        add_45: "f32[1, s70, 3072]" = 1.0 + tanh_8;  tanh_8 = None
        hidden_states_53: "f32[1, s70, 3072]" = mul_32 * add_45;  mul_32 = add_45 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_98: "f32[s70, 3072]" = hidden_states_53.view(-1, 3072);  hidden_states_53 = None
        x_70: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_, view_98, l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_ = view_98 = l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_135 = torch.Size([1, s70, 768])
        x_71: "f32[1, s70, 768]" = x_70.view(size_135);  x_70 = size_135 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_54: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_71, 0.1, False, False);  x_71 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_55: "f32[1, s70, 768]" = hidden_states_51 + hidden_states_54;  hidden_states_51 = hidden_states_54 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_56: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_55, (768,), l_self_modules_h_modules_9_modules_ln_1_parameters_weight_, l_self_modules_h_modules_9_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_100: "f32[s70, 768]" = hidden_states_56.view(-1, 768);  hidden_states_56 = None
        x_72: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_, view_100, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = view_100 = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_137 = torch.Size([1, s70, 2304])
        x_73: "f32[1, s70, 2304]" = x_72.view(size_137);  x_72 = size_137 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_9 = x_73.split(768, dim = 2);  x_73 = None
        query_states_18: "f32[1, s70, 768]" = split_9[0]
        key_states_18: "f32[1, s70, 768]" = split_9[1]
        value_states_18: "f32[1, s70, 768]" = split_9[2];  split_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_102: "f32[1, s70, 12, 64]" = key_states_18.view((1, s70, -1, 64));  key_states_18 = None
        key_states_19: "f32[1, 12, s70, 64]" = view_102.transpose(1, 2);  view_102 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_103: "f32[1, s70, 12, 64]" = value_states_18.view((1, s70, -1, 64));  value_states_18 = None
        value_states_19: "f32[1, 12, s70, 64]" = view_103.transpose(1, 2);  view_103 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_104: "f32[1, s70, 12, 64]" = query_states_18.view((1, s70, -1, 64));  query_states_18 = None
        query_states_19: "f32[1, 12, s70, 64]" = view_104.transpose(1, 2);  view_104 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_48: "f32[1, 12, 64, s70]" = key_states_19.transpose(-1, -2);  key_states_19 = None
        attn_weights_54: "f32[1, 12, s70, s70]" = torch.matmul(query_states_19, transpose_48);  query_states_19 = transpose_48 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_10: "Sym(0)" = s70 - s70
        causal_mask_19: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_9_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_10, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_9_modules_attn_buffers_bias_ = sub_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_9: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_12: "f32[1, 12, s70, s70]" = attn_weights_54.to(torch.float32);  attn_weights_54 = None
        attn_weights_55: "f32[1, 12, s70, s70]" = torch.where(causal_mask_19, to_12, mask_value_9);  causal_mask_19 = to_12 = mask_value_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_20: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_56: "f32[1, 12, s70, s70]" = attn_weights_55 + causal_mask_20;  attn_weights_55 = causal_mask_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_57: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_56, dim = -1);  attn_weights_56 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_58: "f32[1, 12, s70, s70]" = attn_weights_57.type(torch.float32);  attn_weights_57 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_59: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_58, 0.1, False, False);  attn_weights_58 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_36: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_59, value_states_19);  attn_weights_59 = value_states_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_37: "f32[1, s70, 12, 64]" = attn_output_36.transpose(1, 2);  attn_output_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_9: "f32[1, s70, 768]" = attn_output_37.reshape(1, s70, -1);  attn_output_37 = None
        attn_output_38: "f32[1, s70, 768]" = reshape_9.contiguous();  reshape_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_105: "f32[s70, 768]" = attn_output_38.view(-1, 768);  attn_output_38 = None
        x_74: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_, view_105, l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_ = view_105 = l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_145 = torch.Size([1, s70, 768])
        x_75: "f32[1, s70, 768]" = x_74.view(size_145);  x_74 = size_145 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_39: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_75, 0.1, False, False);  x_75 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_57: "f32[1, s70, 768]" = attn_output_39 + hidden_states_55;  attn_output_39 = hidden_states_55 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_58: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_57, (768,), l_self_modules_h_modules_9_modules_ln_2_parameters_weight_, l_self_modules_h_modules_9_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_107: "f32[s70, 768]" = hidden_states_58.view(-1, 768);  hidden_states_58 = None
        x_76: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_, view_107, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = view_107 = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_147 = torch.Size([1, s70, 3072])
        x_77: "f32[1, s70, 3072]" = x_76.view(size_147);  x_76 = size_147 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_36: "f32[1, s70, 3072]" = 0.5 * x_77
        pow_10: "f32[1, s70, 3072]" = torch.pow(x_77, 3.0)
        mul_37: "f32[1, s70, 3072]" = 0.044715 * pow_10;  pow_10 = None
        add_49: "f32[1, s70, 3072]" = x_77 + mul_37;  x_77 = mul_37 = None
        mul_38: "f32[1, s70, 3072]" = 0.7978845608028654 * add_49;  add_49 = None
        tanh_9: "f32[1, s70, 3072]" = torch.tanh(mul_38);  mul_38 = None
        add_50: "f32[1, s70, 3072]" = 1.0 + tanh_9;  tanh_9 = None
        hidden_states_59: "f32[1, s70, 3072]" = mul_36 * add_50;  mul_36 = add_50 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_109: "f32[s70, 3072]" = hidden_states_59.view(-1, 3072);  hidden_states_59 = None
        x_78: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_, view_109, l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_ = view_109 = l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_149 = torch.Size([1, s70, 768])
        x_79: "f32[1, s70, 768]" = x_78.view(size_149);  x_78 = size_149 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_60: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_79, 0.1, False, False);  x_79 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_61: "f32[1, s70, 768]" = hidden_states_57 + hidden_states_60;  hidden_states_57 = hidden_states_60 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_62: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_61, (768,), l_self_modules_h_modules_10_modules_ln_1_parameters_weight_, l_self_modules_h_modules_10_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_111: "f32[s70, 768]" = hidden_states_62.view(-1, 768);  hidden_states_62 = None
        x_80: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_, view_111, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = view_111 = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_151 = torch.Size([1, s70, 2304])
        x_81: "f32[1, s70, 2304]" = x_80.view(size_151);  x_80 = size_151 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_10 = x_81.split(768, dim = 2);  x_81 = None
        query_states_20: "f32[1, s70, 768]" = split_10[0]
        key_states_20: "f32[1, s70, 768]" = split_10[1]
        value_states_20: "f32[1, s70, 768]" = split_10[2];  split_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_113: "f32[1, s70, 12, 64]" = key_states_20.view((1, s70, -1, 64));  key_states_20 = None
        key_states_21: "f32[1, 12, s70, 64]" = view_113.transpose(1, 2);  view_113 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_114: "f32[1, s70, 12, 64]" = value_states_20.view((1, s70, -1, 64));  value_states_20 = None
        value_states_21: "f32[1, 12, s70, 64]" = view_114.transpose(1, 2);  view_114 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_115: "f32[1, s70, 12, 64]" = query_states_20.view((1, s70, -1, 64));  query_states_20 = None
        query_states_21: "f32[1, 12, s70, 64]" = view_115.transpose(1, 2);  view_115 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_53: "f32[1, 12, 64, s70]" = key_states_21.transpose(-1, -2);  key_states_21 = None
        attn_weights_60: "f32[1, 12, s70, s70]" = torch.matmul(query_states_21, transpose_53);  query_states_21 = transpose_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_11: "Sym(0)" = s70 - s70
        causal_mask_21: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_10_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_11, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_10_modules_attn_buffers_bias_ = sub_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_10: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_13: "f32[1, 12, s70, s70]" = attn_weights_60.to(torch.float32);  attn_weights_60 = None
        attn_weights_61: "f32[1, 12, s70, s70]" = torch.where(causal_mask_21, to_13, mask_value_10);  causal_mask_21 = to_13 = mask_value_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_22: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_62: "f32[1, 12, s70, s70]" = attn_weights_61 + causal_mask_22;  attn_weights_61 = causal_mask_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_63: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_62, dim = -1);  attn_weights_62 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_64: "f32[1, 12, s70, s70]" = attn_weights_63.type(torch.float32);  attn_weights_63 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_65: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_64, 0.1, False, False);  attn_weights_64 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_40: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_65, value_states_21);  attn_weights_65 = value_states_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_41: "f32[1, s70, 12, 64]" = attn_output_40.transpose(1, 2);  attn_output_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_10: "f32[1, s70, 768]" = attn_output_41.reshape(1, s70, -1);  attn_output_41 = None
        attn_output_42: "f32[1, s70, 768]" = reshape_10.contiguous();  reshape_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_116: "f32[s70, 768]" = attn_output_42.view(-1, 768);  attn_output_42 = None
        x_82: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_, view_116, l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_ = view_116 = l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_159 = torch.Size([1, s70, 768])
        x_83: "f32[1, s70, 768]" = x_82.view(size_159);  x_82 = size_159 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_43: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_83, 0.1, False, False);  x_83 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_63: "f32[1, s70, 768]" = attn_output_43 + hidden_states_61;  attn_output_43 = hidden_states_61 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_64: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_63, (768,), l_self_modules_h_modules_10_modules_ln_2_parameters_weight_, l_self_modules_h_modules_10_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_118: "f32[s70, 768]" = hidden_states_64.view(-1, 768);  hidden_states_64 = None
        x_84: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_, view_118, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = view_118 = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_161 = torch.Size([1, s70, 3072])
        x_85: "f32[1, s70, 3072]" = x_84.view(size_161);  x_84 = size_161 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_40: "f32[1, s70, 3072]" = 0.5 * x_85
        pow_11: "f32[1, s70, 3072]" = torch.pow(x_85, 3.0)
        mul_41: "f32[1, s70, 3072]" = 0.044715 * pow_11;  pow_11 = None
        add_54: "f32[1, s70, 3072]" = x_85 + mul_41;  x_85 = mul_41 = None
        mul_42: "f32[1, s70, 3072]" = 0.7978845608028654 * add_54;  add_54 = None
        tanh_10: "f32[1, s70, 3072]" = torch.tanh(mul_42);  mul_42 = None
        add_55: "f32[1, s70, 3072]" = 1.0 + tanh_10;  tanh_10 = None
        hidden_states_65: "f32[1, s70, 3072]" = mul_40 * add_55;  mul_40 = add_55 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_120: "f32[s70, 3072]" = hidden_states_65.view(-1, 3072);  hidden_states_65 = None
        x_86: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_, view_120, l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_ = view_120 = l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_163 = torch.Size([1, s70, 768])
        x_87: "f32[1, s70, 768]" = x_86.view(size_163);  x_86 = size_163 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_66: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_87, 0.1, False, False);  x_87 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_67: "f32[1, s70, 768]" = hidden_states_63 + hidden_states_66;  hidden_states_63 = hidden_states_66 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_68: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_67, (768,), l_self_modules_h_modules_11_modules_ln_1_parameters_weight_, l_self_modules_h_modules_11_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_122: "f32[s70, 768]" = hidden_states_68.view(-1, 768);  hidden_states_68 = None
        x_88: "f32[s70, 2304]" = torch.addmm(l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_, view_122, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = view_122 = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_165 = torch.Size([1, s70, 2304])
        x_89: "f32[1, s70, 2304]" = x_88.view(size_165);  x_88 = size_165 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_11 = x_89.split(768, dim = 2);  x_89 = None
        query_states_22: "f32[1, s70, 768]" = split_11[0]
        key_states_22: "f32[1, s70, 768]" = split_11[1]
        value_states_22: "f32[1, s70, 768]" = split_11[2];  split_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_124: "f32[1, s70, 12, 64]" = key_states_22.view((1, s70, -1, 64));  key_states_22 = None
        key_states_23: "f32[1, 12, s70, 64]" = view_124.transpose(1, 2);  view_124 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_125: "f32[1, s70, 12, 64]" = value_states_22.view((1, s70, -1, 64));  value_states_22 = None
        value_states_23: "f32[1, 12, s70, 64]" = view_125.transpose(1, 2);  view_125 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_126: "f32[1, s70, 12, 64]" = query_states_22.view((1, s70, -1, 64));  query_states_22 = None
        query_states_23: "f32[1, 12, s70, 64]" = view_126.transpose(1, 2);  view_126 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:114 in eager_attention_forward, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_58: "f32[1, 12, 64, s70]" = key_states_23.transpose(-1, -2);  key_states_23 = None
        attn_weights_66: "f32[1, 12, s70, s70]" = torch.matmul(query_states_23, transpose_58);  query_states_23 = transpose_58 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:128 in eager_attention_forward, code: causal_mask = module.bias[:, :, key_length - query_length : key_length, :key_length]
        sub_12: "Sym(0)" = s70 - s70
        causal_mask_23: "b8[1, 1, s70, s70]" = l_self_modules_h_modules_11_modules_attn_buffers_bias_[(slice(None, None, None), slice(None, None, None), slice(sub_12, s70, None), slice(None, s70, None))];  l_self_modules_h_modules_11_modules_attn_buffers_bias_ = sub_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:132 in eager_attention_forward, code: mask_value = torch.full([], mask_value, dtype=attn_weights.dtype, device=attn_weights.device)
        mask_value_11: "f32[]" = torch.full([], -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:133 in eager_attention_forward, code: attn_weights = torch.where(causal_mask, attn_weights.to(attn_weights.dtype), mask_value)
        to_14: "f32[1, 12, s70, s70]" = attn_weights_66.to(torch.float32);  attn_weights_66 = None
        attn_weights_67: "f32[1, 12, s70, s70]" = torch.where(causal_mask_23, to_14, mask_value_11);  causal_mask_23 = to_14 = mask_value_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:137 in eager_attention_forward, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_24: "f32[1, 1, s70, s70]" = mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))];  mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:138 in eager_attention_forward, code: attn_weights = attn_weights + causal_mask
        attn_weights_68: "f32[1, 12, s70, s70]" = attn_weights_67 + causal_mask_24;  attn_weights_67 = causal_mask_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:140 in eager_attention_forward, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_69: "f32[1, 12, s70, s70]" = torch.nn.functional.softmax(attn_weights_68, dim = -1);  attn_weights_68 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:143 in eager_attention_forward, code: attn_weights = attn_weights.type(value.dtype)
        attn_weights_70: "f32[1, 12, s70, s70]" = attn_weights_69.type(torch.float32);  attn_weights_69 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:144 in eager_attention_forward, code: attn_weights = module.attn_dropout(attn_weights)
        attn_weights_71: "f32[1, 12, s70, s70]" = torch.nn.functional.dropout(attn_weights_70, 0.1, False, False);  attn_weights_70 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:150 in eager_attention_forward, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_44: "f32[1, 12, s70, 64]" = torch.matmul(attn_weights_71, value_states_23);  attn_weights_71 = value_states_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:151 in eager_attention_forward, code: attn_output = attn_output.transpose(1, 2)
        attn_output_45: "f32[1, s70, 12, 64]" = attn_output_44.transpose(1, 2);  attn_output_44 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_11: "f32[1, s70, 768]" = attn_output_45.reshape(1, s70, -1);  attn_output_45 = None
        attn_output_46: "f32[1, s70, 768]" = reshape_11.contiguous();  reshape_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_127: "f32[s70, 768]" = attn_output_46.view(-1, 768);  attn_output_46 = None
        x_90: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_, view_127, l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_ = view_127 = l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_173 = torch.Size([1, s70, 768])
        x_91: "f32[1, s70, 768]" = x_90.view(size_173);  x_90 = size_173 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_47: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_91, 0.1, False, False);  x_91 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_69: "f32[1, s70, 768]" = attn_output_47 + hidden_states_67;  attn_output_47 = hidden_states_67 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_70: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_69, (768,), l_self_modules_h_modules_11_modules_ln_2_parameters_weight_, l_self_modules_h_modules_11_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_129: "f32[s70, 768]" = hidden_states_70.view(-1, 768);  hidden_states_70 = None
        x_92: "f32[s70, 3072]" = torch.addmm(l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_, view_129, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = view_129 = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_175 = torch.Size([1, s70, 3072])
        x_93: "f32[1, s70, 3072]" = x_92.view(size_175);  x_92 = size_175 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_44: "f32[1, s70, 3072]" = 0.5 * x_93
        pow_12: "f32[1, s70, 3072]" = torch.pow(x_93, 3.0)
        mul_45: "f32[1, s70, 3072]" = 0.044715 * pow_12;  pow_12 = None
        add_59: "f32[1, s70, 3072]" = x_93 + mul_45;  x_93 = mul_45 = None
        mul_46: "f32[1, s70, 3072]" = 0.7978845608028654 * add_59;  add_59 = None
        tanh_11: "f32[1, s70, 3072]" = torch.tanh(mul_46);  mul_46 = None
        add_60: "f32[1, s70, 3072]" = 1.0 + tanh_11;  tanh_11 = None
        hidden_states_71: "f32[1, s70, 3072]" = mul_44 * add_60;  mul_44 = add_60 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_131: "f32[s70, 3072]" = hidden_states_71.view(-1, 3072);  hidden_states_71 = None
        x_94: "f32[s70, 768]" = torch.addmm(l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_, view_131, l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_ = view_131 = l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_177 = torch.Size([1, s70, 768])
        x_95: "f32[1, s70, 768]" = x_94.view(size_177);  x_94 = size_177 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_72: "f32[1, s70, 768]" = torch.nn.functional.dropout(x_95, 0.1, False, False);  x_95 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_73: "f32[1, s70, 768]" = hidden_states_69 + hidden_states_72;  hidden_states_69 = hidden_states_72 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:951 in forward, code: hidden_states = self.ln_f(hidden_states)
        hidden_states_74: "f32[1, s70, 768]" = torch.nn.functional.layer_norm(hidden_states_73, (768,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  hidden_states_73 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:953 in forward, code: hidden_states = hidden_states.view(output_shape)
        size_178 = torch.Size([-1, s70, 768]);  s70 = None
        hidden_states_75: "f32[1, s70, 768]" = hidden_states_74.view(size_178);  hidden_states_74 = size_178 = None
        return (hidden_states_75,)
        
