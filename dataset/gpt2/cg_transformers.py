class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s44)", L_input_ids_: "i64[s44]", L_self_modules_wte_parameters_weight_: "bf16[50257, 512]", s44: "Sym(s44)", L_position_ids_: "i64[s44]", L_self_modules_wpe_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "bf16[512, 1536]", L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "bf16[2048, 512]", L_self_modules_ln_f_parameters_weight_: "bf16[512]", L_self_modules_ln_f_parameters_bias_: "bf16[512]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_wpe_parameters_weight_ = L_self_modules_wpe_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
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
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:819 in forward, code: input_ids = input_ids.view(-1, input_shape[-1])
        input_ids: "i64[1, s44]" = l_input_ids_.view(-1, s44);  l_input_ids_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:855 in forward, code: inputs_embeds = self.wte(input_ids)
        inputs_embeds: "bf16[1, s44, 512]" = torch.nn.functional.embedding(input_ids, l_self_modules_wte_parameters_weight_, None, None, 2.0, False, False);  input_ids = l_self_modules_wte_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:859 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s44]" = torch.arange(0, s44, device = device(type='cpu'))
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:865 in forward, code: position_embeds = self.wpe(position_ids)
        position_embeds: "bf16[s44, 512]" = torch.nn.functional.embedding(l_position_ids_, l_self_modules_wpe_parameters_weight_, None, None, 2.0, False, False);  l_self_modules_wpe_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:866 in forward, code: hidden_states = inputs_embeds + position_embeds.to(inputs_embeds.device)
        to: "bf16[s44, 512]" = position_embeds.to(device(type='cpu'));  position_embeds = None
        hidden_states: "bf16[1, s44, 512]" = inputs_embeds + to;  inputs_embeds = to = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:739 in _preprocess_mask_arguments, code: position_ids = position_ids.expand(batch_size, -1)
        position_ids: "i64[1, s44]" = l_position_ids_.expand(1, -1);  l_position_ids_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_13: "i64[1, 1]" = position_ids[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_13 - 1;  getitem_13 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s44]" = torch.diff(position_ids, prepend = first_dummy_value, dim = -1);  position_ids = first_dummy_value = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne_1: "b8[1, s44]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s44]" = ne_1.cumsum(-1);  ne_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s44]" = torch.arange(s44, device = device(type='cpu'))
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s44]" = kv_arange;  kv_arange = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:386 in sdpa_mask_recent_torch, code: batch_arange = torch.arange(batch_size, device=cache_position.device)
        batch_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/masking_utils.py:387 in sdpa_mask_recent_torch, code: head_arange = torch.arange(1, device=cache_position.device)
        head_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions = torch._functorch.vmap.lazy_load_decompositions();  lazy_load_decompositions = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting = torch._C._functorch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child: "i64[]" = torch._C._functorch._add_batch_dim(batch_arange, 0, 1);  batch_arange = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_1 = torch._functorch.vmap.lazy_load_decompositions();  lazy_load_decompositions_1 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_1 = torch._C._functorch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_1: "i64[]" = torch._C._functorch._add_batch_dim(head_arange, 0, 2);  head_arange = child_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_2 = torch._functorch.vmap.lazy_load_decompositions();  lazy_load_decompositions_2 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_2 = torch._C._functorch._vmap_increment_nesting(s44, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._C._functorch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:313 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.vmap.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._C._functorch._vmap_increment_nesting(s44, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:159 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._C._functorch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype = torch.bool)
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2)
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = le.to(device(type='cpu'));  le = None
        result_1: "b8[]" = result.__and__(to_1);  result = to_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:100 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2]);  child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3]);  packed_sequence_mask = child = child_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1);  index = index_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:142 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_2: "b8[]" = eq.to(device(type='cpu'));  eq = None
        result_2: "b8[]" = result_1.__and__(to_2);  result_1 = to_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[s44]" = torch._C._functorch._remove_batch_dim(result_2, 4, s44, 0);  result_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._C._functorch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[s44, s44]" = torch._C._functorch._remove_batch_dim(batched_outputs, 3, s44, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._C._functorch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, s44, s44]" = torch._C._functorch._remove_batch_dim(batched_outputs_1, 2, 1, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._C._functorch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/torch/_functorch/vmap.py:184 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, s44, s44]" = torch._C._functorch._remove_batch_dim(batched_outputs_2, 1, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._C._functorch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:909 in forward, code: hidden_states = self.drop(hidden_states)
        hidden_states_1: "bf16[1, s44, 512]" = torch.nn.functional.dropout(hidden_states, 0.1, False, False);  hidden_states = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_2: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_1, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_1: "bf16[s44, 512]" = hidden_states_2.view(-1, 512);  hidden_states_2 = None
        x: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_, view_1, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = view_1 = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_11 = torch.Size([1, s44, 1536])
        x_1: "bf16[1, s44, 1536]" = x.view(size_11);  x = size_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split = x_1.split(512, dim = 2);  x_1 = None
        query_states: "bf16[1, s44, 512]" = split[0]
        key_states: "bf16[1, s44, 512]" = split[1]
        value_states: "bf16[1, s44, 512]" = split[2];  split = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_3: "bf16[1, s44, 8, 64]" = key_states.view((1, s44, -1, 64));  key_states = None
        key_states_1: "bf16[1, 8, s44, 64]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_4: "bf16[1, s44, 8, 64]" = value_states.view((1, s44, -1, 64));  value_states = None
        value_states_1: "bf16[1, 8, s44, 64]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_5: "bf16[1, s44, 8, 64]" = query_states.view((1, s44, -1, 64));  query_states = None
        query_states_1: "bf16[1, 8, s44, 64]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_1, key_states_1, value_states_1, attn_mask = attention_mask, dropout_p = 0.0, scale = None, is_causal = False);  query_states_1 = key_states_1 = value_states_1 = attention_mask = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_3: "bf16[1, s44, 8, 64]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "bf16[1, s44, 8, 64]" = transpose_3.contiguous();  transpose_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape: "bf16[1, s44, 512]" = attn_output_1.reshape(1, s44, -1);  attn_output_1 = None
        attn_output_2: "bf16[1, s44, 512]" = reshape.contiguous();  reshape = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_6: "bf16[s44, 512]" = attn_output_2.view(-1, 512);  attn_output_2 = None
        x_2: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_, view_6, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = view_6 = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_17 = torch.Size([1, s44, 512])
        x_3: "bf16[1, s44, 512]" = x_2.view(size_17);  x_2 = size_17 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_3: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_3, 0.1, False, False);  x_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_3: "bf16[1, s44, 512]" = attn_output_3 + hidden_states_1;  attn_output_3 = hidden_states_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_4: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_3, (512,), l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_8: "bf16[s44, 512]" = hidden_states_4.view(-1, 512);  hidden_states_4 = None
        x_4: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_, view_8, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = view_8 = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_19 = torch.Size([1, s44, 2048])
        x_5: "bf16[1, s44, 2048]" = x_4.view(size_19);  x_4 = size_19 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul: "bf16[1, s44, 2048]" = 0.5 * x_5
        pow_1: "bf16[1, s44, 2048]" = torch.pow(x_5, 3.0)
        mul_1: "bf16[1, s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
        add_3: "bf16[1, s44, 2048]" = x_5 + mul_1;  x_5 = mul_1 = None
        mul_2: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_3;  add_3 = None
        tanh: "bf16[1, s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
        add_4: "bf16[1, s44, 2048]" = 1.0 + tanh;  tanh = None
        hidden_states_5: "bf16[1, s44, 2048]" = mul * add_4;  mul = add_4 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_10: "bf16[s44, 2048]" = hidden_states_5.view(-1, 2048);  hidden_states_5 = None
        x_6: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_, view_10, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = view_10 = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_21 = torch.Size([1, s44, 512])
        x_7: "bf16[1, s44, 512]" = x_6.view(size_21);  x_6 = size_21 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_6: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_7, 0.1, False, False);  x_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_7: "bf16[1, s44, 512]" = hidden_states_3 + hidden_states_6;  hidden_states_3 = hidden_states_6 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_8: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_7, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_12: "bf16[s44, 512]" = hidden_states_8.view(-1, 512);  hidden_states_8 = None
        x_8: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_, view_12, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = view_12 = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_23 = torch.Size([1, s44, 1536])
        x_9: "bf16[1, s44, 1536]" = x_8.view(size_23);  x_8 = size_23 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_1 = x_9.split(512, dim = 2);  x_9 = None
        query_states_2: "bf16[1, s44, 512]" = split_1[0]
        key_states_2: "bf16[1, s44, 512]" = split_1[1]
        value_states_2: "bf16[1, s44, 512]" = split_1[2];  split_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_14: "bf16[1, s44, 8, 64]" = key_states_2.view((1, s44, -1, 64));  key_states_2 = None
        key_states_3: "bf16[1, 8, s44, 64]" = view_14.transpose(1, 2);  view_14 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_15: "bf16[1, s44, 8, 64]" = value_states_2.view((1, s44, -1, 64));  value_states_2 = None
        value_states_3: "bf16[1, 8, s44, 64]" = view_15.transpose(1, 2);  view_15 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_16: "bf16[1, s44, 8, 64]" = query_states_2.view((1, s44, -1, 64));  query_states_2 = None
        query_states_3: "bf16[1, 8, s44, 64]" = view_16.transpose(1, 2);  view_16 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_3, key_states_3, value_states_3, attn_mask = attention_mask_1, dropout_p = 0.0, scale = None, is_causal = False);  query_states_3 = key_states_3 = value_states_3 = attention_mask_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_7: "bf16[1, s44, 8, 64]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "bf16[1, s44, 8, 64]" = transpose_7.contiguous();  transpose_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_1: "bf16[1, s44, 512]" = attn_output_5.reshape(1, s44, -1);  attn_output_5 = None
        attn_output_6: "bf16[1, s44, 512]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_17: "bf16[s44, 512]" = attn_output_6.view(-1, 512);  attn_output_6 = None
        x_10: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_, view_17, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = view_17 = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_29 = torch.Size([1, s44, 512])
        x_11: "bf16[1, s44, 512]" = x_10.view(size_29);  x_10 = size_29 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_7: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_11, 0.1, False, False);  x_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_9: "bf16[1, s44, 512]" = attn_output_7 + hidden_states_7;  attn_output_7 = hidden_states_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_10: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_9, (512,), l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_19: "bf16[s44, 512]" = hidden_states_10.view(-1, 512);  hidden_states_10 = None
        x_12: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_, view_19, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = view_19 = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_31 = torch.Size([1, s44, 2048])
        x_13: "bf16[1, s44, 2048]" = x_12.view(size_31);  x_12 = size_31 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_4: "bf16[1, s44, 2048]" = 0.5 * x_13
        pow_2: "bf16[1, s44, 2048]" = torch.pow(x_13, 3.0)
        mul_5: "bf16[1, s44, 2048]" = 0.044715 * pow_2;  pow_2 = None
        add_7: "bf16[1, s44, 2048]" = x_13 + mul_5;  x_13 = mul_5 = None
        mul_6: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_7;  add_7 = None
        tanh_1: "bf16[1, s44, 2048]" = torch.tanh(mul_6);  mul_6 = None
        add_8: "bf16[1, s44, 2048]" = 1.0 + tanh_1;  tanh_1 = None
        hidden_states_11: "bf16[1, s44, 2048]" = mul_4 * add_8;  mul_4 = add_8 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_21: "bf16[s44, 2048]" = hidden_states_11.view(-1, 2048);  hidden_states_11 = None
        x_14: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_, view_21, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = view_21 = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_33 = torch.Size([1, s44, 512])
        x_15: "bf16[1, s44, 512]" = x_14.view(size_33);  x_14 = size_33 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_12: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_15, 0.1, False, False);  x_15 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_13: "bf16[1, s44, 512]" = hidden_states_9 + hidden_states_12;  hidden_states_9 = hidden_states_12 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_14: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_13, (512,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_23: "bf16[s44, 512]" = hidden_states_14.view(-1, 512);  hidden_states_14 = None
        x_16: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_, view_23, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = view_23 = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_35 = torch.Size([1, s44, 1536])
        x_17: "bf16[1, s44, 1536]" = x_16.view(size_35);  x_16 = size_35 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_2 = x_17.split(512, dim = 2);  x_17 = None
        query_states_4: "bf16[1, s44, 512]" = split_2[0]
        key_states_4: "bf16[1, s44, 512]" = split_2[1]
        value_states_4: "bf16[1, s44, 512]" = split_2[2];  split_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_25: "bf16[1, s44, 8, 64]" = key_states_4.view((1, s44, -1, 64));  key_states_4 = None
        key_states_5: "bf16[1, 8, s44, 64]" = view_25.transpose(1, 2);  view_25 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_26: "bf16[1, s44, 8, 64]" = value_states_4.view((1, s44, -1, 64));  value_states_4 = None
        value_states_5: "bf16[1, 8, s44, 64]" = view_26.transpose(1, 2);  view_26 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_27: "bf16[1, s44, 8, 64]" = query_states_4.view((1, s44, -1, 64));  query_states_4 = None
        query_states_5: "bf16[1, 8, s44, 64]" = view_27.transpose(1, 2);  view_27 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_2: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_8: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_5, key_states_5, value_states_5, attn_mask = attention_mask_2, dropout_p = 0.0, scale = None, is_causal = False);  query_states_5 = key_states_5 = value_states_5 = attention_mask_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_11: "bf16[1, s44, 8, 64]" = attn_output_8.transpose(1, 2);  attn_output_8 = None
        attn_output_9: "bf16[1, s44, 8, 64]" = transpose_11.contiguous();  transpose_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_2: "bf16[1, s44, 512]" = attn_output_9.reshape(1, s44, -1);  attn_output_9 = None
        attn_output_10: "bf16[1, s44, 512]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_28: "bf16[s44, 512]" = attn_output_10.view(-1, 512);  attn_output_10 = None
        x_18: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_, view_28, l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = view_28 = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_41 = torch.Size([1, s44, 512])
        x_19: "bf16[1, s44, 512]" = x_18.view(size_41);  x_18 = size_41 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_11: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_19, 0.1, False, False);  x_19 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_15: "bf16[1, s44, 512]" = attn_output_11 + hidden_states_13;  attn_output_11 = hidden_states_13 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_16: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_15, (512,), l_self_modules_h_modules_2_modules_ln_2_parameters_weight_, l_self_modules_h_modules_2_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_30: "bf16[s44, 512]" = hidden_states_16.view(-1, 512);  hidden_states_16 = None
        x_20: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_, view_30, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = view_30 = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_43 = torch.Size([1, s44, 2048])
        x_21: "bf16[1, s44, 2048]" = x_20.view(size_43);  x_20 = size_43 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_8: "bf16[1, s44, 2048]" = 0.5 * x_21
        pow_3: "bf16[1, s44, 2048]" = torch.pow(x_21, 3.0)
        mul_9: "bf16[1, s44, 2048]" = 0.044715 * pow_3;  pow_3 = None
        add_11: "bf16[1, s44, 2048]" = x_21 + mul_9;  x_21 = mul_9 = None
        mul_10: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_11;  add_11 = None
        tanh_2: "bf16[1, s44, 2048]" = torch.tanh(mul_10);  mul_10 = None
        add_12: "bf16[1, s44, 2048]" = 1.0 + tanh_2;  tanh_2 = None
        hidden_states_17: "bf16[1, s44, 2048]" = mul_8 * add_12;  mul_8 = add_12 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_32: "bf16[s44, 2048]" = hidden_states_17.view(-1, 2048);  hidden_states_17 = None
        x_22: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_, view_32, l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_ = view_32 = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_45 = torch.Size([1, s44, 512])
        x_23: "bf16[1, s44, 512]" = x_22.view(size_45);  x_22 = size_45 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_18: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_23, 0.1, False, False);  x_23 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_19: "bf16[1, s44, 512]" = hidden_states_15 + hidden_states_18;  hidden_states_15 = hidden_states_18 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_20: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_19, (512,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_34: "bf16[s44, 512]" = hidden_states_20.view(-1, 512);  hidden_states_20 = None
        x_24: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_, view_34, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = view_34 = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_47 = torch.Size([1, s44, 1536])
        x_25: "bf16[1, s44, 1536]" = x_24.view(size_47);  x_24 = size_47 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_3 = x_25.split(512, dim = 2);  x_25 = None
        query_states_6: "bf16[1, s44, 512]" = split_3[0]
        key_states_6: "bf16[1, s44, 512]" = split_3[1]
        value_states_6: "bf16[1, s44, 512]" = split_3[2];  split_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_36: "bf16[1, s44, 8, 64]" = key_states_6.view((1, s44, -1, 64));  key_states_6 = None
        key_states_7: "bf16[1, 8, s44, 64]" = view_36.transpose(1, 2);  view_36 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_37: "bf16[1, s44, 8, 64]" = value_states_6.view((1, s44, -1, 64));  value_states_6 = None
        value_states_7: "bf16[1, 8, s44, 64]" = view_37.transpose(1, 2);  view_37 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_38: "bf16[1, s44, 8, 64]" = query_states_6.view((1, s44, -1, 64));  query_states_6 = None
        query_states_7: "bf16[1, 8, s44, 64]" = view_38.transpose(1, 2);  view_38 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_3: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_12: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_7, key_states_7, value_states_7, attn_mask = attention_mask_3, dropout_p = 0.0, scale = None, is_causal = False);  query_states_7 = key_states_7 = value_states_7 = attention_mask_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_15: "bf16[1, s44, 8, 64]" = attn_output_12.transpose(1, 2);  attn_output_12 = None
        attn_output_13: "bf16[1, s44, 8, 64]" = transpose_15.contiguous();  transpose_15 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_3: "bf16[1, s44, 512]" = attn_output_13.reshape(1, s44, -1);  attn_output_13 = None
        attn_output_14: "bf16[1, s44, 512]" = reshape_3.contiguous();  reshape_3 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_39: "bf16[s44, 512]" = attn_output_14.view(-1, 512);  attn_output_14 = None
        x_26: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_, view_39, l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = view_39 = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_53 = torch.Size([1, s44, 512])
        x_27: "bf16[1, s44, 512]" = x_26.view(size_53);  x_26 = size_53 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_15: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_27, 0.1, False, False);  x_27 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_21: "bf16[1, s44, 512]" = attn_output_15 + hidden_states_19;  attn_output_15 = hidden_states_19 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_22: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_21, (512,), l_self_modules_h_modules_3_modules_ln_2_parameters_weight_, l_self_modules_h_modules_3_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_41: "bf16[s44, 512]" = hidden_states_22.view(-1, 512);  hidden_states_22 = None
        x_28: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_, view_41, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = view_41 = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_55 = torch.Size([1, s44, 2048])
        x_29: "bf16[1, s44, 2048]" = x_28.view(size_55);  x_28 = size_55 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_12: "bf16[1, s44, 2048]" = 0.5 * x_29
        pow_4: "bf16[1, s44, 2048]" = torch.pow(x_29, 3.0)
        mul_13: "bf16[1, s44, 2048]" = 0.044715 * pow_4;  pow_4 = None
        add_15: "bf16[1, s44, 2048]" = x_29 + mul_13;  x_29 = mul_13 = None
        mul_14: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_15;  add_15 = None
        tanh_3: "bf16[1, s44, 2048]" = torch.tanh(mul_14);  mul_14 = None
        add_16: "bf16[1, s44, 2048]" = 1.0 + tanh_3;  tanh_3 = None
        hidden_states_23: "bf16[1, s44, 2048]" = mul_12 * add_16;  mul_12 = add_16 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_43: "bf16[s44, 2048]" = hidden_states_23.view(-1, 2048);  hidden_states_23 = None
        x_30: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_, view_43, l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_ = view_43 = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_57 = torch.Size([1, s44, 512])
        x_31: "bf16[1, s44, 512]" = x_30.view(size_57);  x_30 = size_57 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_24: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_31, 0.1, False, False);  x_31 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_25: "bf16[1, s44, 512]" = hidden_states_21 + hidden_states_24;  hidden_states_21 = hidden_states_24 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_26: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_25, (512,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_45: "bf16[s44, 512]" = hidden_states_26.view(-1, 512);  hidden_states_26 = None
        x_32: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_, view_45, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = view_45 = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_59 = torch.Size([1, s44, 1536])
        x_33: "bf16[1, s44, 1536]" = x_32.view(size_59);  x_32 = size_59 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_4 = x_33.split(512, dim = 2);  x_33 = None
        query_states_8: "bf16[1, s44, 512]" = split_4[0]
        key_states_8: "bf16[1, s44, 512]" = split_4[1]
        value_states_8: "bf16[1, s44, 512]" = split_4[2];  split_4 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_47: "bf16[1, s44, 8, 64]" = key_states_8.view((1, s44, -1, 64));  key_states_8 = None
        key_states_9: "bf16[1, 8, s44, 64]" = view_47.transpose(1, 2);  view_47 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_48: "bf16[1, s44, 8, 64]" = value_states_8.view((1, s44, -1, 64));  value_states_8 = None
        value_states_9: "bf16[1, 8, s44, 64]" = view_48.transpose(1, 2);  view_48 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_49: "bf16[1, s44, 8, 64]" = query_states_8.view((1, s44, -1, 64));  query_states_8 = None
        query_states_9: "bf16[1, 8, s44, 64]" = view_49.transpose(1, 2);  view_49 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_4: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_16: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_9, key_states_9, value_states_9, attn_mask = attention_mask_4, dropout_p = 0.0, scale = None, is_causal = False);  query_states_9 = key_states_9 = value_states_9 = attention_mask_4 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_19: "bf16[1, s44, 8, 64]" = attn_output_16.transpose(1, 2);  attn_output_16 = None
        attn_output_17: "bf16[1, s44, 8, 64]" = transpose_19.contiguous();  transpose_19 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_4: "bf16[1, s44, 512]" = attn_output_17.reshape(1, s44, -1);  attn_output_17 = None
        attn_output_18: "bf16[1, s44, 512]" = reshape_4.contiguous();  reshape_4 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_50: "bf16[s44, 512]" = attn_output_18.view(-1, 512);  attn_output_18 = None
        x_34: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_, view_50, l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = view_50 = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_65 = torch.Size([1, s44, 512])
        x_35: "bf16[1, s44, 512]" = x_34.view(size_65);  x_34 = size_65 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_19: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_35, 0.1, False, False);  x_35 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_27: "bf16[1, s44, 512]" = attn_output_19 + hidden_states_25;  attn_output_19 = hidden_states_25 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_28: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_27, (512,), l_self_modules_h_modules_4_modules_ln_2_parameters_weight_, l_self_modules_h_modules_4_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_52: "bf16[s44, 512]" = hidden_states_28.view(-1, 512);  hidden_states_28 = None
        x_36: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_, view_52, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = view_52 = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_67 = torch.Size([1, s44, 2048])
        x_37: "bf16[1, s44, 2048]" = x_36.view(size_67);  x_36 = size_67 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_16: "bf16[1, s44, 2048]" = 0.5 * x_37
        pow_5: "bf16[1, s44, 2048]" = torch.pow(x_37, 3.0)
        mul_17: "bf16[1, s44, 2048]" = 0.044715 * pow_5;  pow_5 = None
        add_19: "bf16[1, s44, 2048]" = x_37 + mul_17;  x_37 = mul_17 = None
        mul_18: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_19;  add_19 = None
        tanh_4: "bf16[1, s44, 2048]" = torch.tanh(mul_18);  mul_18 = None
        add_20: "bf16[1, s44, 2048]" = 1.0 + tanh_4;  tanh_4 = None
        hidden_states_29: "bf16[1, s44, 2048]" = mul_16 * add_20;  mul_16 = add_20 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_54: "bf16[s44, 2048]" = hidden_states_29.view(-1, 2048);  hidden_states_29 = None
        x_38: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_, view_54, l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_ = view_54 = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_69 = torch.Size([1, s44, 512])
        x_39: "bf16[1, s44, 512]" = x_38.view(size_69);  x_38 = size_69 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_30: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_39, 0.1, False, False);  x_39 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_31: "bf16[1, s44, 512]" = hidden_states_27 + hidden_states_30;  hidden_states_27 = hidden_states_30 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_32: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_31, (512,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_56: "bf16[s44, 512]" = hidden_states_32.view(-1, 512);  hidden_states_32 = None
        x_40: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_, view_56, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = view_56 = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_71 = torch.Size([1, s44, 1536])
        x_41: "bf16[1, s44, 1536]" = x_40.view(size_71);  x_40 = size_71 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_5 = x_41.split(512, dim = 2);  x_41 = None
        query_states_10: "bf16[1, s44, 512]" = split_5[0]
        key_states_10: "bf16[1, s44, 512]" = split_5[1]
        value_states_10: "bf16[1, s44, 512]" = split_5[2];  split_5 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_58: "bf16[1, s44, 8, 64]" = key_states_10.view((1, s44, -1, 64));  key_states_10 = None
        key_states_11: "bf16[1, 8, s44, 64]" = view_58.transpose(1, 2);  view_58 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_59: "bf16[1, s44, 8, 64]" = value_states_10.view((1, s44, -1, 64));  value_states_10 = None
        value_states_11: "bf16[1, 8, s44, 64]" = view_59.transpose(1, 2);  view_59 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_60: "bf16[1, s44, 8, 64]" = query_states_10.view((1, s44, -1, 64));  query_states_10 = None
        query_states_11: "bf16[1, 8, s44, 64]" = view_60.transpose(1, 2);  view_60 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_5: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_20: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_11, key_states_11, value_states_11, attn_mask = attention_mask_5, dropout_p = 0.0, scale = None, is_causal = False);  query_states_11 = key_states_11 = value_states_11 = attention_mask_5 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_23: "bf16[1, s44, 8, 64]" = attn_output_20.transpose(1, 2);  attn_output_20 = None
        attn_output_21: "bf16[1, s44, 8, 64]" = transpose_23.contiguous();  transpose_23 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_5: "bf16[1, s44, 512]" = attn_output_21.reshape(1, s44, -1);  attn_output_21 = None
        attn_output_22: "bf16[1, s44, 512]" = reshape_5.contiguous();  reshape_5 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_61: "bf16[s44, 512]" = attn_output_22.view(-1, 512);  attn_output_22 = None
        x_42: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_, view_61, l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = view_61 = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_77 = torch.Size([1, s44, 512])
        x_43: "bf16[1, s44, 512]" = x_42.view(size_77);  x_42 = size_77 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_23: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_43, 0.1, False, False);  x_43 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_33: "bf16[1, s44, 512]" = attn_output_23 + hidden_states_31;  attn_output_23 = hidden_states_31 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_34: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_33, (512,), l_self_modules_h_modules_5_modules_ln_2_parameters_weight_, l_self_modules_h_modules_5_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_63: "bf16[s44, 512]" = hidden_states_34.view(-1, 512);  hidden_states_34 = None
        x_44: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_, view_63, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = view_63 = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_79 = torch.Size([1, s44, 2048])
        x_45: "bf16[1, s44, 2048]" = x_44.view(size_79);  x_44 = size_79 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_20: "bf16[1, s44, 2048]" = 0.5 * x_45
        pow_6: "bf16[1, s44, 2048]" = torch.pow(x_45, 3.0)
        mul_21: "bf16[1, s44, 2048]" = 0.044715 * pow_6;  pow_6 = None
        add_23: "bf16[1, s44, 2048]" = x_45 + mul_21;  x_45 = mul_21 = None
        mul_22: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_23;  add_23 = None
        tanh_5: "bf16[1, s44, 2048]" = torch.tanh(mul_22);  mul_22 = None
        add_24: "bf16[1, s44, 2048]" = 1.0 + tanh_5;  tanh_5 = None
        hidden_states_35: "bf16[1, s44, 2048]" = mul_20 * add_24;  mul_20 = add_24 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_65: "bf16[s44, 2048]" = hidden_states_35.view(-1, 2048);  hidden_states_35 = None
        x_46: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_, view_65, l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_ = view_65 = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_81 = torch.Size([1, s44, 512])
        x_47: "bf16[1, s44, 512]" = x_46.view(size_81);  x_46 = size_81 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_36: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_47, 0.1, False, False);  x_47 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_37: "bf16[1, s44, 512]" = hidden_states_33 + hidden_states_36;  hidden_states_33 = hidden_states_36 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_38: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_37, (512,), l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_67: "bf16[s44, 512]" = hidden_states_38.view(-1, 512);  hidden_states_38 = None
        x_48: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_, view_67, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = view_67 = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_83 = torch.Size([1, s44, 1536])
        x_49: "bf16[1, s44, 1536]" = x_48.view(size_83);  x_48 = size_83 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_6 = x_49.split(512, dim = 2);  x_49 = None
        query_states_12: "bf16[1, s44, 512]" = split_6[0]
        key_states_12: "bf16[1, s44, 512]" = split_6[1]
        value_states_12: "bf16[1, s44, 512]" = split_6[2];  split_6 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_69: "bf16[1, s44, 8, 64]" = key_states_12.view((1, s44, -1, 64));  key_states_12 = None
        key_states_13: "bf16[1, 8, s44, 64]" = view_69.transpose(1, 2);  view_69 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_70: "bf16[1, s44, 8, 64]" = value_states_12.view((1, s44, -1, 64));  value_states_12 = None
        value_states_13: "bf16[1, 8, s44, 64]" = view_70.transpose(1, 2);  view_70 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_71: "bf16[1, s44, 8, 64]" = query_states_12.view((1, s44, -1, 64));  query_states_12 = None
        query_states_13: "bf16[1, 8, s44, 64]" = view_71.transpose(1, 2);  view_71 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_6: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_24: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_13, key_states_13, value_states_13, attn_mask = attention_mask_6, dropout_p = 0.0, scale = None, is_causal = False);  query_states_13 = key_states_13 = value_states_13 = attention_mask_6 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_27: "bf16[1, s44, 8, 64]" = attn_output_24.transpose(1, 2);  attn_output_24 = None
        attn_output_25: "bf16[1, s44, 8, 64]" = transpose_27.contiguous();  transpose_27 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_6: "bf16[1, s44, 512]" = attn_output_25.reshape(1, s44, -1);  attn_output_25 = None
        attn_output_26: "bf16[1, s44, 512]" = reshape_6.contiguous();  reshape_6 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_72: "bf16[s44, 512]" = attn_output_26.view(-1, 512);  attn_output_26 = None
        x_50: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_, view_72, l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_ = view_72 = l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_89 = torch.Size([1, s44, 512])
        x_51: "bf16[1, s44, 512]" = x_50.view(size_89);  x_50 = size_89 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_27: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_51, 0.1, False, False);  x_51 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_39: "bf16[1, s44, 512]" = attn_output_27 + hidden_states_37;  attn_output_27 = hidden_states_37 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_40: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_39, (512,), l_self_modules_h_modules_6_modules_ln_2_parameters_weight_, l_self_modules_h_modules_6_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_74: "bf16[s44, 512]" = hidden_states_40.view(-1, 512);  hidden_states_40 = None
        x_52: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_, view_74, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = view_74 = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_91 = torch.Size([1, s44, 2048])
        x_53: "bf16[1, s44, 2048]" = x_52.view(size_91);  x_52 = size_91 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_24: "bf16[1, s44, 2048]" = 0.5 * x_53
        pow_7: "bf16[1, s44, 2048]" = torch.pow(x_53, 3.0)
        mul_25: "bf16[1, s44, 2048]" = 0.044715 * pow_7;  pow_7 = None
        add_27: "bf16[1, s44, 2048]" = x_53 + mul_25;  x_53 = mul_25 = None
        mul_26: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_27;  add_27 = None
        tanh_6: "bf16[1, s44, 2048]" = torch.tanh(mul_26);  mul_26 = None
        add_28: "bf16[1, s44, 2048]" = 1.0 + tanh_6;  tanh_6 = None
        hidden_states_41: "bf16[1, s44, 2048]" = mul_24 * add_28;  mul_24 = add_28 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_76: "bf16[s44, 2048]" = hidden_states_41.view(-1, 2048);  hidden_states_41 = None
        x_54: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_, view_76, l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_ = view_76 = l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_93 = torch.Size([1, s44, 512])
        x_55: "bf16[1, s44, 512]" = x_54.view(size_93);  x_54 = size_93 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_42: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_55, 0.1, False, False);  x_55 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_43: "bf16[1, s44, 512]" = hidden_states_39 + hidden_states_42;  hidden_states_39 = hidden_states_42 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_44: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_43, (512,), l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_78: "bf16[s44, 512]" = hidden_states_44.view(-1, 512);  hidden_states_44 = None
        x_56: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_, view_78, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = view_78 = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_95 = torch.Size([1, s44, 1536])
        x_57: "bf16[1, s44, 1536]" = x_56.view(size_95);  x_56 = size_95 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_7 = x_57.split(512, dim = 2);  x_57 = None
        query_states_14: "bf16[1, s44, 512]" = split_7[0]
        key_states_14: "bf16[1, s44, 512]" = split_7[1]
        value_states_14: "bf16[1, s44, 512]" = split_7[2];  split_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_80: "bf16[1, s44, 8, 64]" = key_states_14.view((1, s44, -1, 64));  key_states_14 = None
        key_states_15: "bf16[1, 8, s44, 64]" = view_80.transpose(1, 2);  view_80 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_81: "bf16[1, s44, 8, 64]" = value_states_14.view((1, s44, -1, 64));  value_states_14 = None
        value_states_15: "bf16[1, 8, s44, 64]" = view_81.transpose(1, 2);  view_81 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_82: "bf16[1, s44, 8, 64]" = query_states_14.view((1, s44, -1, 64));  query_states_14 = None
        query_states_15: "bf16[1, 8, s44, 64]" = view_82.transpose(1, 2);  view_82 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_7: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_28: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_15, key_states_15, value_states_15, attn_mask = attention_mask_7, dropout_p = 0.0, scale = None, is_causal = False);  query_states_15 = key_states_15 = value_states_15 = attention_mask_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_31: "bf16[1, s44, 8, 64]" = attn_output_28.transpose(1, 2);  attn_output_28 = None
        attn_output_29: "bf16[1, s44, 8, 64]" = transpose_31.contiguous();  transpose_31 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_7: "bf16[1, s44, 512]" = attn_output_29.reshape(1, s44, -1);  attn_output_29 = None
        attn_output_30: "bf16[1, s44, 512]" = reshape_7.contiguous();  reshape_7 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_83: "bf16[s44, 512]" = attn_output_30.view(-1, 512);  attn_output_30 = None
        x_58: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_, view_83, l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_ = view_83 = l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_101 = torch.Size([1, s44, 512])
        x_59: "bf16[1, s44, 512]" = x_58.view(size_101);  x_58 = size_101 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_31: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_59, 0.1, False, False);  x_59 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_45: "bf16[1, s44, 512]" = attn_output_31 + hidden_states_43;  attn_output_31 = hidden_states_43 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_46: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_45, (512,), l_self_modules_h_modules_7_modules_ln_2_parameters_weight_, l_self_modules_h_modules_7_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_85: "bf16[s44, 512]" = hidden_states_46.view(-1, 512);  hidden_states_46 = None
        x_60: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_, view_85, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = view_85 = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_103 = torch.Size([1, s44, 2048])
        x_61: "bf16[1, s44, 2048]" = x_60.view(size_103);  x_60 = size_103 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_28: "bf16[1, s44, 2048]" = 0.5 * x_61
        pow_8: "bf16[1, s44, 2048]" = torch.pow(x_61, 3.0)
        mul_29: "bf16[1, s44, 2048]" = 0.044715 * pow_8;  pow_8 = None
        add_31: "bf16[1, s44, 2048]" = x_61 + mul_29;  x_61 = mul_29 = None
        mul_30: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_31;  add_31 = None
        tanh_7: "bf16[1, s44, 2048]" = torch.tanh(mul_30);  mul_30 = None
        add_32: "bf16[1, s44, 2048]" = 1.0 + tanh_7;  tanh_7 = None
        hidden_states_47: "bf16[1, s44, 2048]" = mul_28 * add_32;  mul_28 = add_32 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_87: "bf16[s44, 2048]" = hidden_states_47.view(-1, 2048);  hidden_states_47 = None
        x_62: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_, view_87, l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_ = view_87 = l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_105 = torch.Size([1, s44, 512])
        x_63: "bf16[1, s44, 512]" = x_62.view(size_105);  x_62 = size_105 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_48: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_63, 0.1, False, False);  x_63 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_49: "bf16[1, s44, 512]" = hidden_states_45 + hidden_states_48;  hidden_states_45 = hidden_states_48 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_50: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_49, (512,), l_self_modules_h_modules_8_modules_ln_1_parameters_weight_, l_self_modules_h_modules_8_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_89: "bf16[s44, 512]" = hidden_states_50.view(-1, 512);  hidden_states_50 = None
        x_64: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_, view_89, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = view_89 = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_107 = torch.Size([1, s44, 1536])
        x_65: "bf16[1, s44, 1536]" = x_64.view(size_107);  x_64 = size_107 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_8 = x_65.split(512, dim = 2);  x_65 = None
        query_states_16: "bf16[1, s44, 512]" = split_8[0]
        key_states_16: "bf16[1, s44, 512]" = split_8[1]
        value_states_16: "bf16[1, s44, 512]" = split_8[2];  split_8 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_91: "bf16[1, s44, 8, 64]" = key_states_16.view((1, s44, -1, 64));  key_states_16 = None
        key_states_17: "bf16[1, 8, s44, 64]" = view_91.transpose(1, 2);  view_91 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_92: "bf16[1, s44, 8, 64]" = value_states_16.view((1, s44, -1, 64));  value_states_16 = None
        value_states_17: "bf16[1, 8, s44, 64]" = view_92.transpose(1, 2);  view_92 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_93: "bf16[1, s44, 8, 64]" = query_states_16.view((1, s44, -1, 64));  query_states_16 = None
        query_states_17: "bf16[1, 8, s44, 64]" = view_93.transpose(1, 2);  view_93 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_8: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_32: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_17, key_states_17, value_states_17, attn_mask = attention_mask_8, dropout_p = 0.0, scale = None, is_causal = False);  query_states_17 = key_states_17 = value_states_17 = attention_mask_8 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_35: "bf16[1, s44, 8, 64]" = attn_output_32.transpose(1, 2);  attn_output_32 = None
        attn_output_33: "bf16[1, s44, 8, 64]" = transpose_35.contiguous();  transpose_35 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_8: "bf16[1, s44, 512]" = attn_output_33.reshape(1, s44, -1);  attn_output_33 = None
        attn_output_34: "bf16[1, s44, 512]" = reshape_8.contiguous();  reshape_8 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_94: "bf16[s44, 512]" = attn_output_34.view(-1, 512);  attn_output_34 = None
        x_66: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_, view_94, l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_ = view_94 = l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_113 = torch.Size([1, s44, 512])
        x_67: "bf16[1, s44, 512]" = x_66.view(size_113);  x_66 = size_113 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_35: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_67, 0.1, False, False);  x_67 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_51: "bf16[1, s44, 512]" = attn_output_35 + hidden_states_49;  attn_output_35 = hidden_states_49 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_52: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_51, (512,), l_self_modules_h_modules_8_modules_ln_2_parameters_weight_, l_self_modules_h_modules_8_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_96: "bf16[s44, 512]" = hidden_states_52.view(-1, 512);  hidden_states_52 = None
        x_68: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_, view_96, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = view_96 = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_115 = torch.Size([1, s44, 2048])
        x_69: "bf16[1, s44, 2048]" = x_68.view(size_115);  x_68 = size_115 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_32: "bf16[1, s44, 2048]" = 0.5 * x_69
        pow_9: "bf16[1, s44, 2048]" = torch.pow(x_69, 3.0)
        mul_33: "bf16[1, s44, 2048]" = 0.044715 * pow_9;  pow_9 = None
        add_35: "bf16[1, s44, 2048]" = x_69 + mul_33;  x_69 = mul_33 = None
        mul_34: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_35;  add_35 = None
        tanh_8: "bf16[1, s44, 2048]" = torch.tanh(mul_34);  mul_34 = None
        add_36: "bf16[1, s44, 2048]" = 1.0 + tanh_8;  tanh_8 = None
        hidden_states_53: "bf16[1, s44, 2048]" = mul_32 * add_36;  mul_32 = add_36 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_98: "bf16[s44, 2048]" = hidden_states_53.view(-1, 2048);  hidden_states_53 = None
        x_70: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_, view_98, l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_ = view_98 = l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_117 = torch.Size([1, s44, 512])
        x_71: "bf16[1, s44, 512]" = x_70.view(size_117);  x_70 = size_117 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_54: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_71, 0.1, False, False);  x_71 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_55: "bf16[1, s44, 512]" = hidden_states_51 + hidden_states_54;  hidden_states_51 = hidden_states_54 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_56: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_55, (512,), l_self_modules_h_modules_9_modules_ln_1_parameters_weight_, l_self_modules_h_modules_9_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_100: "bf16[s44, 512]" = hidden_states_56.view(-1, 512);  hidden_states_56 = None
        x_72: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_, view_100, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = view_100 = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_119 = torch.Size([1, s44, 1536])
        x_73: "bf16[1, s44, 1536]" = x_72.view(size_119);  x_72 = size_119 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_9 = x_73.split(512, dim = 2);  x_73 = None
        query_states_18: "bf16[1, s44, 512]" = split_9[0]
        key_states_18: "bf16[1, s44, 512]" = split_9[1]
        value_states_18: "bf16[1, s44, 512]" = split_9[2];  split_9 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_102: "bf16[1, s44, 8, 64]" = key_states_18.view((1, s44, -1, 64));  key_states_18 = None
        key_states_19: "bf16[1, 8, s44, 64]" = view_102.transpose(1, 2);  view_102 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_103: "bf16[1, s44, 8, 64]" = value_states_18.view((1, s44, -1, 64));  value_states_18 = None
        value_states_19: "bf16[1, 8, s44, 64]" = view_103.transpose(1, 2);  view_103 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_104: "bf16[1, s44, 8, 64]" = query_states_18.view((1, s44, -1, 64));  query_states_18 = None
        query_states_19: "bf16[1, 8, s44, 64]" = view_104.transpose(1, 2);  view_104 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_9: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_36: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_19, key_states_19, value_states_19, attn_mask = attention_mask_9, dropout_p = 0.0, scale = None, is_causal = False);  query_states_19 = key_states_19 = value_states_19 = attention_mask_9 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_39: "bf16[1, s44, 8, 64]" = attn_output_36.transpose(1, 2);  attn_output_36 = None
        attn_output_37: "bf16[1, s44, 8, 64]" = transpose_39.contiguous();  transpose_39 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_9: "bf16[1, s44, 512]" = attn_output_37.reshape(1, s44, -1);  attn_output_37 = None
        attn_output_38: "bf16[1, s44, 512]" = reshape_9.contiguous();  reshape_9 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_105: "bf16[s44, 512]" = attn_output_38.view(-1, 512);  attn_output_38 = None
        x_74: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_, view_105, l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_ = view_105 = l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_125 = torch.Size([1, s44, 512])
        x_75: "bf16[1, s44, 512]" = x_74.view(size_125);  x_74 = size_125 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_39: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_75, 0.1, False, False);  x_75 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_57: "bf16[1, s44, 512]" = attn_output_39 + hidden_states_55;  attn_output_39 = hidden_states_55 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_58: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_57, (512,), l_self_modules_h_modules_9_modules_ln_2_parameters_weight_, l_self_modules_h_modules_9_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_107: "bf16[s44, 512]" = hidden_states_58.view(-1, 512);  hidden_states_58 = None
        x_76: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_, view_107, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = view_107 = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_127 = torch.Size([1, s44, 2048])
        x_77: "bf16[1, s44, 2048]" = x_76.view(size_127);  x_76 = size_127 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_36: "bf16[1, s44, 2048]" = 0.5 * x_77
        pow_10: "bf16[1, s44, 2048]" = torch.pow(x_77, 3.0)
        mul_37: "bf16[1, s44, 2048]" = 0.044715 * pow_10;  pow_10 = None
        add_39: "bf16[1, s44, 2048]" = x_77 + mul_37;  x_77 = mul_37 = None
        mul_38: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_39;  add_39 = None
        tanh_9: "bf16[1, s44, 2048]" = torch.tanh(mul_38);  mul_38 = None
        add_40: "bf16[1, s44, 2048]" = 1.0 + tanh_9;  tanh_9 = None
        hidden_states_59: "bf16[1, s44, 2048]" = mul_36 * add_40;  mul_36 = add_40 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_109: "bf16[s44, 2048]" = hidden_states_59.view(-1, 2048);  hidden_states_59 = None
        x_78: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_, view_109, l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_ = view_109 = l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_129 = torch.Size([1, s44, 512])
        x_79: "bf16[1, s44, 512]" = x_78.view(size_129);  x_78 = size_129 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_60: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_79, 0.1, False, False);  x_79 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_61: "bf16[1, s44, 512]" = hidden_states_57 + hidden_states_60;  hidden_states_57 = hidden_states_60 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_62: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_61, (512,), l_self_modules_h_modules_10_modules_ln_1_parameters_weight_, l_self_modules_h_modules_10_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_111: "bf16[s44, 512]" = hidden_states_62.view(-1, 512);  hidden_states_62 = None
        x_80: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_, view_111, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = view_111 = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_131 = torch.Size([1, s44, 1536])
        x_81: "bf16[1, s44, 1536]" = x_80.view(size_131);  x_80 = size_131 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_10 = x_81.split(512, dim = 2);  x_81 = None
        query_states_20: "bf16[1, s44, 512]" = split_10[0]
        key_states_20: "bf16[1, s44, 512]" = split_10[1]
        value_states_20: "bf16[1, s44, 512]" = split_10[2];  split_10 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_113: "bf16[1, s44, 8, 64]" = key_states_20.view((1, s44, -1, 64));  key_states_20 = None
        key_states_21: "bf16[1, 8, s44, 64]" = view_113.transpose(1, 2);  view_113 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_114: "bf16[1, s44, 8, 64]" = value_states_20.view((1, s44, -1, 64));  value_states_20 = None
        value_states_21: "bf16[1, 8, s44, 64]" = view_114.transpose(1, 2);  view_114 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_115: "bf16[1, s44, 8, 64]" = query_states_20.view((1, s44, -1, 64));  query_states_20 = None
        query_states_21: "bf16[1, 8, s44, 64]" = view_115.transpose(1, 2);  view_115 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_10: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))]
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_40: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_21, key_states_21, value_states_21, attn_mask = attention_mask_10, dropout_p = 0.0, scale = None, is_causal = False);  query_states_21 = key_states_21 = value_states_21 = attention_mask_10 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_43: "bf16[1, s44, 8, 64]" = attn_output_40.transpose(1, 2);  attn_output_40 = None
        attn_output_41: "bf16[1, s44, 8, 64]" = transpose_43.contiguous();  transpose_43 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_10: "bf16[1, s44, 512]" = attn_output_41.reshape(1, s44, -1);  attn_output_41 = None
        attn_output_42: "bf16[1, s44, 512]" = reshape_10.contiguous();  reshape_10 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_116: "bf16[s44, 512]" = attn_output_42.view(-1, 512);  attn_output_42 = None
        x_82: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_, view_116, l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_ = view_116 = l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_137 = torch.Size([1, s44, 512])
        x_83: "bf16[1, s44, 512]" = x_82.view(size_137);  x_82 = size_137 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_43: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_83, 0.1, False, False);  x_83 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_63: "bf16[1, s44, 512]" = attn_output_43 + hidden_states_61;  attn_output_43 = hidden_states_61 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_64: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_63, (512,), l_self_modules_h_modules_10_modules_ln_2_parameters_weight_, l_self_modules_h_modules_10_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_118: "bf16[s44, 512]" = hidden_states_64.view(-1, 512);  hidden_states_64 = None
        x_84: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_, view_118, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = view_118 = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_139 = torch.Size([1, s44, 2048])
        x_85: "bf16[1, s44, 2048]" = x_84.view(size_139);  x_84 = size_139 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_40: "bf16[1, s44, 2048]" = 0.5 * x_85
        pow_11: "bf16[1, s44, 2048]" = torch.pow(x_85, 3.0)
        mul_41: "bf16[1, s44, 2048]" = 0.044715 * pow_11;  pow_11 = None
        add_43: "bf16[1, s44, 2048]" = x_85 + mul_41;  x_85 = mul_41 = None
        mul_42: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_43;  add_43 = None
        tanh_10: "bf16[1, s44, 2048]" = torch.tanh(mul_42);  mul_42 = None
        add_44: "bf16[1, s44, 2048]" = 1.0 + tanh_10;  tanh_10 = None
        hidden_states_65: "bf16[1, s44, 2048]" = mul_40 * add_44;  mul_40 = add_44 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_120: "bf16[s44, 2048]" = hidden_states_65.view(-1, 2048);  hidden_states_65 = None
        x_86: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_, view_120, l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_ = view_120 = l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_141 = torch.Size([1, s44, 512])
        x_87: "bf16[1, s44, 512]" = x_86.view(size_141);  x_86 = size_141 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_66: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_87, 0.1, False, False);  x_87 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_67: "bf16[1, s44, 512]" = hidden_states_63 + hidden_states_66;  hidden_states_63 = hidden_states_66 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_68: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_67, (512,), l_self_modules_h_modules_11_modules_ln_1_parameters_weight_, l_self_modules_h_modules_11_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_122: "bf16[s44, 512]" = hidden_states_68.view(-1, 512);  hidden_states_68 = None
        x_88: "bf16[s44, 1536]" = torch.addmm(l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_, view_122, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = view_122 = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_143 = torch.Size([1, s44, 1536])
        x_89: "bf16[1, s44, 1536]" = x_88.view(size_143);  x_88 = size_143 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_11 = x_89.split(512, dim = 2);  x_89 = None
        query_states_22: "bf16[1, s44, 512]" = split_11[0]
        key_states_22: "bf16[1, s44, 512]" = split_11[1]
        value_states_22: "bf16[1, s44, 512]" = split_11[2];  split_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_124: "bf16[1, s44, 8, 64]" = key_states_22.view((1, s44, -1, 64));  key_states_22 = None
        key_states_23: "bf16[1, 8, s44, 64]" = view_124.transpose(1, 2);  view_124 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_125: "bf16[1, s44, 8, 64]" = value_states_22.view((1, s44, -1, 64));  value_states_22 = None
        value_states_23: "bf16[1, 8, s44, 64]" = view_125.transpose(1, 2);  view_125 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_126: "bf16[1, s44, 8, 64]" = query_states_22.view((1, s44, -1, 64));  query_states_22 = None
        query_states_23: "bf16[1, 8, s44, 64]" = view_126.transpose(1, 2);  view_126 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_11: "b8[1, 1, s44, s44]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s44, None))];  causal_mask = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_44: "bf16[1, 8, s44, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_23, key_states_23, value_states_23, attn_mask = attention_mask_11, dropout_p = 0.0, scale = None, is_causal = False);  query_states_23 = key_states_23 = value_states_23 = attention_mask_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_47: "bf16[1, s44, 8, 64]" = attn_output_44.transpose(1, 2);  attn_output_44 = None
        attn_output_45: "bf16[1, s44, 8, 64]" = transpose_47.contiguous();  transpose_47 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_11: "bf16[1, s44, 512]" = attn_output_45.reshape(1, s44, -1);  attn_output_45 = None
        attn_output_46: "bf16[1, s44, 512]" = reshape_11.contiguous();  reshape_11 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_127: "bf16[s44, 512]" = attn_output_46.view(-1, 512);  attn_output_46 = None
        x_90: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_, view_127, l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_ = view_127 = l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_149 = torch.Size([1, s44, 512])
        x_91: "bf16[1, s44, 512]" = x_90.view(size_149);  x_90 = size_149 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_47: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_91, 0.1, False, False);  x_91 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_69: "bf16[1, s44, 512]" = attn_output_47 + hidden_states_67;  attn_output_47 = hidden_states_67 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_70: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_69, (512,), l_self_modules_h_modules_11_modules_ln_2_parameters_weight_, l_self_modules_h_modules_11_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_129: "bf16[s44, 512]" = hidden_states_70.view(-1, 512);  hidden_states_70 = None
        x_92: "bf16[s44, 2048]" = torch.addmm(l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_, view_129, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = view_129 = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_151 = torch.Size([1, s44, 2048])
        x_93: "bf16[1, s44, 2048]" = x_92.view(size_151);  x_92 = size_151 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_44: "bf16[1, s44, 2048]" = 0.5 * x_93
        pow_12: "bf16[1, s44, 2048]" = torch.pow(x_93, 3.0)
        mul_45: "bf16[1, s44, 2048]" = 0.044715 * pow_12;  pow_12 = None
        add_47: "bf16[1, s44, 2048]" = x_93 + mul_45;  x_93 = mul_45 = None
        mul_46: "bf16[1, s44, 2048]" = 0.7978845608028654 * add_47;  add_47 = None
        tanh_11: "bf16[1, s44, 2048]" = torch.tanh(mul_46);  mul_46 = None
        add_48: "bf16[1, s44, 2048]" = 1.0 + tanh_11;  tanh_11 = None
        hidden_states_71: "bf16[1, s44, 2048]" = mul_44 * add_48;  mul_44 = add_48 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_131: "bf16[s44, 2048]" = hidden_states_71.view(-1, 2048);  hidden_states_71 = None
        x_94: "bf16[s44, 512]" = torch.addmm(l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_, view_131, l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_ = view_131 = l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_153 = torch.Size([1, s44, 512]);  s44 = None
        x_95: "bf16[1, s44, 512]" = x_94.view(size_153);  x_94 = size_153 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_72: "bf16[1, s44, 512]" = torch.nn.functional.dropout(x_95, 0.1, False, False);  x_95 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_73: "bf16[1, s44, 512]" = hidden_states_69 + hidden_states_72;  hidden_states_69 = hidden_states_72 = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:951 in forward, code: hidden_states = self.ln_f(hidden_states)
        hidden_states_74: "bf16[1, s44, 512]" = torch.nn.functional.layer_norm(hidden_states_73, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  hidden_states_73 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        
         # File: /opt/homebrew/anaconda3/envs/torch/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:953 in forward, code: hidden_states = hidden_states.view(output_shape)
        hidden_states_75: "bf16[s44, 512]" = hidden_states_74.view((-1, 512));  hidden_states_74 = None
        return (hidden_states_75,)
        
