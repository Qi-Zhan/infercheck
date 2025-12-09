class GraphModule(torch.nn.Module):
    def forward(
        self,
        s72: "Sym(s44)",
        L_input_ids_: "i32[s44]",
        L_self_modules_wte_parameters_weight_: "bf16[50304, 512]",
        L_self_modules_wpe_parameters_weight_: "bf16[1024, 512]",
        L_position_ids_: "i64[s44]",
        L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
        L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
        L_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "bf16[512]",
        L_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
        L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
        L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
        L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
        L_self_modules_ln_f_parameters_weight_: "bf16[512]",
        L_self_modules_ln_f_parameters_bias_: "bf16[512]",
    ):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_self_modules_wpe_parameters_weight_ = L_self_modules_wpe_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_ln_1_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_ln_1_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_ln_2_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_ln_2_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_
        )
        l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_ = (
            L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_
        )
        l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = (
            L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_
        )
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(
            l_input_ids_,
            s72,
            l_self_modules_wte_parameters_weight_,
            l_position_ids_,
            l_self_modules_wpe_parameters_weight_,
            l_self_modules_h_modules_0_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_0_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_,
        )
        l_input_ids_ = l_self_modules_wte_parameters_weight_ = l_position_ids_ = (
            l_self_modules_wpe_parameters_weight_
        ) = l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3)
        getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(
            getitem_3,
            s72,
            l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_,
            getitem_4,
            l_self_modules_h_modules_0_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_0_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_1_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_1_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_3 = (
            l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_4
        ) = l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_0_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4]
        submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8)
        getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(
            getitem_8,
            s72,
            l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_,
            getitem_9,
            l_self_modules_h_modules_1_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_1_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_2_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_2_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_8 = (
            l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_9
        ) = l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_1_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_10 = submod_4[0]
        getitem_11 = submod_4[1]
        getitem_12 = submod_4[2]
        getitem_13 = submod_4[3]
        getitem_14 = submod_4[4]
        submod_4 = None
        submod_5 = self.submod_5(getitem_10, s72, getitem_11, getitem_12, getitem_13)
        getitem_10 = getitem_11 = getitem_12 = submod_5 = None
        submod_6 = self.submod_6(
            getitem_13,
            s72,
            l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_,
            getitem_14,
            l_self_modules_h_modules_2_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_2_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_3_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_3_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_13 = (
            l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_14
        ) = l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_2_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_15 = submod_6[0]
        getitem_16 = submod_6[1]
        getitem_17 = submod_6[2]
        getitem_18 = submod_6[3]
        getitem_19 = submod_6[4]
        submod_6 = None
        submod_7 = self.submod_7(getitem_15, s72, getitem_16, getitem_17, getitem_18)
        getitem_15 = getitem_16 = getitem_17 = submod_7 = None
        submod_8 = self.submod_8(
            getitem_18,
            s72,
            l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_,
            getitem_19,
            l_self_modules_h_modules_3_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_3_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_4_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_4_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_18 = (
            l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_19
        ) = l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_3_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_20 = submod_8[0]
        getitem_21 = submod_8[1]
        getitem_22 = submod_8[2]
        getitem_23 = submod_8[3]
        getitem_24 = submod_8[4]
        submod_8 = None
        submod_9 = self.submod_9(getitem_20, s72, getitem_21, getitem_22, getitem_23)
        getitem_20 = getitem_21 = getitem_22 = submod_9 = None
        submod_10 = self.submod_10(
            getitem_23,
            s72,
            l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_,
            getitem_24,
            l_self_modules_h_modules_4_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_4_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_5_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_5_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_23 = (
            l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_24
        ) = l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_4_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_25 = submod_10[0]
        getitem_26 = submod_10[1]
        getitem_27 = submod_10[2]
        getitem_28 = submod_10[3]
        getitem_29 = submod_10[4]
        submod_10 = None
        submod_11 = self.submod_11(getitem_25, s72, getitem_26, getitem_27, getitem_28)
        getitem_25 = getitem_26 = getitem_27 = submod_11 = None
        submod_12 = self.submod_12(
            getitem_28,
            s72,
            l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_,
            getitem_29,
            l_self_modules_h_modules_5_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_5_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_6_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_6_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_28 = (
            l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_29
        ) = l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_5_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_30 = submod_12[0]
        getitem_31 = submod_12[1]
        getitem_32 = submod_12[2]
        getitem_33 = submod_12[3]
        getitem_34 = submod_12[4]
        submod_12 = None
        submod_13 = self.submod_13(getitem_30, s72, getitem_31, getitem_32, getitem_33)
        getitem_30 = getitem_31 = getitem_32 = submod_13 = None
        submod_14 = self.submod_14(
            getitem_33,
            s72,
            l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_,
            getitem_34,
            l_self_modules_h_modules_6_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_6_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_7_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_7_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_33 = (
            l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_34
        ) = l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_6_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_35 = submod_14[0]
        getitem_36 = submod_14[1]
        getitem_37 = submod_14[2]
        getitem_38 = submod_14[3]
        getitem_39 = submod_14[4]
        submod_14 = None
        submod_15 = self.submod_15(getitem_35, s72, getitem_36, getitem_37, getitem_38)
        getitem_35 = getitem_36 = getitem_37 = submod_15 = None
        submod_16 = self.submod_16(
            getitem_38,
            s72,
            l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_,
            getitem_39,
            l_self_modules_h_modules_7_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_7_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_8_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_8_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_38 = (
            l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_39
        ) = l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_7_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_8_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_40 = submod_16[0]
        getitem_41 = submod_16[1]
        getitem_42 = submod_16[2]
        getitem_43 = submod_16[3]
        getitem_44 = submod_16[4]
        submod_16 = None
        submod_17 = self.submod_17(getitem_40, s72, getitem_41, getitem_42, getitem_43)
        getitem_40 = getitem_41 = getitem_42 = submod_17 = None
        submod_18 = self.submod_18(
            getitem_43,
            s72,
            l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_,
            getitem_44,
            l_self_modules_h_modules_8_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_8_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_9_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_9_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_43 = (
            l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_44
        ) = l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_8_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_9_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_45 = submod_18[0]
        getitem_46 = submod_18[1]
        getitem_47 = submod_18[2]
        getitem_48 = submod_18[3]
        getitem_49 = submod_18[4]
        submod_18 = None
        submod_19 = self.submod_19(getitem_45, s72, getitem_46, getitem_47, getitem_48)
        getitem_45 = getitem_46 = getitem_47 = submod_19 = None
        submod_20 = self.submod_20(
            getitem_48,
            s72,
            l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_,
            getitem_49,
            l_self_modules_h_modules_9_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_9_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_10_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_10_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_48 = (
            l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_49
        ) = l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_9_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_
        ) = l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = (
            l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_
        ) = l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = (
            l_self_modules_h_modules_10_modules_ln_1_parameters_bias_
        ) = (
            l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_50 = submod_20[0]
        getitem_51 = submod_20[1]
        getitem_52 = submod_20[2]
        getitem_53 = submod_20[3]
        getitem_54 = submod_20[4]
        submod_20 = None
        submod_21 = self.submod_21(getitem_50, s72, getitem_51, getitem_52, getitem_53)
        getitem_50 = getitem_51 = getitem_52 = submod_21 = None
        submod_22 = self.submod_22(
            getitem_53,
            s72,
            l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_,
            getitem_54,
            l_self_modules_h_modules_10_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_10_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_h_modules_11_modules_ln_1_parameters_weight_,
            l_self_modules_h_modules_11_modules_ln_1_parameters_bias_,
            l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_,
            l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_,
        )
        getitem_53 = (
            l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_54
        ) = l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_10_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_
        ) = (
            l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_ = (
            l_self_modules_h_modules_11_modules_ln_1_parameters_weight_
        ) = l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = (
            l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_
        ) = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = (
            None
        )
        getitem_55 = submod_22[0]
        getitem_56 = submod_22[1]
        getitem_57 = submod_22[2]
        getitem_58 = submod_22[3]
        getitem_59 = submod_22[4]
        submod_22 = None
        submod_23 = self.submod_23(getitem_55, s72, getitem_56, getitem_57, getitem_58)
        getitem_55 = getitem_56 = getitem_57 = submod_23 = None
        submod_24 = self.submod_24(
            getitem_58,
            s72,
            l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_,
            getitem_59,
            l_self_modules_h_modules_11_modules_ln_2_parameters_weight_,
            l_self_modules_h_modules_11_modules_ln_2_parameters_bias_,
            l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_,
            l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_,
            l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_,
            l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_,
            l_self_modules_ln_f_parameters_weight_,
            l_self_modules_ln_f_parameters_bias_,
        )
        getitem_58 = s72 = (
            l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_ = (
            getitem_59
        ) = l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = (
            l_self_modules_h_modules_11_modules_ln_2_parameters_bias_
        ) = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = (
            l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_
        ) = (
            l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_
        ) = l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_ = (
            l_self_modules_ln_f_parameters_weight_
        ) = l_self_modules_ln_f_parameters_bias_ = None
        return (submod_24,)

    class submod_0(torch.nn.Module):
        def forward(
            self,
            l_input_ids_: "i32[s44]",
            s72: "Sym(s44)",
            l_self_modules_wte_parameters_weight_: "bf16[50304, 512]",
            l_position_ids_: "i64[s44]",
            l_self_modules_wpe_parameters_weight_: "bf16[1024, 512]",
            l_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:420 in forward_native, code: masked_input.long())
            long: "i64[s44]" = l_input_ids_.long()
            l_input_ids_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:57 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s44, 512]" = torch.nn.functional.embedding(
                long, l_self_modules_wte_parameters_weight_
            )
            long = l_self_modules_wte_parameters_weight_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:225 in forward, code: position_embeds = self.wpe(position_ids)
            embedding_1: "bf16[s44, 512]" = torch.nn.functional.embedding(
                l_position_ids_,
                l_self_modules_wpe_parameters_weight_,
                None,
                None,
                2.0,
                False,
                False,
            )
            l_position_ids_ = l_self_modules_wpe_parameters_weight_ = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:226 in forward, code: hidden_states = inputs_embeds + position_embeds
            add: "bf16[s44, 512]" = embedding + embedding_1
            embedding = embedding_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_0_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_0_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_0_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear.chunk(chunks=3, dim=-1)
            linear = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view, view_2, view_3, view_1, add)

    class submod_1(torch.nn.Module):
        def forward(
            self,
            query: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key: "bf16[s44, 8, 64]",
            value: "bf16[s44, 8, 64]",
            output_1: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query, key, value, output_1, "transformer.h.0.attn.attn"
                )
            )
            query = key = value = output_1 = unified_attention_with_output = None
            return ()

    class submod_2(torch.nn.Module):
        def forward(
            self,
            output_1: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states: "bf16[s44, 512]",
            l_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_1.view(-1, 512)
            output_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states
            linear = hidden_states = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_0_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_0_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_0_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_1_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_1_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_1_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_3(torch.nn.Module):
        def forward(
            self,
            query_1: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_1: "bf16[s44, 8, 64]",
            value_1: "bf16[s44, 8, 64]",
            output_3: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_1, key_1, value_1, output_3, "transformer.h.1.attn.attn"
                )
            )
            query_1 = key_1 = value_1 = output_3 = unified_attention_with_output = None
            return ()

    class submod_4(torch.nn.Module):
        def forward(
            self,
            output_3: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_5: "bf16[s44, 512]",
            l_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_3.view(-1, 512)
            output_3 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_5
            linear = hidden_states_5 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_1_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_1_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_1_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_2_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_2_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_2_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_5(torch.nn.Module):
        def forward(
            self,
            query_2: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_2: "bf16[s44, 8, 64]",
            value_2: "bf16[s44, 8, 64]",
            output_5: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_2, key_2, value_2, output_5, "transformer.h.2.attn.attn"
                )
            )
            query_2 = key_2 = value_2 = output_5 = unified_attention_with_output = None
            return ()

    class submod_6(torch.nn.Module):
        def forward(
            self,
            output_5: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_10: "bf16[s44, 512]",
            l_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_5.view(-1, 512)
            output_5 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_10
            linear = hidden_states_10 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_2_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_2_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_2_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_3_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_3_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_3_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_7(torch.nn.Module):
        def forward(
            self,
            query_3: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_3: "bf16[s44, 8, 64]",
            value_3: "bf16[s44, 8, 64]",
            output_7: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_3, key_3, value_3, output_7, "transformer.h.3.attn.attn"
                )
            )
            query_3 = key_3 = value_3 = output_7 = unified_attention_with_output = None
            return ()

    class submod_8(torch.nn.Module):
        def forward(
            self,
            output_7: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_15: "bf16[s44, 512]",
            l_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_7.view(-1, 512)
            output_7 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_15
            linear = hidden_states_15 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_3_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_3_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_3_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_4_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_4_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_4_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_9(torch.nn.Module):
        def forward(
            self,
            query_4: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_4: "bf16[s44, 8, 64]",
            value_4: "bf16[s44, 8, 64]",
            output_9: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_4, key_4, value_4, output_9, "transformer.h.4.attn.attn"
                )
            )
            query_4 = key_4 = value_4 = output_9 = unified_attention_with_output = None
            return ()

    class submod_10(torch.nn.Module):
        def forward(
            self,
            output_9: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_20: "bf16[s44, 512]",
            l_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_9.view(-1, 512)
            output_9 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_20
            linear = hidden_states_20 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_4_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_4_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_4_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_5_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_5_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_5_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_11(torch.nn.Module):
        def forward(
            self,
            query_5: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_5: "bf16[s44, 8, 64]",
            value_5: "bf16[s44, 8, 64]",
            output_11: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_5, key_5, value_5, output_11, "transformer.h.5.attn.attn"
                )
            )
            query_5 = key_5 = value_5 = output_11 = unified_attention_with_output = None
            return ()

    class submod_12(torch.nn.Module):
        def forward(
            self,
            output_11: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_25: "bf16[s44, 512]",
            l_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_11.view(-1, 512)
            output_11 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_25
            linear = hidden_states_25 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_5_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_5_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_5_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_6_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_6_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_6_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_13(torch.nn.Module):
        def forward(
            self,
            query_6: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_6: "bf16[s44, 8, 64]",
            value_6: "bf16[s44, 8, 64]",
            output_13: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_6, key_6, value_6, output_13, "transformer.h.6.attn.attn"
                )
            )
            query_6 = key_6 = value_6 = output_13 = unified_attention_with_output = None
            return ()

    class submod_14(torch.nn.Module):
        def forward(
            self,
            output_13: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_30: "bf16[s44, 512]",
            l_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_13.view(-1, 512)
            output_13 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_30
            linear = hidden_states_30 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_6_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_6_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_6_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_7_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_7_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_7_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_15(torch.nn.Module):
        def forward(
            self,
            query_7: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_7: "bf16[s44, 8, 64]",
            value_7: "bf16[s44, 8, 64]",
            output_15: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_7, key_7, value_7, output_15, "transformer.h.7.attn.attn"
                )
            )
            query_7 = key_7 = value_7 = output_15 = unified_attention_with_output = None
            return ()

    class submod_16(torch.nn.Module):
        def forward(
            self,
            output_15: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_35: "bf16[s44, 512]",
            l_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_15.view(-1, 512)
            output_15 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_35
            linear = hidden_states_35 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_7_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_7_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_7_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_8_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_8_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_8_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_17(torch.nn.Module):
        def forward(
            self,
            query_8: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_8: "bf16[s44, 8, 64]",
            value_8: "bf16[s44, 8, 64]",
            output_17: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_8, key_8, value_8, output_17, "transformer.h.8.attn.attn"
                )
            )
            query_8 = key_8 = value_8 = output_17 = unified_attention_with_output = None
            return ()

    class submod_18(torch.nn.Module):
        def forward(
            self,
            output_17: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_40: "bf16[s44, 512]",
            l_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_17.view(-1, 512)
            output_17 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_40
            linear = hidden_states_40 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_8_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_8_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_8_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_9_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_9_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_9_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_19(torch.nn.Module):
        def forward(
            self,
            query_9: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_9: "bf16[s44, 8, 64]",
            value_9: "bf16[s44, 8, 64]",
            output_19: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_9, key_9, value_9, output_19, "transformer.h.9.attn.attn"
                )
            )
            query_9 = key_9 = value_9 = output_19 = unified_attention_with_output = None
            return ()

    class submod_20(torch.nn.Module):
        def forward(
            self,
            output_19: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_45: "bf16[s44, 512]",
            l_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_19.view(-1, 512)
            output_19 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_45
            linear = hidden_states_45 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_9_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_9_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_9_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_
            ) = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = (
                None
            )

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_10_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_10_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_10_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_21(torch.nn.Module):
        def forward(
            self,
            query_10: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_10: "bf16[s44, 8, 64]",
            value_10: "bf16[s44, 8, 64]",
            output_21: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_10, key_10, value_10, output_21, "transformer.h.10.attn.attn"
                )
            )
            query_10 = key_10 = value_10 = output_21 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_22(torch.nn.Module):
        def forward(
            self,
            output_21: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_50: "bf16[s44, 512]",
            l_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]",
            l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_21.view(-1, 512)
            output_21 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_50
            linear = hidden_states_50 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_10_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_10_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_10_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_
            ) = (
                l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:169 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_h_modules_11_modules_ln_1_parameters_weight_,
                l_self_modules_h_modules_11_modules_ln_1_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = (
                l_self_modules_h_modules_11_modules_ln_1_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(
                layer_norm_1,
                l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_,
                l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_,
            )
            layer_norm_1 = (
                l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_
            ) = (
                l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:99 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks=3, dim=-1)
            linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2]
            chunk = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:299 in forward, code: if output_shape is not None else query.shape)
            size = getitem.size()

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:300 in forward, code: output = torch.zeros(output_shape,
            zeros: "bf16[s44, 512]" = torch.zeros(
                size, dtype=torch.bfloat16, device=device(type="cuda", index=0)
            )
            size = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:311 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64)
            getitem = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:312 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = zeros.view(-1, 8, 64)
            zeros = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:314 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64)
            getitem_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:316 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64)
            getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)

    class submod_23(torch.nn.Module):
        def forward(
            self,
            query_11: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            key_11: "bf16[s44, 8, 64]",
            value_11: "bf16[s44, 8, 64]",
            output_23: "bf16[s44, 8, 64]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = (
                torch.ops.vllm.unified_attention_with_output(
                    query_11, key_11, value_11, output_23, "transformer.h.11.attn.attn"
                )
            )
            query_11 = key_11 = value_11 = output_23 = unified_attention_with_output = (
                None
            )
            return ()

    class submod_24(torch.nn.Module):
        def forward(
            self,
            output_23: "bf16[s44, 8, 64]",
            s72: "Sym(s44)",
            l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]",
            l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]",
            hidden_states_55: "bf16[s44, 512]",
            l_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "bf16[512]",
            l_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "bf16[512]",
            l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]",
            l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]",
            l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]",
            l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]",
            l_self_modules_ln_f_parameters_weight_: "bf16[512]",
            l_self_modules_ln_f_parameters_bias_: "bf16[512]",
        ):
            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:333 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_23.view(-1, 512)
            output_23 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(
                view,
                l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_,
            )
            view = (
                l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_55
            linear = hidden_states_55 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add,
                (512,),
                l_self_modules_h_modules_11_modules_ln_2_parameters_weight_,
                l_self_modules_h_modules_11_modules_ln_2_parameters_bias_,
                1e-05,
            )
            l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = (
                l_self_modules_h_modules_11_modules_ln_2_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(
                layer_norm,
                l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_,
                l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_,
            )
            layer_norm = (
                l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_
            ) = (
                l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul: "bf16[s44, 2048]" = 0.5 * linear_1

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:282 in forward_native, code: (x + 0.044715 * torch.pow(x, 3.0))))
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1
            pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1
            linear_1 = mul_1 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:281 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c *
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1
            add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2)
            mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh
            tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2
            mul = add_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:92 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(
                mul_3,
                l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_,
                l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_,
            )
            mul_3 = (
                l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_
            ) = (
                l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_bias_
            ) = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2
            add = linear_2 = None

            # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:237 in forward, code: hidden_states = self.ln_f(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(
                add_3,
                (512,),
                l_self_modules_ln_f_parameters_weight_,
                l_self_modules_ln_f_parameters_bias_,
                1e-05,
            )
            add_3 = l_self_modules_ln_f_parameters_weight_ = (
                l_self_modules_ln_f_parameters_bias_
            ) = None
            return layer_norm_1
