class GraphModule(torch.nn.Module):
    def forward(self, s70: "Sym(s70)", L_input_ids_: "i64[1, s70]", L_self_modules_wte_parameters_weight_: "f32[50400, 512]", s9: "Sym(s70)", L_position_ids_: "i64[1, s70]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_0_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_0_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_0_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_0_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_0_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_1_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_1_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_1_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_1_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_2_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_2_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_2_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_2_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_3_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_3_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_3_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_3_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_4_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_4_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_4_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_4_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_5_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_5_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_5_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_5_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_6_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_6_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_6_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_6_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_6_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_7_modules_attn_modules_q_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_7_modules_attn_modules_k_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_7_modules_attn_modules_v_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_7_modules_attn_embed_positions: "f32[2048, 64]", L_self_modules_h_modules_7_modules_attn_scale_attn: "f32[]", L_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_: "f32[2048]", L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_: "f32[512]", L_self_modules_ln_f_parameters_weight_: "f32[512]", L_self_modules_ln_f_parameters_bias_: "f32[512]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_embed_positions = L_self_modules_h_modules_0_modules_attn_embed_positions
        l_self_modules_h_modules_0_modules_attn_scale_attn = L_self_modules_h_modules_0_modules_attn_scale_attn
        l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_embed_positions = L_self_modules_h_modules_1_modules_attn_embed_positions
        l_self_modules_h_modules_1_modules_attn_scale_attn = L_self_modules_h_modules_1_modules_attn_scale_attn
        l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_embed_positions = L_self_modules_h_modules_2_modules_attn_embed_positions
        l_self_modules_h_modules_2_modules_attn_scale_attn = L_self_modules_h_modules_2_modules_attn_scale_attn
        l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_embed_positions = L_self_modules_h_modules_3_modules_attn_embed_positions
        l_self_modules_h_modules_3_modules_attn_scale_attn = L_self_modules_h_modules_3_modules_attn_scale_attn
        l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_embed_positions = L_self_modules_h_modules_4_modules_attn_embed_positions
        l_self_modules_h_modules_4_modules_attn_scale_attn = L_self_modules_h_modules_4_modules_attn_scale_attn
        l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_embed_positions = L_self_modules_h_modules_5_modules_attn_embed_positions
        l_self_modules_h_modules_5_modules_attn_scale_attn = L_self_modules_h_modules_5_modules_attn_scale_attn
        l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_embed_positions = L_self_modules_h_modules_6_modules_attn_embed_positions
        l_self_modules_h_modules_6_modules_attn_scale_attn = L_self_modules_h_modules_6_modules_attn_scale_attn
        l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_q_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_q_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_modules_k_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_k_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_modules_v_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_v_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_embed_positions = L_self_modules_h_modules_7_modules_attn_embed_positions
        l_self_modules_h_modules_7_modules_attn_scale_attn = L_self_modules_h_modules_7_modules_attn_scale_attn
        l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:654 in forward, code: inputs_embeds = self.wte(input_ids)
        inputs_embeds: "f32[1, s70, 512]" = torch.nn.functional.embedding(l_input_ids_, l_self_modules_wte_parameters_weight_, None, None, 2.0, False, False);  l_input_ids_ = l_self_modules_wte_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:662 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s70]" = torch.arange(0, s70, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:790 in _update_causal_mask, code: else past_seen_tokens + sequence_length + 1
        add_2: "Sym(s70 + 1)" = s70 + 1
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:852 in _prepare_4d_causal_attention_mask_with_cache_position, code: causal_mask = torch.full(
        causal_mask: "f32[s70, s70 + 1]" = torch.full((s70, add_2), fill_value = -3.4028234663852886e+38, dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:856 in _prepare_4d_causal_attention_mask_with_cache_position, code: causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask_1: "f32[s70, s70 + 1]" = torch.triu(causal_mask, diagonal = 1);  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:857 in _prepare_4d_causal_attention_mask_with_cache_position, code: causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
        arange_1: "i64[s70 + 1]" = torch.arange(add_2, device = device(type='cpu'));  add_2 = None
        reshape: "i64[s70, 1]" = cache_position.reshape(-1, 1);  cache_position = None
        gt: "b8[s70, s70 + 1]" = arange_1 > reshape;  arange_1 = reshape = None
        causal_mask_1 *= gt;  causal_mask_2: "f32[s70, s70 + 1]" = causal_mask_1;  causal_mask_1 = gt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:858 in _prepare_4d_causal_attention_mask_with_cache_position, code: causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        getitem_9: "f32[1, 1, s70, s70 + 1]" = causal_mask_2[(None, None, slice(None, None, None), slice(None, None, None))];  causal_mask_2 = None
        causal_mask_3: "f32[1, 1, s70, s70 + 1]" = getitem_9.expand(1, 1, -1, -1);  getitem_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:685 in forward, code: hidden_states = self.drop(hidden_states)
        hidden_states: "f32[1, s70, 512]" = torch.nn.functional.dropout(inputs_embeds, 0.0, False, False);  inputs_embeds = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_1: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_1, l_self_modules_h_modules_0_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_0_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_1, l_self_modules_h_modules_0_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_0_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_1, l_self_modules_h_modules_0_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_0_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_4 = torch.Size([1, s70, 4, 128])
        tensor: "f32[1, s70, 4, 128]" = query.view(size_4);  query = size_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_6 = torch.Size([1, s70, 4, 128])
        tensor_1: "f32[1, s70, 4, 128]" = key.view(size_6);  key = size_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_8 = torch.Size([1, s70, 4, 128])
        tensor_2: "f32[1, s70, 4, 128]" = value.view(size_8);  value = size_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_1: "f32[1, 4, s70, 128]" = tensor_2.permute(0, 2, 1, 3);  tensor_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions: "f32[1, 2048, 64]" = l_self_modules_h_modules_0_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_0_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids: "i64[1, s70, 64]" = unsqueeze.repeat(1, 1, 64);  unsqueeze = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather: "f32[1, s70, 64]" = torch.gather(embed_positions, 1, repeated_position_ids);  embed_positions = repeated_position_ids = None
        sincos: "f32[1, s70, 64]" = gather.to(torch.float32);  gather = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split = torch.functional.split(sincos, 32, dim = -1);  sincos = None
        sin: "f32[1, s70, 32]" = split[0]
        cos: "f32[1, s70, 32]" = split[1];  split = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot: "f32[1, s70, 4, 64]" = tensor_1[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass: "f32[1, s70, 4, 64]" = tensor_1[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot: "f32[1, s70, 4, 64]" = tensor[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass: "f32[1, s70, 4, 64]" = tensor[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_38: "f32[1, s70, 1, 32]" = sin[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_1: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_38, 2, 3);  getitem_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_39: "f32[1, s70, 1, 32]" = cos[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_1: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_39, 2, 3);  getitem_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul: "f32[1, s70, 4, 64]" = k_rot * cos_1;  cos_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1: "f32[1, s70, 4, 32]" = k_rot[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2: "f32[1, s70, 4, 32]" = k_rot[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg: "f32[1, s70, 4, 32]" = -x2;  x2 = None
        x: "f32[1, s70, 4, 32, 2]" = torch.stack((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten: "f32[1, s70, 4, 64]" = x.flatten(-2);  x = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_1: "f32[1, s70, 4, 64]" = flatten * sin_1;  flatten = sin_1 = None
        k_rot_1: "f32[1, s70, 4, 64]" = mul + mul_1;  mul = mul_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_42: "f32[1, s70, 1, 32]" = sin[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin = None
        sin_2: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_42, 2, 3);  getitem_42 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_43: "f32[1, s70, 1, 32]" = cos[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos = None
        cos_2: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_43, 2, 3);  getitem_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_2: "f32[1, s70, 4, 64]" = q_rot * cos_2;  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_1: "f32[1, s70, 4, 32]" = q_rot[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_1: "f32[1, s70, 4, 32]" = q_rot[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_1: "f32[1, s70, 4, 32]" = -x2_1;  x2_1 = None
        x_1: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_1: "f32[1, s70, 4, 64]" = x_1.flatten(-2);  x_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_3: "f32[1, s70, 4, 64]" = flatten_1 * sin_2;  flatten_1 = sin_2 = None
        q_rot_1: "f32[1, s70, 4, 64]" = mul_2 + mul_3;  mul_2 = mul_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_1: "f32[1, s70, 4, 128]" = torch.cat([k_rot_1, k_pass], dim = -1);  k_rot_1 = k_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_1: "f32[1, s70, 4, 128]" = torch.cat([q_rot_1, q_pass], dim = -1);  q_rot_1 = q_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_2: "f32[1, 4, s70, 128]" = key_1.permute(0, 2, 1, 3);  key_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_2: "f32[1, 4, s70, 128]" = query_1.permute(0, 2, 1, 3);  query_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_3: "f32[1, 4, s70, 128]" = query_2.to(torch.float32);  query_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_3: "f32[1, 4, s70, 128]" = key_2.to(torch.float32);  key_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose: "f32[1, 4, 128, s70]" = key_3.transpose(-1, -2);  key_3 = None
        attn_weights: "f32[1, 4, s70, s70]" = torch.matmul(query_3, transpose);  query_3 = transpose = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_1: "f32[1, 4, s70, s70]" = attn_weights / l_self_modules_h_modules_0_modules_attn_scale_attn;  attn_weights = l_self_modules_h_modules_0_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_4: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_2: "f32[1, 4, s70, s70]" = attn_weights_1 + causal_mask_4;  attn_weights_1 = causal_mask_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_3: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_2, dim = -1);  attn_weights_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_4: "f32[1, 4, s70, s70]" = attn_weights_3.to(torch.float32);  attn_weights_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_5: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_4, 0.0, False, False);  attn_weights_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_5, value_1);  attn_weights_5 = value_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_3: "f32[1, s70, 4, 128]" = attn_output.permute(0, 2, 1, 3);  attn_output = None
        tensor_3: "f32[1, s70, 4, 128]" = permute_3.contiguous();  permute_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_17 = torch.Size([1, s70, 512])
        attn_output_1: "f32[1, s70, 512]" = tensor_3.view(size_17);  tensor_3 = size_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_2: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_1, l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_1 = l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_3: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_2, 0.0, False, False);  attn_output_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_2: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_1, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_1 = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_4: "f32[1, s70, 2048]" = 0.5 * hidden_states_2
        pow_1: "f32[1, s70, 2048]" = torch.pow(hidden_states_2, 3.0)
        mul_5: "f32[1, s70, 2048]" = 0.044715 * pow_1;  pow_1 = None
        add_6: "f32[1, s70, 2048]" = hidden_states_2 + mul_5;  hidden_states_2 = mul_5 = None
        mul_6: "f32[1, s70, 2048]" = 0.7978845608028654 * add_6;  add_6 = None
        tanh: "f32[1, s70, 2048]" = torch.tanh(mul_6);  mul_6 = None
        add_7: "f32[1, s70, 2048]" = 1.0 + tanh;  tanh = None
        hidden_states_3: "f32[1, s70, 2048]" = mul_4 * add_7;  mul_4 = add_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_4: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_3, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_3 = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_5: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_4, 0.0, False, False);  hidden_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_8: "f32[1, s70, 512]" = attn_output_3 + hidden_states_5;  attn_output_3 = hidden_states_5 = None
        hidden_states_6: "f32[1, s70, 512]" = add_8 + hidden_states;  add_8 = hidden_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_7: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_6, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_4: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_7, l_self_modules_h_modules_1_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_1_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_4: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_7, l_self_modules_h_modules_1_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_1_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_2: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_7, l_self_modules_h_modules_1_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_1_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_19 = torch.Size([1, s70, 4, 128])
        tensor_4: "f32[1, s70, 4, 128]" = query_4.view(size_19);  query_4 = size_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_21 = torch.Size([1, s70, 4, 128])
        tensor_5: "f32[1, s70, 4, 128]" = key_4.view(size_21);  key_4 = size_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_23 = torch.Size([1, s70, 4, 128])
        tensor_6: "f32[1, s70, 4, 128]" = value_2.view(size_23);  value_2 = size_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_3: "f32[1, 4, s70, 128]" = tensor_6.permute(0, 2, 1, 3);  tensor_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_1: "f32[1, 2048, 64]" = l_self_modules_h_modules_1_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_1_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_1: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_1: "i64[1, s70, 64]" = unsqueeze_1.repeat(1, 1, 64);  unsqueeze_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_1: "f32[1, s70, 64]" = torch.gather(embed_positions_1, 1, repeated_position_ids_1);  embed_positions_1 = repeated_position_ids_1 = None
        sincos_1: "f32[1, s70, 64]" = gather_1.to(torch.float32);  gather_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_1 = torch.functional.split(sincos_1, 32, dim = -1);  sincos_1 = None
        sin_3: "f32[1, s70, 32]" = split_1[0]
        cos_3: "f32[1, s70, 32]" = split_1[1];  split_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_2: "f32[1, s70, 4, 64]" = tensor_5[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_1: "f32[1, s70, 4, 64]" = tensor_5[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_2: "f32[1, s70, 4, 64]" = tensor_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_1: "f32[1, s70, 4, 64]" = tensor_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_91: "f32[1, s70, 1, 32]" = sin_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_4: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_91, 2, 3);  getitem_91 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_92: "f32[1, s70, 1, 32]" = cos_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_4: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_92, 2, 3);  getitem_92 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_8: "f32[1, s70, 4, 64]" = k_rot_2 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_2: "f32[1, s70, 4, 32]" = k_rot_2[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_2: "f32[1, s70, 4, 32]" = k_rot_2[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_2: "f32[1, s70, 4, 32]" = -x2_2;  x2_2 = None
        x_2: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_2: "f32[1, s70, 4, 64]" = x_2.flatten(-2);  x_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_9: "f32[1, s70, 4, 64]" = flatten_2 * sin_4;  flatten_2 = sin_4 = None
        k_rot_3: "f32[1, s70, 4, 64]" = mul_8 + mul_9;  mul_8 = mul_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_95: "f32[1, s70, 1, 32]" = sin_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_3 = None
        sin_5: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_95, 2, 3);  getitem_95 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_96: "f32[1, s70, 1, 32]" = cos_3[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_3 = None
        cos_5: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_96, 2, 3);  getitem_96 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_10: "f32[1, s70, 4, 64]" = q_rot_2 * cos_5;  cos_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_3: "f32[1, s70, 4, 32]" = q_rot_2[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_3: "f32[1, s70, 4, 32]" = q_rot_2[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_3: "f32[1, s70, 4, 32]" = -x2_3;  x2_3 = None
        x_3: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_3: "f32[1, s70, 4, 64]" = x_3.flatten(-2);  x_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_11: "f32[1, s70, 4, 64]" = flatten_3 * sin_5;  flatten_3 = sin_5 = None
        q_rot_3: "f32[1, s70, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_5: "f32[1, s70, 4, 128]" = torch.cat([k_rot_3, k_pass_1], dim = -1);  k_rot_3 = k_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_5: "f32[1, s70, 4, 128]" = torch.cat([q_rot_3, q_pass_1], dim = -1);  q_rot_3 = q_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_6: "f32[1, 4, s70, 128]" = key_5.permute(0, 2, 1, 3);  key_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_6: "f32[1, 4, s70, 128]" = query_5.permute(0, 2, 1, 3);  query_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_7: "f32[1, 4, s70, 128]" = query_6.to(torch.float32);  query_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_7: "f32[1, 4, s70, 128]" = key_6.to(torch.float32);  key_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_1: "f32[1, 4, 128, s70]" = key_7.transpose(-1, -2);  key_7 = None
        attn_weights_6: "f32[1, 4, s70, s70]" = torch.matmul(query_7, transpose_1);  query_7 = transpose_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_7: "f32[1, 4, s70, s70]" = attn_weights_6 / l_self_modules_h_modules_1_modules_attn_scale_attn;  attn_weights_6 = l_self_modules_h_modules_1_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_5: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_8: "f32[1, 4, s70, s70]" = attn_weights_7 + causal_mask_5;  attn_weights_7 = causal_mask_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_9: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_8, dim = -1);  attn_weights_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_10: "f32[1, 4, s70, s70]" = attn_weights_9.to(torch.float32);  attn_weights_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_11: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_10, 0.0, False, False);  attn_weights_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_4: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_11, value_3);  attn_weights_11 = value_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_7: "f32[1, s70, 4, 128]" = attn_output_4.permute(0, 2, 1, 3);  attn_output_4 = None
        tensor_7: "f32[1, s70, 4, 128]" = permute_7.contiguous();  permute_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_32 = torch.Size([1, s70, 512])
        attn_output_5: "f32[1, s70, 512]" = tensor_7.view(size_32);  tensor_7 = size_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_6: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_5, l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_5 = l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_7: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_6, 0.0, False, False);  attn_output_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_8: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_7, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_7 = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_12: "f32[1, s70, 2048]" = 0.5 * hidden_states_8
        pow_2: "f32[1, s70, 2048]" = torch.pow(hidden_states_8, 3.0)
        mul_13: "f32[1, s70, 2048]" = 0.044715 * pow_2;  pow_2 = None
        add_13: "f32[1, s70, 2048]" = hidden_states_8 + mul_13;  hidden_states_8 = mul_13 = None
        mul_14: "f32[1, s70, 2048]" = 0.7978845608028654 * add_13;  add_13 = None
        tanh_1: "f32[1, s70, 2048]" = torch.tanh(mul_14);  mul_14 = None
        add_14: "f32[1, s70, 2048]" = 1.0 + tanh_1;  tanh_1 = None
        hidden_states_9: "f32[1, s70, 2048]" = mul_12 * add_14;  mul_12 = add_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_10: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_9, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_9 = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_11: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_10, 0.0, False, False);  hidden_states_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_15: "f32[1, s70, 512]" = attn_output_7 + hidden_states_11;  attn_output_7 = hidden_states_11 = None
        hidden_states_12: "f32[1, s70, 512]" = add_15 + hidden_states_6;  add_15 = hidden_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_13: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_12, (512,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_8: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_13, l_self_modules_h_modules_2_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_2_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_8: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_13, l_self_modules_h_modules_2_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_2_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_4: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_13, l_self_modules_h_modules_2_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_2_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_34 = torch.Size([1, s70, 4, 128])
        tensor_8: "f32[1, s70, 4, 128]" = query_8.view(size_34);  query_8 = size_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_36 = torch.Size([1, s70, 4, 128])
        tensor_9: "f32[1, s70, 4, 128]" = key_8.view(size_36);  key_8 = size_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_38 = torch.Size([1, s70, 4, 128])
        tensor_10: "f32[1, s70, 4, 128]" = value_4.view(size_38);  value_4 = size_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_5: "f32[1, 4, s70, 128]" = tensor_10.permute(0, 2, 1, 3);  tensor_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_2: "f32[1, 2048, 64]" = l_self_modules_h_modules_2_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_2_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_2: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_2: "i64[1, s70, 64]" = unsqueeze_2.repeat(1, 1, 64);  unsqueeze_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_2: "f32[1, s70, 64]" = torch.gather(embed_positions_2, 1, repeated_position_ids_2);  embed_positions_2 = repeated_position_ids_2 = None
        sincos_2: "f32[1, s70, 64]" = gather_2.to(torch.float32);  gather_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_2 = torch.functional.split(sincos_2, 32, dim = -1);  sincos_2 = None
        sin_6: "f32[1, s70, 32]" = split_2[0]
        cos_6: "f32[1, s70, 32]" = split_2[1];  split_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_4: "f32[1, s70, 4, 64]" = tensor_9[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_2: "f32[1, s70, 4, 64]" = tensor_9[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_4: "f32[1, s70, 4, 64]" = tensor_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_2: "f32[1, s70, 4, 64]" = tensor_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_144: "f32[1, s70, 1, 32]" = sin_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_7: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_144, 2, 3);  getitem_144 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_145: "f32[1, s70, 1, 32]" = cos_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_7: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_145, 2, 3);  getitem_145 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_16: "f32[1, s70, 4, 64]" = k_rot_4 * cos_7;  cos_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_4: "f32[1, s70, 4, 32]" = k_rot_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_4: "f32[1, s70, 4, 32]" = k_rot_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_4: "f32[1, s70, 4, 32]" = -x2_4;  x2_4 = None
        x_4: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_4, x1_4), dim = -1);  neg_4 = x1_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_4: "f32[1, s70, 4, 64]" = x_4.flatten(-2);  x_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_17: "f32[1, s70, 4, 64]" = flatten_4 * sin_7;  flatten_4 = sin_7 = None
        k_rot_5: "f32[1, s70, 4, 64]" = mul_16 + mul_17;  mul_16 = mul_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_148: "f32[1, s70, 1, 32]" = sin_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_6 = None
        sin_8: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_148, 2, 3);  getitem_148 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_149: "f32[1, s70, 1, 32]" = cos_6[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_6 = None
        cos_8: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_149, 2, 3);  getitem_149 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_18: "f32[1, s70, 4, 64]" = q_rot_4 * cos_8;  cos_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_5: "f32[1, s70, 4, 32]" = q_rot_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_5: "f32[1, s70, 4, 32]" = q_rot_4[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_5: "f32[1, s70, 4, 32]" = -x2_5;  x2_5 = None
        x_5: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_5, x1_5), dim = -1);  neg_5 = x1_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_5: "f32[1, s70, 4, 64]" = x_5.flatten(-2);  x_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_19: "f32[1, s70, 4, 64]" = flatten_5 * sin_8;  flatten_5 = sin_8 = None
        q_rot_5: "f32[1, s70, 4, 64]" = mul_18 + mul_19;  mul_18 = mul_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_9: "f32[1, s70, 4, 128]" = torch.cat([k_rot_5, k_pass_2], dim = -1);  k_rot_5 = k_pass_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_9: "f32[1, s70, 4, 128]" = torch.cat([q_rot_5, q_pass_2], dim = -1);  q_rot_5 = q_pass_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_10: "f32[1, 4, s70, 128]" = key_9.permute(0, 2, 1, 3);  key_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_10: "f32[1, 4, s70, 128]" = query_9.permute(0, 2, 1, 3);  query_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_11: "f32[1, 4, s70, 128]" = query_10.to(torch.float32);  query_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_11: "f32[1, 4, s70, 128]" = key_10.to(torch.float32);  key_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_2: "f32[1, 4, 128, s70]" = key_11.transpose(-1, -2);  key_11 = None
        attn_weights_12: "f32[1, 4, s70, s70]" = torch.matmul(query_11, transpose_2);  query_11 = transpose_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_13: "f32[1, 4, s70, s70]" = attn_weights_12 / l_self_modules_h_modules_2_modules_attn_scale_attn;  attn_weights_12 = l_self_modules_h_modules_2_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_6: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_14: "f32[1, 4, s70, s70]" = attn_weights_13 + causal_mask_6;  attn_weights_13 = causal_mask_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_15: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_14, dim = -1);  attn_weights_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_16: "f32[1, 4, s70, s70]" = attn_weights_15.to(torch.float32);  attn_weights_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_17: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_16, 0.0, False, False);  attn_weights_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_8: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_17, value_5);  attn_weights_17 = value_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_11: "f32[1, s70, 4, 128]" = attn_output_8.permute(0, 2, 1, 3);  attn_output_8 = None
        tensor_11: "f32[1, s70, 4, 128]" = permute_11.contiguous();  permute_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_47 = torch.Size([1, s70, 512])
        attn_output_9: "f32[1, s70, 512]" = tensor_11.view(size_47);  tensor_11 = size_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_10: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_9, l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_9 = l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_11: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_10, 0.0, False, False);  attn_output_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_14: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_13, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_13 = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_20: "f32[1, s70, 2048]" = 0.5 * hidden_states_14
        pow_3: "f32[1, s70, 2048]" = torch.pow(hidden_states_14, 3.0)
        mul_21: "f32[1, s70, 2048]" = 0.044715 * pow_3;  pow_3 = None
        add_20: "f32[1, s70, 2048]" = hidden_states_14 + mul_21;  hidden_states_14 = mul_21 = None
        mul_22: "f32[1, s70, 2048]" = 0.7978845608028654 * add_20;  add_20 = None
        tanh_2: "f32[1, s70, 2048]" = torch.tanh(mul_22);  mul_22 = None
        add_21: "f32[1, s70, 2048]" = 1.0 + tanh_2;  tanh_2 = None
        hidden_states_15: "f32[1, s70, 2048]" = mul_20 * add_21;  mul_20 = add_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_16: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_15, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_15 = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_17: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_16, 0.0, False, False);  hidden_states_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_22: "f32[1, s70, 512]" = attn_output_11 + hidden_states_17;  attn_output_11 = hidden_states_17 = None
        hidden_states_18: "f32[1, s70, 512]" = add_22 + hidden_states_12;  add_22 = hidden_states_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_19: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_18, (512,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_12: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_19, l_self_modules_h_modules_3_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_3_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_12: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_19, l_self_modules_h_modules_3_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_3_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_6: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_19, l_self_modules_h_modules_3_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_3_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_49 = torch.Size([1, s70, 4, 128])
        tensor_12: "f32[1, s70, 4, 128]" = query_12.view(size_49);  query_12 = size_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_51 = torch.Size([1, s70, 4, 128])
        tensor_13: "f32[1, s70, 4, 128]" = key_12.view(size_51);  key_12 = size_51 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_53 = torch.Size([1, s70, 4, 128])
        tensor_14: "f32[1, s70, 4, 128]" = value_6.view(size_53);  value_6 = size_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_7: "f32[1, 4, s70, 128]" = tensor_14.permute(0, 2, 1, 3);  tensor_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_3: "f32[1, 2048, 64]" = l_self_modules_h_modules_3_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_3_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_3: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_3: "i64[1, s70, 64]" = unsqueeze_3.repeat(1, 1, 64);  unsqueeze_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_3: "f32[1, s70, 64]" = torch.gather(embed_positions_3, 1, repeated_position_ids_3);  embed_positions_3 = repeated_position_ids_3 = None
        sincos_3: "f32[1, s70, 64]" = gather_3.to(torch.float32);  gather_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_3 = torch.functional.split(sincos_3, 32, dim = -1);  sincos_3 = None
        sin_9: "f32[1, s70, 32]" = split_3[0]
        cos_9: "f32[1, s70, 32]" = split_3[1];  split_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_6: "f32[1, s70, 4, 64]" = tensor_13[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_3: "f32[1, s70, 4, 64]" = tensor_13[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_6: "f32[1, s70, 4, 64]" = tensor_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_3: "f32[1, s70, 4, 64]" = tensor_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_197: "f32[1, s70, 1, 32]" = sin_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_10: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_197, 2, 3);  getitem_197 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_198: "f32[1, s70, 1, 32]" = cos_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_10: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_198, 2, 3);  getitem_198 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_24: "f32[1, s70, 4, 64]" = k_rot_6 * cos_10;  cos_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_6: "f32[1, s70, 4, 32]" = k_rot_6[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_6: "f32[1, s70, 4, 32]" = k_rot_6[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_6: "f32[1, s70, 4, 32]" = -x2_6;  x2_6 = None
        x_6: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_6, x1_6), dim = -1);  neg_6 = x1_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_6: "f32[1, s70, 4, 64]" = x_6.flatten(-2);  x_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_25: "f32[1, s70, 4, 64]" = flatten_6 * sin_10;  flatten_6 = sin_10 = None
        k_rot_7: "f32[1, s70, 4, 64]" = mul_24 + mul_25;  mul_24 = mul_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_201: "f32[1, s70, 1, 32]" = sin_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_9 = None
        sin_11: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_201, 2, 3);  getitem_201 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_202: "f32[1, s70, 1, 32]" = cos_9[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_9 = None
        cos_11: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_202, 2, 3);  getitem_202 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_26: "f32[1, s70, 4, 64]" = q_rot_6 * cos_11;  cos_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_7: "f32[1, s70, 4, 32]" = q_rot_6[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_7: "f32[1, s70, 4, 32]" = q_rot_6[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_7: "f32[1, s70, 4, 32]" = -x2_7;  x2_7 = None
        x_7: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_7, x1_7), dim = -1);  neg_7 = x1_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_7: "f32[1, s70, 4, 64]" = x_7.flatten(-2);  x_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_27: "f32[1, s70, 4, 64]" = flatten_7 * sin_11;  flatten_7 = sin_11 = None
        q_rot_7: "f32[1, s70, 4, 64]" = mul_26 + mul_27;  mul_26 = mul_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_13: "f32[1, s70, 4, 128]" = torch.cat([k_rot_7, k_pass_3], dim = -1);  k_rot_7 = k_pass_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_13: "f32[1, s70, 4, 128]" = torch.cat([q_rot_7, q_pass_3], dim = -1);  q_rot_7 = q_pass_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_14: "f32[1, 4, s70, 128]" = key_13.permute(0, 2, 1, 3);  key_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_14: "f32[1, 4, s70, 128]" = query_13.permute(0, 2, 1, 3);  query_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_15: "f32[1, 4, s70, 128]" = query_14.to(torch.float32);  query_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_15: "f32[1, 4, s70, 128]" = key_14.to(torch.float32);  key_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_3: "f32[1, 4, 128, s70]" = key_15.transpose(-1, -2);  key_15 = None
        attn_weights_18: "f32[1, 4, s70, s70]" = torch.matmul(query_15, transpose_3);  query_15 = transpose_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_19: "f32[1, 4, s70, s70]" = attn_weights_18 / l_self_modules_h_modules_3_modules_attn_scale_attn;  attn_weights_18 = l_self_modules_h_modules_3_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_7: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_20: "f32[1, 4, s70, s70]" = attn_weights_19 + causal_mask_7;  attn_weights_19 = causal_mask_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_21: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_20, dim = -1);  attn_weights_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_22: "f32[1, 4, s70, s70]" = attn_weights_21.to(torch.float32);  attn_weights_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_23: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_22, 0.0, False, False);  attn_weights_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_12: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_23, value_7);  attn_weights_23 = value_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_15: "f32[1, s70, 4, 128]" = attn_output_12.permute(0, 2, 1, 3);  attn_output_12 = None
        tensor_15: "f32[1, s70, 4, 128]" = permute_15.contiguous();  permute_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_62 = torch.Size([1, s70, 512])
        attn_output_13: "f32[1, s70, 512]" = tensor_15.view(size_62);  tensor_15 = size_62 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_14: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_13, l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_13 = l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_15: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_14, 0.0, False, False);  attn_output_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_20: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_19, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_19 = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_28: "f32[1, s70, 2048]" = 0.5 * hidden_states_20
        pow_4: "f32[1, s70, 2048]" = torch.pow(hidden_states_20, 3.0)
        mul_29: "f32[1, s70, 2048]" = 0.044715 * pow_4;  pow_4 = None
        add_27: "f32[1, s70, 2048]" = hidden_states_20 + mul_29;  hidden_states_20 = mul_29 = None
        mul_30: "f32[1, s70, 2048]" = 0.7978845608028654 * add_27;  add_27 = None
        tanh_3: "f32[1, s70, 2048]" = torch.tanh(mul_30);  mul_30 = None
        add_28: "f32[1, s70, 2048]" = 1.0 + tanh_3;  tanh_3 = None
        hidden_states_21: "f32[1, s70, 2048]" = mul_28 * add_28;  mul_28 = add_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_22: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_21, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_21 = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_23: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_22, 0.0, False, False);  hidden_states_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_29: "f32[1, s70, 512]" = attn_output_15 + hidden_states_23;  attn_output_15 = hidden_states_23 = None
        hidden_states_24: "f32[1, s70, 512]" = add_29 + hidden_states_18;  add_29 = hidden_states_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_25: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_24, (512,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_16: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_25, l_self_modules_h_modules_4_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_4_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_16: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_25, l_self_modules_h_modules_4_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_4_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_8: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_25, l_self_modules_h_modules_4_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_4_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_64 = torch.Size([1, s70, 4, 128])
        tensor_16: "f32[1, s70, 4, 128]" = query_16.view(size_64);  query_16 = size_64 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_66 = torch.Size([1, s70, 4, 128])
        tensor_17: "f32[1, s70, 4, 128]" = key_16.view(size_66);  key_16 = size_66 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_68 = torch.Size([1, s70, 4, 128])
        tensor_18: "f32[1, s70, 4, 128]" = value_8.view(size_68);  value_8 = size_68 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_9: "f32[1, 4, s70, 128]" = tensor_18.permute(0, 2, 1, 3);  tensor_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_4: "f32[1, 2048, 64]" = l_self_modules_h_modules_4_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_4_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_4: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_4: "i64[1, s70, 64]" = unsqueeze_4.repeat(1, 1, 64);  unsqueeze_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_4: "f32[1, s70, 64]" = torch.gather(embed_positions_4, 1, repeated_position_ids_4);  embed_positions_4 = repeated_position_ids_4 = None
        sincos_4: "f32[1, s70, 64]" = gather_4.to(torch.float32);  gather_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_4 = torch.functional.split(sincos_4, 32, dim = -1);  sincos_4 = None
        sin_12: "f32[1, s70, 32]" = split_4[0]
        cos_12: "f32[1, s70, 32]" = split_4[1];  split_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_8: "f32[1, s70, 4, 64]" = tensor_17[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_4: "f32[1, s70, 4, 64]" = tensor_17[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_8: "f32[1, s70, 4, 64]" = tensor_16[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_4: "f32[1, s70, 4, 64]" = tensor_16[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_250: "f32[1, s70, 1, 32]" = sin_12[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_13: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_250, 2, 3);  getitem_250 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_251: "f32[1, s70, 1, 32]" = cos_12[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_13: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_251, 2, 3);  getitem_251 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_32: "f32[1, s70, 4, 64]" = k_rot_8 * cos_13;  cos_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_8: "f32[1, s70, 4, 32]" = k_rot_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_8: "f32[1, s70, 4, 32]" = k_rot_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_8: "f32[1, s70, 4, 32]" = -x2_8;  x2_8 = None
        x_8: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_8, x1_8), dim = -1);  neg_8 = x1_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_8: "f32[1, s70, 4, 64]" = x_8.flatten(-2);  x_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_33: "f32[1, s70, 4, 64]" = flatten_8 * sin_13;  flatten_8 = sin_13 = None
        k_rot_9: "f32[1, s70, 4, 64]" = mul_32 + mul_33;  mul_32 = mul_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_254: "f32[1, s70, 1, 32]" = sin_12[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_12 = None
        sin_14: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_254, 2, 3);  getitem_254 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_255: "f32[1, s70, 1, 32]" = cos_12[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_12 = None
        cos_14: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_255, 2, 3);  getitem_255 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_34: "f32[1, s70, 4, 64]" = q_rot_8 * cos_14;  cos_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_9: "f32[1, s70, 4, 32]" = q_rot_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_9: "f32[1, s70, 4, 32]" = q_rot_8[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_9: "f32[1, s70, 4, 32]" = -x2_9;  x2_9 = None
        x_9: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_9, x1_9), dim = -1);  neg_9 = x1_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_9: "f32[1, s70, 4, 64]" = x_9.flatten(-2);  x_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_35: "f32[1, s70, 4, 64]" = flatten_9 * sin_14;  flatten_9 = sin_14 = None
        q_rot_9: "f32[1, s70, 4, 64]" = mul_34 + mul_35;  mul_34 = mul_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_17: "f32[1, s70, 4, 128]" = torch.cat([k_rot_9, k_pass_4], dim = -1);  k_rot_9 = k_pass_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_17: "f32[1, s70, 4, 128]" = torch.cat([q_rot_9, q_pass_4], dim = -1);  q_rot_9 = q_pass_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_18: "f32[1, 4, s70, 128]" = key_17.permute(0, 2, 1, 3);  key_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_18: "f32[1, 4, s70, 128]" = query_17.permute(0, 2, 1, 3);  query_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_19: "f32[1, 4, s70, 128]" = query_18.to(torch.float32);  query_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_19: "f32[1, 4, s70, 128]" = key_18.to(torch.float32);  key_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_4: "f32[1, 4, 128, s70]" = key_19.transpose(-1, -2);  key_19 = None
        attn_weights_24: "f32[1, 4, s70, s70]" = torch.matmul(query_19, transpose_4);  query_19 = transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_25: "f32[1, 4, s70, s70]" = attn_weights_24 / l_self_modules_h_modules_4_modules_attn_scale_attn;  attn_weights_24 = l_self_modules_h_modules_4_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_8: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_26: "f32[1, 4, s70, s70]" = attn_weights_25 + causal_mask_8;  attn_weights_25 = causal_mask_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_27: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_26, dim = -1);  attn_weights_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_28: "f32[1, 4, s70, s70]" = attn_weights_27.to(torch.float32);  attn_weights_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_29: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_28, 0.0, False, False);  attn_weights_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_16: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_29, value_9);  attn_weights_29 = value_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_19: "f32[1, s70, 4, 128]" = attn_output_16.permute(0, 2, 1, 3);  attn_output_16 = None
        tensor_19: "f32[1, s70, 4, 128]" = permute_19.contiguous();  permute_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_77 = torch.Size([1, s70, 512])
        attn_output_17: "f32[1, s70, 512]" = tensor_19.view(size_77);  tensor_19 = size_77 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_18: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_17, l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_17 = l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_19: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_18, 0.0, False, False);  attn_output_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_26: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_25, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_25 = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_36: "f32[1, s70, 2048]" = 0.5 * hidden_states_26
        pow_5: "f32[1, s70, 2048]" = torch.pow(hidden_states_26, 3.0)
        mul_37: "f32[1, s70, 2048]" = 0.044715 * pow_5;  pow_5 = None
        add_34: "f32[1, s70, 2048]" = hidden_states_26 + mul_37;  hidden_states_26 = mul_37 = None
        mul_38: "f32[1, s70, 2048]" = 0.7978845608028654 * add_34;  add_34 = None
        tanh_4: "f32[1, s70, 2048]" = torch.tanh(mul_38);  mul_38 = None
        add_35: "f32[1, s70, 2048]" = 1.0 + tanh_4;  tanh_4 = None
        hidden_states_27: "f32[1, s70, 2048]" = mul_36 * add_35;  mul_36 = add_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_28: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_27, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_27 = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_29: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_28, 0.0, False, False);  hidden_states_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_36: "f32[1, s70, 512]" = attn_output_19 + hidden_states_29;  attn_output_19 = hidden_states_29 = None
        hidden_states_30: "f32[1, s70, 512]" = add_36 + hidden_states_24;  add_36 = hidden_states_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_31: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_30, (512,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_20: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_31, l_self_modules_h_modules_5_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_5_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_20: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_31, l_self_modules_h_modules_5_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_5_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_10: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_31, l_self_modules_h_modules_5_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_5_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_79 = torch.Size([1, s70, 4, 128])
        tensor_20: "f32[1, s70, 4, 128]" = query_20.view(size_79);  query_20 = size_79 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_81 = torch.Size([1, s70, 4, 128])
        tensor_21: "f32[1, s70, 4, 128]" = key_20.view(size_81);  key_20 = size_81 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_83 = torch.Size([1, s70, 4, 128])
        tensor_22: "f32[1, s70, 4, 128]" = value_10.view(size_83);  value_10 = size_83 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_11: "f32[1, 4, s70, 128]" = tensor_22.permute(0, 2, 1, 3);  tensor_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_5: "f32[1, 2048, 64]" = l_self_modules_h_modules_5_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_5_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_5: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_5: "i64[1, s70, 64]" = unsqueeze_5.repeat(1, 1, 64);  unsqueeze_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_5: "f32[1, s70, 64]" = torch.gather(embed_positions_5, 1, repeated_position_ids_5);  embed_positions_5 = repeated_position_ids_5 = None
        sincos_5: "f32[1, s70, 64]" = gather_5.to(torch.float32);  gather_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_5 = torch.functional.split(sincos_5, 32, dim = -1);  sincos_5 = None
        sin_15: "f32[1, s70, 32]" = split_5[0]
        cos_15: "f32[1, s70, 32]" = split_5[1];  split_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_10: "f32[1, s70, 4, 64]" = tensor_21[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_5: "f32[1, s70, 4, 64]" = tensor_21[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_10: "f32[1, s70, 4, 64]" = tensor_20[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_5: "f32[1, s70, 4, 64]" = tensor_20[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_303: "f32[1, s70, 1, 32]" = sin_15[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_16: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_303, 2, 3);  getitem_303 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_304: "f32[1, s70, 1, 32]" = cos_15[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_16: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_304, 2, 3);  getitem_304 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_40: "f32[1, s70, 4, 64]" = k_rot_10 * cos_16;  cos_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_10: "f32[1, s70, 4, 32]" = k_rot_10[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_10: "f32[1, s70, 4, 32]" = k_rot_10[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_10: "f32[1, s70, 4, 32]" = -x2_10;  x2_10 = None
        x_10: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_10, x1_10), dim = -1);  neg_10 = x1_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_10: "f32[1, s70, 4, 64]" = x_10.flatten(-2);  x_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_41: "f32[1, s70, 4, 64]" = flatten_10 * sin_16;  flatten_10 = sin_16 = None
        k_rot_11: "f32[1, s70, 4, 64]" = mul_40 + mul_41;  mul_40 = mul_41 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_307: "f32[1, s70, 1, 32]" = sin_15[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_15 = None
        sin_17: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_307, 2, 3);  getitem_307 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_308: "f32[1, s70, 1, 32]" = cos_15[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_15 = None
        cos_17: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_308, 2, 3);  getitem_308 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_42: "f32[1, s70, 4, 64]" = q_rot_10 * cos_17;  cos_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_11: "f32[1, s70, 4, 32]" = q_rot_10[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_11: "f32[1, s70, 4, 32]" = q_rot_10[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_11: "f32[1, s70, 4, 32]" = -x2_11;  x2_11 = None
        x_11: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_11, x1_11), dim = -1);  neg_11 = x1_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_11: "f32[1, s70, 4, 64]" = x_11.flatten(-2);  x_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_43: "f32[1, s70, 4, 64]" = flatten_11 * sin_17;  flatten_11 = sin_17 = None
        q_rot_11: "f32[1, s70, 4, 64]" = mul_42 + mul_43;  mul_42 = mul_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_21: "f32[1, s70, 4, 128]" = torch.cat([k_rot_11, k_pass_5], dim = -1);  k_rot_11 = k_pass_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_21: "f32[1, s70, 4, 128]" = torch.cat([q_rot_11, q_pass_5], dim = -1);  q_rot_11 = q_pass_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_22: "f32[1, 4, s70, 128]" = key_21.permute(0, 2, 1, 3);  key_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_22: "f32[1, 4, s70, 128]" = query_21.permute(0, 2, 1, 3);  query_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_23: "f32[1, 4, s70, 128]" = query_22.to(torch.float32);  query_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_23: "f32[1, 4, s70, 128]" = key_22.to(torch.float32);  key_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_5: "f32[1, 4, 128, s70]" = key_23.transpose(-1, -2);  key_23 = None
        attn_weights_30: "f32[1, 4, s70, s70]" = torch.matmul(query_23, transpose_5);  query_23 = transpose_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_31: "f32[1, 4, s70, s70]" = attn_weights_30 / l_self_modules_h_modules_5_modules_attn_scale_attn;  attn_weights_30 = l_self_modules_h_modules_5_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_9: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_32: "f32[1, 4, s70, s70]" = attn_weights_31 + causal_mask_9;  attn_weights_31 = causal_mask_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_33: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_32, dim = -1);  attn_weights_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_34: "f32[1, 4, s70, s70]" = attn_weights_33.to(torch.float32);  attn_weights_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_35: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_34, 0.0, False, False);  attn_weights_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_20: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_35, value_11);  attn_weights_35 = value_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_23: "f32[1, s70, 4, 128]" = attn_output_20.permute(0, 2, 1, 3);  attn_output_20 = None
        tensor_23: "f32[1, s70, 4, 128]" = permute_23.contiguous();  permute_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_92 = torch.Size([1, s70, 512])
        attn_output_21: "f32[1, s70, 512]" = tensor_23.view(size_92);  tensor_23 = size_92 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_22: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_21, l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_21 = l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_23: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_22, 0.0, False, False);  attn_output_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_32: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_31, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_31 = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_44: "f32[1, s70, 2048]" = 0.5 * hidden_states_32
        pow_6: "f32[1, s70, 2048]" = torch.pow(hidden_states_32, 3.0)
        mul_45: "f32[1, s70, 2048]" = 0.044715 * pow_6;  pow_6 = None
        add_41: "f32[1, s70, 2048]" = hidden_states_32 + mul_45;  hidden_states_32 = mul_45 = None
        mul_46: "f32[1, s70, 2048]" = 0.7978845608028654 * add_41;  add_41 = None
        tanh_5: "f32[1, s70, 2048]" = torch.tanh(mul_46);  mul_46 = None
        add_42: "f32[1, s70, 2048]" = 1.0 + tanh_5;  tanh_5 = None
        hidden_states_33: "f32[1, s70, 2048]" = mul_44 * add_42;  mul_44 = add_42 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_34: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_33, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_33 = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_35: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_34, 0.0, False, False);  hidden_states_34 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_43: "f32[1, s70, 512]" = attn_output_23 + hidden_states_35;  attn_output_23 = hidden_states_35 = None
        hidden_states_36: "f32[1, s70, 512]" = add_43 + hidden_states_30;  add_43 = hidden_states_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_37: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_36, (512,), l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_24: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_37, l_self_modules_h_modules_6_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_6_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_24: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_37, l_self_modules_h_modules_6_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_6_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_12: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_37, l_self_modules_h_modules_6_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_6_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_94 = torch.Size([1, s70, 4, 128])
        tensor_24: "f32[1, s70, 4, 128]" = query_24.view(size_94);  query_24 = size_94 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_96 = torch.Size([1, s70, 4, 128])
        tensor_25: "f32[1, s70, 4, 128]" = key_24.view(size_96);  key_24 = size_96 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_98 = torch.Size([1, s70, 4, 128])
        tensor_26: "f32[1, s70, 4, 128]" = value_12.view(size_98);  value_12 = size_98 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_13: "f32[1, 4, s70, 128]" = tensor_26.permute(0, 2, 1, 3);  tensor_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_6: "f32[1, 2048, 64]" = l_self_modules_h_modules_6_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_6_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_6: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1)
        repeated_position_ids_6: "i64[1, s70, 64]" = unsqueeze_6.repeat(1, 1, 64);  unsqueeze_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_6: "f32[1, s70, 64]" = torch.gather(embed_positions_6, 1, repeated_position_ids_6);  embed_positions_6 = repeated_position_ids_6 = None
        sincos_6: "f32[1, s70, 64]" = gather_6.to(torch.float32);  gather_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_6 = torch.functional.split(sincos_6, 32, dim = -1);  sincos_6 = None
        sin_18: "f32[1, s70, 32]" = split_6[0]
        cos_18: "f32[1, s70, 32]" = split_6[1];  split_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_12: "f32[1, s70, 4, 64]" = tensor_25[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_6: "f32[1, s70, 4, 64]" = tensor_25[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_12: "f32[1, s70, 4, 64]" = tensor_24[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_6: "f32[1, s70, 4, 64]" = tensor_24[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_356: "f32[1, s70, 1, 32]" = sin_18[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_19: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_356, 2, 3);  getitem_356 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_357: "f32[1, s70, 1, 32]" = cos_18[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_19: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_357, 2, 3);  getitem_357 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_48: "f32[1, s70, 4, 64]" = k_rot_12 * cos_19;  cos_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_12: "f32[1, s70, 4, 32]" = k_rot_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_12: "f32[1, s70, 4, 32]" = k_rot_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_12: "f32[1, s70, 4, 32]" = -x2_12;  x2_12 = None
        x_12: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_12, x1_12), dim = -1);  neg_12 = x1_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_12: "f32[1, s70, 4, 64]" = x_12.flatten(-2);  x_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_49: "f32[1, s70, 4, 64]" = flatten_12 * sin_19;  flatten_12 = sin_19 = None
        k_rot_13: "f32[1, s70, 4, 64]" = mul_48 + mul_49;  mul_48 = mul_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_360: "f32[1, s70, 1, 32]" = sin_18[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_18 = None
        sin_20: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_360, 2, 3);  getitem_360 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_361: "f32[1, s70, 1, 32]" = cos_18[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_18 = None
        cos_20: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_361, 2, 3);  getitem_361 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_50: "f32[1, s70, 4, 64]" = q_rot_12 * cos_20;  cos_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_13: "f32[1, s70, 4, 32]" = q_rot_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_13: "f32[1, s70, 4, 32]" = q_rot_12[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_13: "f32[1, s70, 4, 32]" = -x2_13;  x2_13 = None
        x_13: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_13, x1_13), dim = -1);  neg_13 = x1_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_13: "f32[1, s70, 4, 64]" = x_13.flatten(-2);  x_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_51: "f32[1, s70, 4, 64]" = flatten_13 * sin_20;  flatten_13 = sin_20 = None
        q_rot_13: "f32[1, s70, 4, 64]" = mul_50 + mul_51;  mul_50 = mul_51 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_25: "f32[1, s70, 4, 128]" = torch.cat([k_rot_13, k_pass_6], dim = -1);  k_rot_13 = k_pass_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_25: "f32[1, s70, 4, 128]" = torch.cat([q_rot_13, q_pass_6], dim = -1);  q_rot_13 = q_pass_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_26: "f32[1, 4, s70, 128]" = key_25.permute(0, 2, 1, 3);  key_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_26: "f32[1, 4, s70, 128]" = query_25.permute(0, 2, 1, 3);  query_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_27: "f32[1, 4, s70, 128]" = query_26.to(torch.float32);  query_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_27: "f32[1, 4, s70, 128]" = key_26.to(torch.float32);  key_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_6: "f32[1, 4, 128, s70]" = key_27.transpose(-1, -2);  key_27 = None
        attn_weights_36: "f32[1, 4, s70, s70]" = torch.matmul(query_27, transpose_6);  query_27 = transpose_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_37: "f32[1, 4, s70, s70]" = attn_weights_36 / l_self_modules_h_modules_6_modules_attn_scale_attn;  attn_weights_36 = l_self_modules_h_modules_6_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_10: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_38: "f32[1, 4, s70, s70]" = attn_weights_37 + causal_mask_10;  attn_weights_37 = causal_mask_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_39: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_38, dim = -1);  attn_weights_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_40: "f32[1, 4, s70, s70]" = attn_weights_39.to(torch.float32);  attn_weights_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_41: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_40, 0.0, False, False);  attn_weights_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_24: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_41, value_13);  attn_weights_41 = value_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_27: "f32[1, s70, 4, 128]" = attn_output_24.permute(0, 2, 1, 3);  attn_output_24 = None
        tensor_27: "f32[1, s70, 4, 128]" = permute_27.contiguous();  permute_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_107 = torch.Size([1, s70, 512])
        attn_output_25: "f32[1, s70, 512]" = tensor_27.view(size_107);  tensor_27 = size_107 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_26: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_25, l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_25 = l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_27: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_26, 0.0, False, False);  attn_output_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_38: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_37, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_37 = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_52: "f32[1, s70, 2048]" = 0.5 * hidden_states_38
        pow_7: "f32[1, s70, 2048]" = torch.pow(hidden_states_38, 3.0)
        mul_53: "f32[1, s70, 2048]" = 0.044715 * pow_7;  pow_7 = None
        add_48: "f32[1, s70, 2048]" = hidden_states_38 + mul_53;  hidden_states_38 = mul_53 = None
        mul_54: "f32[1, s70, 2048]" = 0.7978845608028654 * add_48;  add_48 = None
        tanh_6: "f32[1, s70, 2048]" = torch.tanh(mul_54);  mul_54 = None
        add_49: "f32[1, s70, 2048]" = 1.0 + tanh_6;  tanh_6 = None
        hidden_states_39: "f32[1, s70, 2048]" = mul_52 * add_49;  mul_52 = add_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_40: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_39, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_39 = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_41: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_40, 0.0, False, False);  hidden_states_40 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_50: "f32[1, s70, 512]" = attn_output_27 + hidden_states_41;  attn_output_27 = hidden_states_41 = None
        hidden_states_42: "f32[1, s70, 512]" = add_50 + hidden_states_36;  add_50 = hidden_states_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:448 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_43: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_42, (512,), l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:202 in forward, code: query = self.q_proj(hidden_states)
        query_28: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_43, l_self_modules_h_modules_7_modules_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_h_modules_7_modules_attn_modules_q_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:203 in forward, code: key = self.k_proj(hidden_states)
        key_28: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_43, l_self_modules_h_modules_7_modules_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_h_modules_7_modules_attn_modules_k_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:204 in forward, code: value = self.v_proj(hidden_states)
        value_14: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_43, l_self_modules_h_modules_7_modules_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_h_modules_7_modules_attn_modules_v_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_109 = torch.Size([1, s70, 4, 128])
        tensor_28: "f32[1, s70, 4, 128]" = query_28.view(size_109);  query_28 = size_109 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_111 = torch.Size([1, s70, 4, 128])
        tensor_29: "f32[1, s70, 4, 128]" = key_28.view(size_111);  key_28 = size_111 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:127 in _split_heads, code: tensor = tensor.view(new_shape)
        size_113 = torch.Size([1, s70, 4, 128])
        tensor_30: "f32[1, s70, 4, 128]" = value_14.view(size_113);  value_14 = size_113 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:133 in _split_heads, code: return tensor.permute(0, 2, 1, 3)  # (batch, head, seq_length, head_features)
        value_15: "f32[1, 4, s70, 128]" = tensor_30.permute(0, 2, 1, 3);  tensor_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:186 in _get_embed_positions, code: return embed_positions.repeat(position_ids.shape[0], 1, 1)
        embed_positions_7: "f32[1, 2048, 64]" = l_self_modules_h_modules_7_modules_attn_embed_positions.repeat(1, 1, 1);  l_self_modules_h_modules_7_modules_attn_embed_positions = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:217 in forward, code: repeated_position_ids = position_ids.unsqueeze(-1).repeat(1, 1, embed_positions.shape[-1])
        unsqueeze_7: "i64[1, s70, 1]" = l_position_ids_.unsqueeze(-1);  l_position_ids_ = None
        repeated_position_ids_7: "i64[1, s70, 64]" = unsqueeze_7.repeat(1, 1, 64);  unsqueeze_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:218 in forward, code: sincos = torch.gather(embed_positions, 1, repeated_position_ids).to(key.dtype)
        gather_7: "f32[1, s70, 64]" = torch.gather(embed_positions_7, 1, repeated_position_ids_7);  embed_positions_7 = repeated_position_ids_7 = None
        sincos_7: "f32[1, s70, 64]" = gather_7.to(torch.float32);  gather_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:219 in forward, code: sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        split_7 = torch.functional.split(sincos_7, 32, dim = -1);  sincos_7 = None
        sin_21: "f32[1, s70, 32]" = split_7[0]
        cos_21: "f32[1, s70, 32]" = split_7[1];  split_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:222 in forward, code: k_rot = key[:, :, :, : self.rotary_dim]
        k_rot_14: "f32[1, s70, 4, 64]" = tensor_29[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:223 in forward, code: k_pass = key[:, :, :, self.rotary_dim :]
        k_pass_7: "f32[1, s70, 4, 64]" = tensor_29[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:225 in forward, code: q_rot = query[:, :, :, : self.rotary_dim]
        q_rot_14: "f32[1, s70, 4, 64]" = tensor_28[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:226 in forward, code: q_pass = query[:, :, :, self.rotary_dim :]
        q_pass_7: "f32[1, s70, 4, 64]" = tensor_28[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(64, None, None))];  tensor_28 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_409: "f32[1, s70, 1, 32]" = sin_21[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        sin_22: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_409, 2, 3);  getitem_409 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_410: "f32[1, s70, 1, 32]" = cos_21[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))]
        cos_22: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_410, 2, 3);  getitem_410 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_56: "f32[1, s70, 4, 64]" = k_rot_14 * cos_22;  cos_22 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_14: "f32[1, s70, 4, 32]" = k_rot_14[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_14: "f32[1, s70, 4, 32]" = k_rot_14[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  k_rot_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_14: "f32[1, s70, 4, 32]" = -x2_14;  x2_14 = None
        x_14: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_14, x1_14), dim = -1);  neg_14 = x1_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_14: "f32[1, s70, 4, 64]" = x_14.flatten(-2);  x_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_57: "f32[1, s70, 4, 64]" = flatten_14 * sin_22;  flatten_14 = sin_22 = None
        k_rot_15: "f32[1, s70, 4, 64]" = mul_56 + mul_57;  mul_56 = mul_57 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:81 in apply_rotary_pos_emb, code: sin = torch.repeat_interleave(sin[:, :, None, :], 2, 3)
        getitem_413: "f32[1, s70, 1, 32]" = sin_21[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  sin_21 = None
        sin_23: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_413, 2, 3);  getitem_413 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:82 in apply_rotary_pos_emb, code: cos = torch.repeat_interleave(cos[:, :, None, :], 2, 3)
        getitem_414: "f32[1, s70, 1, 32]" = cos_21[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  cos_21 = None
        cos_23: "f32[1, s70, 1, 64]" = torch.repeat_interleave(getitem_414, 2, 3);  getitem_414 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_58: "f32[1, s70, 4, 64]" = q_rot_14 * cos_23;  cos_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:74 in rotate_every_two, code: x1 = x[:, :, :, ::2]
        x1_15: "f32[1, s70, 4, 32]" = q_rot_14[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:75 in rotate_every_two, code: x2 = x[:, :, :, 1::2]
        x2_15: "f32[1, s70, 4, 32]" = q_rot_14[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(1, None, 2))];  q_rot_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:76 in rotate_every_two, code: x = torch.stack((-x2, x1), dim=-1)
        neg_15: "f32[1, s70, 4, 32]" = -x2_15;  x2_15 = None
        x_15: "f32[1, s70, 4, 32, 2]" = torch.stack((neg_15, x1_15), dim = -1);  neg_15 = x1_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:77 in rotate_every_two, code: return x.flatten(-2)  # in einsum notation: rearrange(x, '... d j -> ... (d j)')
        flatten_15: "f32[1, s70, 4, 64]" = x_15.flatten(-2);  x_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:83 in apply_rotary_pos_emb, code: return (tensor * cos) + (rotate_every_two(tensor) * sin)
        mul_59: "f32[1, s70, 4, 64]" = flatten_15 * sin_23;  flatten_15 = sin_23 = None
        q_rot_15: "f32[1, s70, 4, 64]" = mul_58 + mul_59;  mul_58 = mul_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:231 in forward, code: key = torch.cat([k_rot, k_pass], dim=-1)
        key_29: "f32[1, s70, 4, 128]" = torch.cat([k_rot_15, k_pass_7], dim = -1);  k_rot_15 = k_pass_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:232 in forward, code: query = torch.cat([q_rot, q_pass], dim=-1)
        query_29: "f32[1, s70, 4, 128]" = torch.cat([q_rot_15, q_pass_7], dim = -1);  q_rot_15 = q_pass_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:237 in forward, code: key = key.permute(0, 2, 1, 3)
        key_30: "f32[1, 4, s70, 128]" = key_29.permute(0, 2, 1, 3);  key_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:238 in forward, code: query = query.permute(0, 2, 1, 3)
        query_30: "f32[1, 4, s70, 128]" = query_29.permute(0, 2, 1, 3);  query_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:159 in _attn, code: query = query.to(torch.float32)
        query_31: "f32[1, 4, s70, 128]" = query_30.to(torch.float32);  query_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:160 in _attn, code: key = key.to(torch.float32)
        key_31: "f32[1, 4, s70, 128]" = key_30.to(torch.float32);  key_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:162 in _attn, code: attn_weights = torch.matmul(query, key.transpose(-1, -2))
        transpose_7: "f32[1, 4, 128, s70]" = key_31.transpose(-1, -2);  key_31 = None
        attn_weights_42: "f32[1, 4, s70, s70]" = torch.matmul(query_31, transpose_7);  query_31 = transpose_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:163 in _attn, code: attn_weights = attn_weights / self.scale_attn
        attn_weights_43: "f32[1, 4, s70, s70]" = attn_weights_42 / l_self_modules_h_modules_7_modules_attn_scale_attn;  attn_weights_42 = l_self_modules_h_modules_7_modules_attn_scale_attn = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:166 in _attn, code: causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        causal_mask_11: "f32[1, 1, s70, s70]" = causal_mask_3[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))];  causal_mask_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:167 in _attn, code: attn_weights = attn_weights + causal_mask
        attn_weights_44: "f32[1, 4, s70, s70]" = attn_weights_43 + causal_mask_11;  attn_weights_43 = causal_mask_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:169 in _attn, code: attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights_45: "f32[1, 4, s70, s70]" = torch.nn.functional.softmax(attn_weights_44, dim = -1);  attn_weights_44 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:170 in _attn, code: attn_weights = attn_weights.to(value.dtype)
        attn_weights_46: "f32[1, 4, s70, s70]" = attn_weights_45.to(torch.float32);  attn_weights_45 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:171 in _attn, code: attn_weights = self.attn_dropout(attn_weights)
        attn_weights_47: "f32[1, 4, s70, s70]" = torch.nn.functional.dropout(attn_weights_46, 0.0, False, False);  attn_weights_46 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:177 in _attn, code: attn_output = torch.matmul(attn_weights, value)
        attn_output_28: "f32[1, 4, s70, 128]" = torch.matmul(attn_weights_47, value_15);  attn_weights_47 = value_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:144 in _merge_heads, code: tensor = tensor.permute(0, 2, 1, 3).contiguous()
        permute_31: "f32[1, s70, 4, 128]" = attn_output_28.permute(0, 2, 1, 3);  attn_output_28 = None
        tensor_31: "f32[1, s70, 4, 128]" = permute_31.contiguous();  permute_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:148 in _merge_heads, code: return tensor.view(new_shape)
        size_122 = torch.Size([1, s70, 512])
        attn_output_29: "f32[1, s70, 512]" = tensor_31.view(size_122);  tensor_31 = size_122 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:253 in forward, code: attn_output = self.out_proj(attn_output)
        attn_output_30: "f32[1, s70, 512]" = torch._C._nn.linear(attn_output_29, l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_, None);  attn_output_29 = l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:254 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_31: "f32[1, s70, 512]" = torch.nn.functional.dropout(attn_output_30, 0.0, False, False);  attn_output_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:421 in forward, code: hidden_states = self.fc_in(hidden_states)
        hidden_states_44: "f32[1, s70, 2048]" = torch._C._nn.linear(hidden_states_43, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_43 = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_60: "f32[1, s70, 2048]" = 0.5 * hidden_states_44
        pow_8: "f32[1, s70, 2048]" = torch.pow(hidden_states_44, 3.0)
        mul_61: "f32[1, s70, 2048]" = 0.044715 * pow_8;  pow_8 = None
        add_55: "f32[1, s70, 2048]" = hidden_states_44 + mul_61;  hidden_states_44 = mul_61 = None
        mul_62: "f32[1, s70, 2048]" = 0.7978845608028654 * add_55;  add_55 = None
        tanh_7: "f32[1, s70, 2048]" = torch.tanh(mul_62);  mul_62 = None
        add_56: "f32[1, s70, 2048]" = 1.0 + tanh_7;  tanh_7 = None
        hidden_states_45: "f32[1, s70, 2048]" = mul_60 * add_56;  mul_60 = add_56 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:423 in forward, code: hidden_states = self.fc_out(hidden_states)
        hidden_states_46: "f32[1, s70, 512]" = torch._C._nn.linear(hidden_states_45, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_);  hidden_states_45 = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:424 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_47: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states_46, 0.0, False, False);  hidden_states_46 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:460 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_57: "f32[1, s70, 512]" = attn_output_31 + hidden_states_47;  attn_output_31 = hidden_states_47 = None
        hidden_states_48: "f32[1, s70, 512]" = add_57 + hidden_states_42;  add_57 = hidden_states_42 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:730 in forward, code: hidden_states = self.ln_f(hidden_states)
        hidden_states_49: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_48, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  hidden_states_48 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gptj/modeling_gptj.py:732 in forward, code: hidden_states = hidden_states.view(output_shape)
        hidden_states_50: "f32[1, s70, 512]" = hidden_states_49.view((-1, s70, 512));  hidden_states_49 = s70 = None
        return (hidden_states_50,)
        
