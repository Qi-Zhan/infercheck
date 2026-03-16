from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s44)", L_input_ids_: "i32[s44]", L_self_modules_wte_parameters_weight_: "bf16[25152, 512]", L_self_modules_wpe_parameters_weight_: "bf16[1024, 512]", s44: "Sym(s44)", L_position_ids_: "i64[s44]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", L_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", L_self_modules_ln_f_parameters_weight_: "bf16[512]", L_self_modules_ln_f_parameters_bias_: "bf16[512]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_self_modules_wpe_parameters_weight_ = L_self_modules_wpe_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_8_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_8_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_8_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_8_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_9_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_9_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_9_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_9_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_10_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_10_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_10_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_10_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_11_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_11_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_11_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_11_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_wte_parameters_weight_, l_position_ids_, l_self_modules_wpe_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_, s44);  l_input_ids_ = l_self_modules_wte_parameters_weight_ = l_position_ids_ = l_self_modules_wpe_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_, getitem_4, l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_3 = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = getitem_4 = l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8);  getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_, getitem_9, l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_8 = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = getitem_9 = l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_10 = submod_4[0]
        getitem_11 = submod_4[1]
        getitem_12 = submod_4[2]
        getitem_13 = submod_4[3]
        getitem_14 = submod_4[4];  submod_4 = None
        submod_5 = self.submod_5(getitem_10, s72, getitem_11, getitem_12, getitem_13);  getitem_10 = getitem_11 = getitem_12 = submod_5 = None
        submod_6 = self.submod_6(getitem_13, s72, l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_, getitem_14, l_self_modules_h_modules_2_modules_ln_2_parameters_weight_, l_self_modules_h_modules_2_modules_ln_2_parameters_bias_, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_13 = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = getitem_14 = l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_15 = submod_6[0]
        getitem_16 = submod_6[1]
        getitem_17 = submod_6[2]
        getitem_18 = submod_6[3]
        getitem_19 = submod_6[4];  submod_6 = None
        submod_7 = self.submod_7(getitem_15, s72, getitem_16, getitem_17, getitem_18);  getitem_15 = getitem_16 = getitem_17 = submod_7 = None
        submod_8 = self.submod_8(getitem_18, s72, l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_, getitem_19, l_self_modules_h_modules_3_modules_ln_2_parameters_weight_, l_self_modules_h_modules_3_modules_ln_2_parameters_bias_, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_18 = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = getitem_19 = l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_20 = submod_8[0]
        getitem_21 = submod_8[1]
        getitem_22 = submod_8[2]
        getitem_23 = submod_8[3]
        getitem_24 = submod_8[4];  submod_8 = None
        submod_9 = self.submod_9(getitem_20, s72, getitem_21, getitem_22, getitem_23);  getitem_20 = getitem_21 = getitem_22 = submod_9 = None
        submod_10 = self.submod_10(getitem_23, s72, l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_, getitem_24, l_self_modules_h_modules_4_modules_ln_2_parameters_weight_, l_self_modules_h_modules_4_modules_ln_2_parameters_bias_, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_23 = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = getitem_24 = l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_25 = submod_10[0]
        getitem_26 = submod_10[1]
        getitem_27 = submod_10[2]
        getitem_28 = submod_10[3]
        getitem_29 = submod_10[4];  submod_10 = None
        submod_11 = self.submod_11(getitem_25, s72, getitem_26, getitem_27, getitem_28);  getitem_25 = getitem_26 = getitem_27 = submod_11 = None
        submod_12 = self.submod_12(getitem_28, s72, l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_, getitem_29, l_self_modules_h_modules_5_modules_ln_2_parameters_weight_, l_self_modules_h_modules_5_modules_ln_2_parameters_bias_, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_28 = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = getitem_29 = l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_30 = submod_12[0]
        getitem_31 = submod_12[1]
        getitem_32 = submod_12[2]
        getitem_33 = submod_12[3]
        getitem_34 = submod_12[4];  submod_12 = None
        submod_13 = self.submod_13(getitem_30, s72, getitem_31, getitem_32, getitem_33);  getitem_30 = getitem_31 = getitem_32 = submod_13 = None
        submod_14 = self.submod_14(getitem_33, s72, l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_, getitem_34, l_self_modules_h_modules_6_modules_ln_2_parameters_weight_, l_self_modules_h_modules_6_modules_ln_2_parameters_bias_, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_33 = l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = getitem_34 = l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_35 = submod_14[0]
        getitem_36 = submod_14[1]
        getitem_37 = submod_14[2]
        getitem_38 = submod_14[3]
        getitem_39 = submod_14[4];  submod_14 = None
        submod_15 = self.submod_15(getitem_35, s72, getitem_36, getitem_37, getitem_38);  getitem_35 = getitem_36 = getitem_37 = submod_15 = None
        submod_16 = self.submod_16(getitem_38, s72, l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_, getitem_39, l_self_modules_h_modules_7_modules_ln_2_parameters_weight_, l_self_modules_h_modules_7_modules_ln_2_parameters_bias_, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_8_modules_ln_1_parameters_weight_, l_self_modules_h_modules_8_modules_ln_1_parameters_bias_, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_38 = l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = getitem_39 = l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_40 = submod_16[0]
        getitem_41 = submod_16[1]
        getitem_42 = submod_16[2]
        getitem_43 = submod_16[3]
        getitem_44 = submod_16[4];  submod_16 = None
        submod_17 = self.submod_17(getitem_40, s72, getitem_41, getitem_42, getitem_43);  getitem_40 = getitem_41 = getitem_42 = submod_17 = None
        submod_18 = self.submod_18(getitem_43, s72, l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_, getitem_44, l_self_modules_h_modules_8_modules_ln_2_parameters_weight_, l_self_modules_h_modules_8_modules_ln_2_parameters_bias_, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_9_modules_ln_1_parameters_weight_, l_self_modules_h_modules_9_modules_ln_1_parameters_bias_, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_43 = l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = getitem_44 = l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_45 = submod_18[0]
        getitem_46 = submod_18[1]
        getitem_47 = submod_18[2]
        getitem_48 = submod_18[3]
        getitem_49 = submod_18[4];  submod_18 = None
        submod_19 = self.submod_19(getitem_45, s72, getitem_46, getitem_47, getitem_48);  getitem_45 = getitem_46 = getitem_47 = submod_19 = None
        submod_20 = self.submod_20(getitem_48, s72, l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_, getitem_49, l_self_modules_h_modules_9_modules_ln_2_parameters_weight_, l_self_modules_h_modules_9_modules_ln_2_parameters_bias_, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_10_modules_ln_1_parameters_weight_, l_self_modules_h_modules_10_modules_ln_1_parameters_bias_, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_48 = l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = getitem_49 = l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_50 = submod_20[0]
        getitem_51 = submod_20[1]
        getitem_52 = submod_20[2]
        getitem_53 = submod_20[3]
        getitem_54 = submod_20[4];  submod_20 = None
        submod_21 = self.submod_21(getitem_50, s72, getitem_51, getitem_52, getitem_53);  getitem_50 = getitem_51 = getitem_52 = submod_21 = None
        submod_22 = self.submod_22(getitem_53, s72, l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_, getitem_54, l_self_modules_h_modules_10_modules_ln_2_parameters_weight_, l_self_modules_h_modules_10_modules_ln_2_parameters_bias_, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_11_modules_ln_1_parameters_weight_, l_self_modules_h_modules_11_modules_ln_1_parameters_bias_, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_, s44);  getitem_53 = l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = getitem_54 = l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = s44 = None
        getitem_55 = submod_22[0]
        getitem_56 = submod_22[1]
        getitem_57 = submod_22[2]
        getitem_58 = submod_22[3]
        getitem_59 = submod_22[4];  submod_22 = None
        submod_23 = self.submod_23(getitem_55, s72, getitem_56, getitem_57, getitem_58);  getitem_55 = getitem_56 = getitem_57 = submod_23 = None
        submod_24 = self.submod_24(getitem_58, s72, l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_, getitem_59, l_self_modules_h_modules_11_modules_ln_2_parameters_weight_, l_self_modules_h_modules_11_modules_ln_2_parameters_bias_, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_);  getitem_58 = s72 = l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = getitem_59 = l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        return (submod_24,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s44]", s72: "Sym(s44)", l_self_modules_wte_parameters_weight_: "bf16[25152, 512]", l_position_ids_: "i64[s44]", l_self_modules_wpe_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:167 in get_masked_input_and_mask, code: org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
            ge: "b8[s44]" = l_input_ids_ >= 25152
            lt: "b8[s44]" = l_input_ids_ < 50257
            and_: "b8[s44]" = ge & lt;  ge = lt = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:168 in get_masked_input_and_mask, code: added_vocab_mask = (input_ >= added_vocab_start_index) & (
            ge_1: "b8[s44]" = l_input_ids_ >= 50257
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:169 in get_masked_input_and_mask, code: input_ < added_vocab_end_index
            lt_1: "b8[s44]" = l_input_ids_ < 50257
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:168 in get_masked_input_and_mask, code: added_vocab_mask = (input_ >= added_vocab_start_index) & (
            and__1: "b8[s44]" = ge_1 & lt_1;  ge_1 = lt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:176 in get_masked_input_and_mask, code: valid_offset = (org_vocab_start_index * org_vocab_mask) + (
            mul: "i64[s44]" = 25152 * and_
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:177 in get_masked_input_and_mask, code: added_offset * added_vocab_mask
            mul_1: "i64[s44]" = 25105 * and__1
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:176 in get_masked_input_and_mask, code: valid_offset = (org_vocab_start_index * org_vocab_mask) + (
            add: "i64[s44]" = mul + mul_1;  mul = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:179 in get_masked_input_and_mask, code: vocab_mask = org_vocab_mask | added_vocab_mask
            or_: "b8[s44]" = and_ | and__1;  and_ = and__1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:180 in get_masked_input_and_mask, code: input_ = vocab_mask * (input_ - valid_offset)
            sub: "i64[s44]" = l_input_ids_ - add;  l_input_ids_ = add = None
            mul_2: "i64[s44]" = or_ * sub;  sub = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:181 in get_masked_input_and_mask, code: return input_, ~vocab_mask
            invert: "b8[s44]" = ~or_;  or_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:478 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s44]" = mul_2.long();  mul_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s44, 512]" = torch.nn.functional.embedding(long, l_self_modules_wte_parameters_weight_);  long = l_self_modules_wte_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:481 in forward_native, code: output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
            unsqueeze: "b8[s44, 1]" = invert.unsqueeze(-1);  invert = None
            masked_fill_: "bf16[s44, 512]" = embedding.masked_fill_(unsqueeze, 0);  unsqueeze = masked_fill_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(embedding, group_name = 'tp:0');  embedding = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:229 in forward, code: position_embeds = self.wpe(position_ids)
            embedding_1: "bf16[s44, 512]" = torch.nn.functional.embedding(l_position_ids_, l_self_modules_wpe_parameters_weight_, None, None, 2.0, False, False);  l_position_ids_ = l_self_modules_wpe_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:230 in forward, code: hidden_states = inputs_embeds + position_embeds
            add_1: "bf16[s44, 512]" = all_reduce + embedding_1;  all_reduce = embedding_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_1, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_);  layer_norm = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear.chunk(chunks = 3, dim = -1);  linear = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_1: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_2: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_3: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view, view_2, view_3, view_1, add_1)
            
    class submod_1(torch.nn.Module):
        def forward(self, query: "bf16[s44, 4, 64]", s72: "Sym(s44)", key: "bf16[s44, 4, 64]", value: "bf16[s44, 4, 64]", output_2: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query, key, value, output_2, 'transformer.h.0.attn.attn');  query = key = value = output_2 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_2: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states: "bf16[s44, 512]", l_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_2.view(-1, 256);  output_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states;  all_reduce = hidden_states = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_1: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_1: "bf16[s44, 4, 64]", value_1: "bf16[s44, 4, 64]", output_6: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_1, key_1, value_1, output_6, 'transformer.h.1.attn.attn');  query_1 = key_1 = value_1 = output_6 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_6: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_5: "bf16[s44, 512]", l_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_6.view(-1, 256);  output_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_5;  all_reduce = hidden_states_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_5(torch.nn.Module):
        def forward(self, query_2: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_2: "bf16[s44, 4, 64]", value_2: "bf16[s44, 4, 64]", output_10: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value_2, output_10, 'transformer.h.2.attn.attn');  query_2 = key_2 = value_2 = output_10 = unified_attention_with_output = None
            return ()
            
    class submod_6(torch.nn.Module):
        def forward(self, output_10: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_10: "bf16[s44, 512]", l_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_10.view(-1, 256);  output_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_10;  all_reduce = hidden_states_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_2_modules_ln_2_parameters_weight_, l_self_modules_h_modules_2_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_7(torch.nn.Module):
        def forward(self, query_3: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_3: "bf16[s44, 4, 64]", value_3: "bf16[s44, 4, 64]", output_14: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_3, key_3, value_3, output_14, 'transformer.h.3.attn.attn');  query_3 = key_3 = value_3 = output_14 = unified_attention_with_output = None
            return ()
            
    class submod_8(torch.nn.Module):
        def forward(self, output_14: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_15: "bf16[s44, 512]", l_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_14.view(-1, 256);  output_14 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_15;  all_reduce = hidden_states_15 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_3_modules_ln_2_parameters_weight_, l_self_modules_h_modules_3_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_9(torch.nn.Module):
        def forward(self, query_4: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_4: "bf16[s44, 4, 64]", value_4: "bf16[s44, 4, 64]", output_18: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_4, key_4, value_4, output_18, 'transformer.h.4.attn.attn');  query_4 = key_4 = value_4 = output_18 = unified_attention_with_output = None
            return ()
            
    class submod_10(torch.nn.Module):
        def forward(self, output_18: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_20: "bf16[s44, 512]", l_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_18.view(-1, 256);  output_18 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_20;  all_reduce = hidden_states_20 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_4_modules_ln_2_parameters_weight_, l_self_modules_h_modules_4_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_11(torch.nn.Module):
        def forward(self, query_5: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_5: "bf16[s44, 4, 64]", value_5: "bf16[s44, 4, 64]", output_22: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_5, output_22, 'transformer.h.5.attn.attn');  query_5 = key_5 = value_5 = output_22 = unified_attention_with_output = None
            return ()
            
    class submod_12(torch.nn.Module):
        def forward(self, output_22: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_25: "bf16[s44, 512]", l_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_22.view(-1, 256);  output_22 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_25;  all_reduce = hidden_states_25 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_5_modules_ln_2_parameters_weight_, l_self_modules_h_modules_5_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_6_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_13(torch.nn.Module):
        def forward(self, query_6: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_6: "bf16[s44, 4, 64]", value_6: "bf16[s44, 4, 64]", output_26: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_6, key_6, value_6, output_26, 'transformer.h.6.attn.attn');  query_6 = key_6 = value_6 = output_26 = unified_attention_with_output = None
            return ()
            
    class submod_14(torch.nn.Module):
        def forward(self, output_26: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_30: "bf16[s44, 512]", l_self_modules_h_modules_6_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_6_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_26.view(-1, 256);  output_26 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_6_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_30;  all_reduce = hidden_states_30 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_6_modules_ln_2_parameters_weight_, l_self_modules_h_modules_6_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_6_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_7_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_15(torch.nn.Module):
        def forward(self, query_7: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_7: "bf16[s44, 4, 64]", value_7: "bf16[s44, 4, 64]", output_30: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_7, key_7, value_7, output_30, 'transformer.h.7.attn.attn');  query_7 = key_7 = value_7 = output_30 = unified_attention_with_output = None
            return ()
            
    class submod_16(torch.nn.Module):
        def forward(self, output_30: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_35: "bf16[s44, 512]", l_self_modules_h_modules_7_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_7_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_8_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_8_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_30.view(-1, 256);  output_30 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_7_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_35;  all_reduce = hidden_states_35 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_7_modules_ln_2_parameters_weight_, l_self_modules_h_modules_7_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_7_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_8_modules_ln_1_parameters_weight_, l_self_modules_h_modules_8_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_8_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_17(torch.nn.Module):
        def forward(self, query_8: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_8: "bf16[s44, 4, 64]", value_8: "bf16[s44, 4, 64]", output_34: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_8, key_8, value_8, output_34, 'transformer.h.8.attn.attn');  query_8 = key_8 = value_8 = output_34 = unified_attention_with_output = None
            return ()
            
    class submod_18(torch.nn.Module):
        def forward(self, output_34: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_40: "bf16[s44, 512]", l_self_modules_h_modules_8_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_8_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_9_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_9_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_34.view(-1, 256);  output_34 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_8_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_40;  all_reduce = hidden_states_40 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_8_modules_ln_2_parameters_weight_, l_self_modules_h_modules_8_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_8_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_8_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_8_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_8_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_9_modules_ln_1_parameters_weight_, l_self_modules_h_modules_9_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_9_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_19(torch.nn.Module):
        def forward(self, query_9: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_9: "bf16[s44, 4, 64]", value_9: "bf16[s44, 4, 64]", output_38: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_9, key_9, value_9, output_38, 'transformer.h.9.attn.attn');  query_9 = key_9 = value_9 = output_38 = unified_attention_with_output = None
            return ()
            
    class submod_20(torch.nn.Module):
        def forward(self, output_38: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_45: "bf16[s44, 512]", l_self_modules_h_modules_9_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_9_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_10_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_10_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_38.view(-1, 256);  output_38 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_9_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_45;  all_reduce = hidden_states_45 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_9_modules_ln_2_parameters_weight_, l_self_modules_h_modules_9_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_9_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_9_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_9_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_9_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_10_modules_ln_1_parameters_weight_, l_self_modules_h_modules_10_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_10_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_21(torch.nn.Module):
        def forward(self, query_10: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_10: "bf16[s44, 4, 64]", value_10: "bf16[s44, 4, 64]", output_42: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_10, key_10, value_10, output_42, 'transformer.h.10.attn.attn');  query_10 = key_10 = value_10 = output_42 = unified_attention_with_output = None
            return ()
            
    class submod_22(torch.nn.Module):
        def forward(self, output_42: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_50: "bf16[s44, 512]", l_self_modules_h_modules_10_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_10_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_h_modules_11_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_11_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_: "bf16[768, 512]", l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_: "bf16[768]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_42.view(-1, 256);  output_42 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_10_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_50;  all_reduce = hidden_states_50 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_10_modules_ln_2_parameters_weight_, l_self_modules_h_modules_10_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_10_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_10_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_10_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_10_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_11_modules_ln_1_parameters_weight_, l_self_modules_h_modules_11_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 768]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_11_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 256]" = chunk[0]
            getitem_1: "bf16[s44, 256]" = chunk[1]
            getitem_2: "bf16[s44, 256]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:367 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            size = torch.Size([s44, 256]);  s44 = None
            empty: "bf16[s44, 256]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=1));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:372 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 4, 64]" = getitem.view(-1, 4, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:373 in forward, code: output = output.view(-1, self.num_heads, self.head_size_v)
            view_2: "bf16[s44, 4, 64]" = empty.view(-1, 4, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:375 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 4, 64]" = getitem_1.view(-1, 4, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:377 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size_v)
            view_4: "bf16[s44, 4, 64]" = getitem_2.view(-1, 4, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_23(torch.nn.Module):
        def forward(self, query_11: "bf16[s44, 4, 64]", s72: "Sym(s44)", key_11: "bf16[s44, 4, 64]", value_11: "bf16[s44, 4, 64]", output_46: "bf16[s44, 4, 64]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:388 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_11, key_11, value_11, output_46, 'transformer.h.11.attn.attn');  query_11 = key_11 = value_11 = output_46 = unified_attention_with_output = None
            return ()
            
    class submod_24(torch.nn.Module):
        def forward(self, output_46: "bf16[s44, 4, 64]", s72: "Sym(s44)", l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 256]", hidden_states_55: "bf16[s44, 512]", l_self_modules_h_modules_11_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_11_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_: "bf16[1024]", l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 1024]", l_self_modules_ln_f_parameters_weight_: "bf16[512]", l_self_modules_ln_f_parameters_bias_: "bf16[512]"):
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/attention/layer.py:391 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 256]" = output_46.view(-1, 256);  output_46 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_, None);  view = l_self_modules_h_modules_11_modules_attn_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = all_reduce + hidden_states_55;  all_reduce = hidden_states_55 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_11_modules_ln_2_parameters_weight_, l_self_modules_h_modules_11_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_11_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_11_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 1024]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_11_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:324 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 1024]" = 0.5 * linear_1
            pow_1: "bf16[s44, 1024]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 1024]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 1024]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 1024]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 1024]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 1024]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 1024]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_, None);  mul_3 = l_self_modules_h_modules_11_modules_mlp_modules_c_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "bf16[s44, 512]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + all_reduce_1;  add = all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vvllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:241 in forward, code: hidden_states = self.ln_f(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  add_3 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
            return layer_norm_1
            