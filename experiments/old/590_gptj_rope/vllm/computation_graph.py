from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s44)", L_input_ids_: "i32[s44]", L_self_modules_wte_parameters_weight_: "bf16[50432, 512]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)", L_position_ids_: "i64[s44]", L_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", L_self_modules_ln_f_parameters_weight_: "bf16[512]", L_self_modules_ln_f_parameters_bias_: "bf16[512]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_position_ids_ = L_position_ids_
        l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_2_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_2_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_3_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_3_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_4_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_4_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_5_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_5_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_6_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_6_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_7_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_7_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_ = L_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_
        l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_ = L_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_wte_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  l_input_ids_ = l_self_modules_wte_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        getitem_5 = submod_0[5];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_, getitem_4, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_, getitem_5, l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_3 = l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_ = getitem_4 = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_ = getitem_5 = l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_6 = submod_2[0]
        getitem_7 = submod_2[1]
        getitem_8 = submod_2[2]
        getitem_9 = submod_2[3]
        getitem_10 = submod_2[4]
        getitem_11 = submod_2[5];  submod_2 = None
        submod_3 = self.submod_3(getitem_6, s72, getitem_7, getitem_8, getitem_9);  getitem_6 = getitem_7 = getitem_8 = submod_3 = None
        submod_4 = self.submod_4(getitem_9, s72, l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_, getitem_10, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_, getitem_11, l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_9 = l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_ = getitem_10 = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_ = getitem_11 = l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_12 = submod_4[0]
        getitem_13 = submod_4[1]
        getitem_14 = submod_4[2]
        getitem_15 = submod_4[3]
        getitem_16 = submod_4[4]
        getitem_17 = submod_4[5];  submod_4 = None
        submod_5 = self.submod_5(getitem_12, s72, getitem_13, getitem_14, getitem_15);  getitem_12 = getitem_13 = getitem_14 = submod_5 = None
        submod_6 = self.submod_6(getitem_15, s72, l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_, getitem_16, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_, getitem_17, l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_15 = l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_ = getitem_16 = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_ = getitem_17 = l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_18 = submod_6[0]
        getitem_19 = submod_6[1]
        getitem_20 = submod_6[2]
        getitem_21 = submod_6[3]
        getitem_22 = submod_6[4]
        getitem_23 = submod_6[5];  submod_6 = None
        submod_7 = self.submod_7(getitem_18, s72, getitem_19, getitem_20, getitem_21);  getitem_18 = getitem_19 = getitem_20 = submod_7 = None
        submod_8 = self.submod_8(getitem_21, s72, l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_, getitem_22, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_, getitem_23, l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_21 = l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_ = getitem_22 = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_ = getitem_23 = l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_24 = submod_8[0]
        getitem_25 = submod_8[1]
        getitem_26 = submod_8[2]
        getitem_27 = submod_8[3]
        getitem_28 = submod_8[4]
        getitem_29 = submod_8[5];  submod_8 = None
        submod_9 = self.submod_9(getitem_24, s72, getitem_25, getitem_26, getitem_27);  getitem_24 = getitem_25 = getitem_26 = submod_9 = None
        submod_10 = self.submod_10(getitem_27, s72, l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_, getitem_28, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_, getitem_29, l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_27 = l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_ = getitem_28 = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_ = getitem_29 = l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_30 = submod_10[0]
        getitem_31 = submod_10[1]
        getitem_32 = submod_10[2]
        getitem_33 = submod_10[3]
        getitem_34 = submod_10[4]
        getitem_35 = submod_10[5];  submod_10 = None
        submod_11 = self.submod_11(getitem_30, s72, getitem_31, getitem_32, getitem_33);  getitem_30 = getitem_31 = getitem_32 = submod_11 = None
        submod_12 = self.submod_12(getitem_33, s72, l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_, getitem_34, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_, getitem_35, l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_33 = l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_ = getitem_34 = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_ = getitem_35 = l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_ = None
        getitem_36 = submod_12[0]
        getitem_37 = submod_12[1]
        getitem_38 = submod_12[2]
        getitem_39 = submod_12[3]
        getitem_40 = submod_12[4]
        getitem_41 = submod_12[5];  submod_12 = None
        submod_13 = self.submod_13(getitem_36, s72, getitem_37, getitem_38, getitem_39);  getitem_36 = getitem_37 = getitem_38 = submod_13 = None
        submod_14 = self.submod_14(getitem_39, s72, l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_, getitem_40, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_, getitem_41, l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_, l_position_ids_, l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_, s44);  getitem_39 = l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_ = getitem_40 = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_ = getitem_41 = l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_ = l_position_ids_ = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = s44 = None
        getitem_42 = submod_14[0]
        getitem_43 = submod_14[1]
        getitem_44 = submod_14[2]
        getitem_45 = submod_14[3]
        getitem_46 = submod_14[4]
        getitem_47 = submod_14[5];  submod_14 = None
        submod_15 = self.submod_15(getitem_42, s72, getitem_43, getitem_44, getitem_45);  getitem_42 = getitem_43 = getitem_44 = submod_15 = None
        submod_16 = self.submod_16(getitem_45, s72, l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_, getitem_46, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_, getitem_47, l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_);  getitem_45 = s72 = l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_ = getitem_46 = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_ = getitem_47 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        return (submod_16,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s44]", s72: "Sym(s44)", l_self_modules_wte_parameters_weight_: "bf16[50432, 512]", l_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s44]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s44, 512]" = torch.nn.functional.embedding(long, l_self_modules_wte_parameters_weight_);  long = l_self_modules_wte_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(embedding, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_0_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear.chunk(chunks = 3, dim = -1);  linear = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view[(Ellipsis, slice(128, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_1: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul - mul_1;  mul = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_2: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_3: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add: "bf16[s44, 4, 64]" = mul_2 + mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add), dim = -1);  sub = add = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_5: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_7: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_1: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_1), dim = -1);  sub_1 = add_1 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_2, view_4, view_5, view_3, layer_norm, embedding)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_2: "bf16[s44, 4, 128]", value: "bf16[s44, 4, 128]", output_3: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'transformer.h.0.attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states: "bf16[s44, 512]", l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", output_parallel: "bf16[s44, 512]", l_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_3.view(-1, 512);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_0_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + output_parallel;  add_2 = output_parallel = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_1_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_5: "bf16[s44, 4, 128]", value_1: "bf16[s44, 4, 128]", output_7: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'transformer.h.1.attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_3: "bf16[s44, 512]", l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_2: "bf16[s44, 512]", l_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_7.view(-1, 512);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_1_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_3, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_3 = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_2;  add_2 = hidden_states_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_2_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_5(torch.nn.Module):
        def forward(self, query_8: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_8: "bf16[s44, 4, 128]", value_2: "bf16[s44, 4, 128]", output_11: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_8, key_8, value_2, output_11, 'transformer.h.2.attn.attn');  query_8 = key_8 = value_2 = output_11 = unified_attention_with_output = None
            return ()
            
    class submod_6(torch.nn.Module):
        def forward(self, output_11: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_6: "bf16[s44, 512]", l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_5: "bf16[s44, 512]", l_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_11.view(-1, 512);  output_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_2_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_6, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_6 = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_2_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_5;  add_2 = hidden_states_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_3_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_7(torch.nn.Module):
        def forward(self, query_11: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_11: "bf16[s44, 4, 128]", value_3: "bf16[s44, 4, 128]", output_15: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_11, key_11, value_3, output_15, 'transformer.h.3.attn.attn');  query_11 = key_11 = value_3 = output_15 = unified_attention_with_output = None
            return ()
            
    class submod_8(torch.nn.Module):
        def forward(self, output_15: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_9: "bf16[s44, 512]", l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_8: "bf16[s44, 512]", l_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_15.view(-1, 512);  output_15 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_3_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_9, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_9 = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_3_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_8;  add_2 = hidden_states_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_4_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_9(torch.nn.Module):
        def forward(self, query_14: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_14: "bf16[s44, 4, 128]", value_4: "bf16[s44, 4, 128]", output_19: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_14, key_14, value_4, output_19, 'transformer.h.4.attn.attn');  query_14 = key_14 = value_4 = output_19 = unified_attention_with_output = None
            return ()
            
    class submod_10(torch.nn.Module):
        def forward(self, output_19: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_12: "bf16[s44, 512]", l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_11: "bf16[s44, 512]", l_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_19.view(-1, 512);  output_19 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_4_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_12, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_12 = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_4_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_11;  add_2 = hidden_states_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_5_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_11(torch.nn.Module):
        def forward(self, query_17: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_17: "bf16[s44, 4, 128]", value_5: "bf16[s44, 4, 128]", output_23: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_17, key_17, value_5, output_23, 'transformer.h.5.attn.attn');  query_17 = key_17 = value_5 = output_23 = unified_attention_with_output = None
            return ()
            
    class submod_12(torch.nn.Module):
        def forward(self, output_23: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_15: "bf16[s44, 512]", l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_14: "bf16[s44, 512]", l_self_modules_h_modules_6_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_6_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_23.view(-1, 512);  output_23 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_5_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_15, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_15 = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_5_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_14;  add_2 = hidden_states_14 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_6_modules_ln_1_parameters_weight_, l_self_modules_h_modules_6_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_6_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_6_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_6_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_13(torch.nn.Module):
        def forward(self, query_20: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_20: "bf16[s44, 4, 128]", value_6: "bf16[s44, 4, 128]", output_27: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_20, key_20, value_6, output_27, 'transformer.h.6.attn.attn');  query_20 = key_20 = value_6 = output_27 = unified_attention_with_output = None
            return ()
            
    class submod_14(torch.nn.Module):
        def forward(self, output_27: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_18: "bf16[s44, 512]", l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_17: "bf16[s44, 512]", l_self_modules_h_modules_7_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_7_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_: "bf16[1536, 512]", l_position_ids_: "i64[s44]", l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[2048, 128]", s44: "Sym(s44)"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_27.view(-1, 512);  output_27 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_6_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_18, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_18 = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_6_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_17;  add_2 = hidden_states_17 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:182 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_7_modules_ln_1_parameters_weight_, l_self_modules_h_modules_7_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_7_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_7_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_h_modules_7_modules_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:122 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s44]" = l_position_ids_.flatten();  l_position_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s44, 128]" = l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_h_modules_0_modules_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s44, 64]" = chunk_1[0]
            getitem_4: "bf16[s44, 64]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s44, 4, 128]" = getitem.view(s44, -1, 128);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s44, 4, 128]" = view_1[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s44, 4, 0]" = view_1[(Ellipsis, slice(128, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2)
            to: "bf16[s44, 1, 64]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s44, 1, 64]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s44, 4, 64]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s44, 4, 64]" = getitem_7 * to
            mul_5: "bf16[s44, 4, 64]" = getitem_8 * to_1
            sub: "bf16[s44, 4, 64]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s44, 4, 64]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s44, 4, 64]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s44, 4, 64]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s44, 4, 64, 2]" = torch.stack((sub, add_4), dim = -1);  sub = add_4 = None
            flatten_1: "bf16[s44, 4, 128]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s44, 4, 128]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s44, 512]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s44, 4, 128]" = getitem_1.view(s44, -1, 128);  getitem_1 = s44 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s44, 4, 128]" = view_2[(Ellipsis, slice(None, 128, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s44, 4, 0]" = view_2[(Ellipsis, slice(128, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s44, 1, 64]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s44, 1, 64]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s44, 1, 64]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s44, 1, 64]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s44, 4, 64]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s44, 4, 64]" = getitem_11 * to_2
            mul_9: "bf16[s44, 4, 64]" = getitem_12 * to_3
            sub_1: "bf16[s44, 4, 64]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s44, 4, 64]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s44, 4, 64]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s44, 4, 64]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s44, 4, 64, 2]" = torch.stack((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            flatten_2: "bf16[s44, 4, 128]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s44, 4, 128]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s44, 512]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s44, 4, 128]" = reshape.view(-1, 4, 128);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s44, 4, 128]" = empty.view(-1, 4, 128);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s44, 4, 128]" = reshape_1.view(-1, 4, 128);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s44, 4, 128]" = getitem_2.view(-1, 4, 128);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_15(torch.nn.Module):
        def forward(self, query_23: "bf16[s44, 4, 128]", s72: "Sym(s44)", key_23: "bf16[s44, 4, 128]", value_7: "bf16[s44, 4, 128]", output_31: "bf16[s44, 4, 128]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_23, key_23, value_7, output_31, 'transformer.h.7.attn.attn');  query_23 = key_23 = value_7 = output_31 = unified_attention_with_output = None
            return ()
            
    class submod_16(torch.nn.Module):
        def forward(self, output_31: "bf16[s44, 4, 128]", s72: "Sym(s44)", l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_: "bf16[512, 512]", hidden_states_21: "bf16[s44, 512]", l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_: "bf16[512]", hidden_states_20: "bf16[s44, 512]", l_self_modules_ln_f_parameters_weight_: "bf16[512]", l_self_modules_ln_f_parameters_bias_: "bf16[512]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_31.view(-1, 512);  output_31 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_, None);  view = l_self_modules_h_modules_7_modules_attn_modules_out_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(hidden_states_21, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_);  hidden_states_21 = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_in_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_, l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_);  mul_3 = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_weight_ = l_self_modules_h_modules_7_modules_mlp_modules_fc_out_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:188 in forward, code: hidden_states = attn_output + mlp_output + residual
            add_2: "bf16[s44, 512]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s44, 512]" = add_2 + hidden_states_20;  add_2 = hidden_states_20 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt_j.py:239 in forward, code: hidden_states = self.ln_f(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  add_3 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
            return layer_norm
            