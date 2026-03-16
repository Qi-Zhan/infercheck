class GraphModule(torch.nn.Module):
    def forward(self, s70: "Sym(s70)", L_input_ids_: "i64[1, s70]", L_self_modules_wte_parameters_weight_: "f32[50257, 512]", s9: "Sym(s70)", L_position_ids_: "i64[1, s70]", L_self_modules_wpe_parameters_weight_: "f32[1024, 512]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_2_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_2_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_2_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_2_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_3_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_3_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_3_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_3_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_4_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_4_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_4_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_4_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_h_modules_5_modules_ln_1_parameters_weight_: "f32[512]", L_self_modules_h_modules_5_modules_ln_1_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_: "f32[1536]", L_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_: "f32[512, 1536]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_: "f32[512, 512]", L_self_modules_h_modules_5_modules_ln_2_parameters_weight_: "f32[512]", L_self_modules_h_modules_5_modules_ln_2_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_: "f32[2048]", L_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_: "f32[512, 2048]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_: "f32[512]", L_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_: "f32[2048, 512]", L_self_modules_ln_f_parameters_weight_: "f32[512]", L_self_modules_ln_f_parameters_bias_: "f32[512]"):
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
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:819 in forward, code: input_ids = input_ids.view(-1, input_shape[-1])
        input_ids: "i64[1, s70]" = l_input_ids_.view(-1, s70);  l_input_ids_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:855 in forward, code: inputs_embeds = self.wte(input_ids)
        inputs_embeds: "f32[1, s70, 512]" = torch.nn.functional.embedding(input_ids, l_self_modules_wte_parameters_weight_, None, None, 2.0, False, False);  input_ids = l_self_modules_wte_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:859 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s70]" = torch.arange(0, s70, device = device(type='cuda'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:865 in forward, code: position_embeds = self.wpe(position_ids)
        position_embeds: "f32[1, s70, 512]" = torch.nn.functional.embedding(l_position_ids_, l_self_modules_wpe_parameters_weight_, None, None, 2.0, False, False);  l_self_modules_wpe_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:866 in forward, code: hidden_states = inputs_embeds + position_embeds.to(inputs_embeds.device)
        to: "f32[1, s70, 512]" = position_embeds.to(device(type='cuda'));  position_embeds = None
        hidden_states: "f32[1, s70, 512]" = inputs_embeds + to;  inputs_embeds = to = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_15: "i64[1, 1]" = l_position_ids_[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_15 - 1;  getitem_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s70]" = torch.diff(l_position_ids_, prepend = first_dummy_value, dim = -1);  l_position_ids_ = first_dummy_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s70]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s70]" = ne.cumsum(-1);  ne = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s70]" = torch.arange(s70, device = device(type='cuda'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s70]" = kv_arange;  kv_arange = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:386 in sdpa_mask_recent_torch, code: batch_arange = torch.arange(batch_size, device=cache_position.device)
        batch_arange: "i64[1]" = torch.arange(1, device = device(type='cuda'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:387 in sdpa_mask_recent_torch, code: head_arange = torch.arange(1, device=cache_position.device)
        head_arange: "i64[1]" = torch.arange(1, device = device(type='cuda'))
        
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
        to_1: "b8[]" = le.to(device(type='cuda'));  le = None
        result_1: "b8[]" = result.__and__(to_1);  result = to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:99 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2]);  child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3]);  packed_sequence_mask = child = child_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1);  index = index_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_2: "b8[]" = eq.to(device(type='cuda'));  eq = None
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
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:909 in forward, code: hidden_states = self.drop(hidden_states)
        hidden_states_1: "f32[1, s70, 512]" = torch.nn.functional.dropout(hidden_states, 0.1, False, False);  hidden_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_2: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_1, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_1: "f32[s70, 512]" = hidden_states_2.view(-1, 512);  hidden_states_2 = None
        x: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_, view_1, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = view_1 = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_11 = torch.Size([1, s70, 1536])
        x_1: "f32[1, s70, 1536]" = x.view(size_11);  x = size_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split = x_1.split(512, dim = 2);  x_1 = None
        query_states: "f32[1, s70, 512]" = split[0]
        key_states: "f32[1, s70, 512]" = split[1]
        value_states: "f32[1, s70, 512]" = split[2];  split = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_3: "f32[1, s70, 8, 64]" = key_states.view((1, s70, -1, 64));  key_states = None
        key_states_1: "f32[1, 8, s70, 64]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_4: "f32[1, s70, 8, 64]" = value_states.view((1, s70, -1, 64));  value_states = None
        value_states_1: "f32[1, 8, s70, 64]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_5: "f32[1, s70, 8, 64]" = query_states.view((1, s70, -1, 64));  query_states = None
        query_states_1: "f32[1, 8, s70, 64]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_1, key_states_1, value_states_1, attn_mask = attention_mask, dropout_p = 0.0, scale = None, is_causal = False);  query_states_1 = key_states_1 = value_states_1 = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_3: "f32[1, s70, 8, 64]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, s70, 8, 64]" = transpose_3.contiguous();  transpose_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape: "f32[1, s70, 512]" = attn_output_1.reshape(1, s70, -1);  attn_output_1 = None
        attn_output_2: "f32[1, s70, 512]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_6: "f32[s70, 512]" = attn_output_2.view(-1, 512);  attn_output_2 = None
        x_2: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_, view_6, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = view_6 = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_17 = torch.Size([1, s70, 512])
        x_3: "f32[1, s70, 512]" = x_2.view(size_17);  x_2 = size_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_3: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_3, 0.1, False, False);  x_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_3: "f32[1, s70, 512]" = attn_output_3 + hidden_states_1;  attn_output_3 = hidden_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_4: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_3, (512,), l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_8: "f32[s70, 512]" = hidden_states_4.view(-1, 512);  hidden_states_4 = None
        x_4: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_, view_8, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = view_8 = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_19 = torch.Size([1, s70, 2048])
        x_5: "f32[1, s70, 2048]" = x_4.view(size_19);  x_4 = size_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul: "f32[1, s70, 2048]" = 0.5 * x_5
        pow_1: "f32[1, s70, 2048]" = torch.pow(x_5, 3.0)
        mul_1: "f32[1, s70, 2048]" = 0.044715 * pow_1;  pow_1 = None
        add_3: "f32[1, s70, 2048]" = x_5 + mul_1;  x_5 = mul_1 = None
        mul_2: "f32[1, s70, 2048]" = 0.7978845608028654 * add_3;  add_3 = None
        tanh: "f32[1, s70, 2048]" = torch.tanh(mul_2);  mul_2 = None
        add_4: "f32[1, s70, 2048]" = 1.0 + tanh;  tanh = None
        hidden_states_5: "f32[1, s70, 2048]" = mul * add_4;  mul = add_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_10: "f32[s70, 2048]" = hidden_states_5.view(-1, 2048);  hidden_states_5 = None
        x_6: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_, view_10, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = view_10 = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_21 = torch.Size([1, s70, 512])
        x_7: "f32[1, s70, 512]" = x_6.view(size_21);  x_6 = size_21 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_6: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_7, 0.1, False, False);  x_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_7: "f32[1, s70, 512]" = hidden_states_3 + hidden_states_6;  hidden_states_3 = hidden_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_8: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_7, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_12: "f32[s70, 512]" = hidden_states_8.view(-1, 512);  hidden_states_8 = None
        x_8: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_, view_12, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = view_12 = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_23 = torch.Size([1, s70, 1536])
        x_9: "f32[1, s70, 1536]" = x_8.view(size_23);  x_8 = size_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_1 = x_9.split(512, dim = 2);  x_9 = None
        query_states_2: "f32[1, s70, 512]" = split_1[0]
        key_states_2: "f32[1, s70, 512]" = split_1[1]
        value_states_2: "f32[1, s70, 512]" = split_1[2];  split_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_14: "f32[1, s70, 8, 64]" = key_states_2.view((1, s70, -1, 64));  key_states_2 = None
        key_states_3: "f32[1, 8, s70, 64]" = view_14.transpose(1, 2);  view_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_15: "f32[1, s70, 8, 64]" = value_states_2.view((1, s70, -1, 64));  value_states_2 = None
        value_states_3: "f32[1, 8, s70, 64]" = view_15.transpose(1, 2);  view_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_16: "f32[1, s70, 8, 64]" = query_states_2.view((1, s70, -1, 64));  query_states_2 = None
        query_states_3: "f32[1, 8, s70, 64]" = view_16.transpose(1, 2);  view_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_3, key_states_3, value_states_3, attn_mask = attention_mask_1, dropout_p = 0.0, scale = None, is_causal = False);  query_states_3 = key_states_3 = value_states_3 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_7: "f32[1, s70, 8, 64]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, s70, 8, 64]" = transpose_7.contiguous();  transpose_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_1: "f32[1, s70, 512]" = attn_output_5.reshape(1, s70, -1);  attn_output_5 = None
        attn_output_6: "f32[1, s70, 512]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_17: "f32[s70, 512]" = attn_output_6.view(-1, 512);  attn_output_6 = None
        x_10: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_, view_17, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = view_17 = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_29 = torch.Size([1, s70, 512])
        x_11: "f32[1, s70, 512]" = x_10.view(size_29);  x_10 = size_29 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_7: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_11, 0.1, False, False);  x_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_9: "f32[1, s70, 512]" = attn_output_7 + hidden_states_7;  attn_output_7 = hidden_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_10: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_9, (512,), l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_19: "f32[s70, 512]" = hidden_states_10.view(-1, 512);  hidden_states_10 = None
        x_12: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_, view_19, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = view_19 = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_31 = torch.Size([1, s70, 2048])
        x_13: "f32[1, s70, 2048]" = x_12.view(size_31);  x_12 = size_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_4: "f32[1, s70, 2048]" = 0.5 * x_13
        pow_2: "f32[1, s70, 2048]" = torch.pow(x_13, 3.0)
        mul_5: "f32[1, s70, 2048]" = 0.044715 * pow_2;  pow_2 = None
        add_7: "f32[1, s70, 2048]" = x_13 + mul_5;  x_13 = mul_5 = None
        mul_6: "f32[1, s70, 2048]" = 0.7978845608028654 * add_7;  add_7 = None
        tanh_1: "f32[1, s70, 2048]" = torch.tanh(mul_6);  mul_6 = None
        add_8: "f32[1, s70, 2048]" = 1.0 + tanh_1;  tanh_1 = None
        hidden_states_11: "f32[1, s70, 2048]" = mul_4 * add_8;  mul_4 = add_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_21: "f32[s70, 2048]" = hidden_states_11.view(-1, 2048);  hidden_states_11 = None
        x_14: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_, view_21, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = view_21 = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_33 = torch.Size([1, s70, 512])
        x_15: "f32[1, s70, 512]" = x_14.view(size_33);  x_14 = size_33 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_12: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_15, 0.1, False, False);  x_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_13: "f32[1, s70, 512]" = hidden_states_9 + hidden_states_12;  hidden_states_9 = hidden_states_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_14: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_13, (512,), l_self_modules_h_modules_2_modules_ln_1_parameters_weight_, l_self_modules_h_modules_2_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_23: "f32[s70, 512]" = hidden_states_14.view(-1, 512);  hidden_states_14 = None
        x_16: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_, view_23, l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_bias_ = view_23 = l_self_modules_h_modules_2_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_35 = torch.Size([1, s70, 1536])
        x_17: "f32[1, s70, 1536]" = x_16.view(size_35);  x_16 = size_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_2 = x_17.split(512, dim = 2);  x_17 = None
        query_states_4: "f32[1, s70, 512]" = split_2[0]
        key_states_4: "f32[1, s70, 512]" = split_2[1]
        value_states_4: "f32[1, s70, 512]" = split_2[2];  split_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_25: "f32[1, s70, 8, 64]" = key_states_4.view((1, s70, -1, 64));  key_states_4 = None
        key_states_5: "f32[1, 8, s70, 64]" = view_25.transpose(1, 2);  view_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_26: "f32[1, s70, 8, 64]" = value_states_4.view((1, s70, -1, 64));  value_states_4 = None
        value_states_5: "f32[1, 8, s70, 64]" = view_26.transpose(1, 2);  view_26 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_27: "f32[1, s70, 8, 64]" = query_states_4.view((1, s70, -1, 64));  query_states_4 = None
        query_states_5: "f32[1, 8, s70, 64]" = view_27.transpose(1, 2);  view_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_2: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_8: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_5, key_states_5, value_states_5, attn_mask = attention_mask_2, dropout_p = 0.0, scale = None, is_causal = False);  query_states_5 = key_states_5 = value_states_5 = attention_mask_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_11: "f32[1, s70, 8, 64]" = attn_output_8.transpose(1, 2);  attn_output_8 = None
        attn_output_9: "f32[1, s70, 8, 64]" = transpose_11.contiguous();  transpose_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_2: "f32[1, s70, 512]" = attn_output_9.reshape(1, s70, -1);  attn_output_9 = None
        attn_output_10: "f32[1, s70, 512]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_28: "f32[s70, 512]" = attn_output_10.view(-1, 512);  attn_output_10 = None
        x_18: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_, view_28, l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_bias_ = view_28 = l_self_modules_h_modules_2_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_41 = torch.Size([1, s70, 512])
        x_19: "f32[1, s70, 512]" = x_18.view(size_41);  x_18 = size_41 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_11: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_19, 0.1, False, False);  x_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_15: "f32[1, s70, 512]" = attn_output_11 + hidden_states_13;  attn_output_11 = hidden_states_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_16: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_15, (512,), l_self_modules_h_modules_2_modules_ln_2_parameters_weight_, l_self_modules_h_modules_2_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_2_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_2_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_30: "f32[s70, 512]" = hidden_states_16.view(-1, 512);  hidden_states_16 = None
        x_20: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_, view_30, l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_bias_ = view_30 = l_self_modules_h_modules_2_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_43 = torch.Size([1, s70, 2048])
        x_21: "f32[1, s70, 2048]" = x_20.view(size_43);  x_20 = size_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_8: "f32[1, s70, 2048]" = 0.5 * x_21
        pow_3: "f32[1, s70, 2048]" = torch.pow(x_21, 3.0)
        mul_9: "f32[1, s70, 2048]" = 0.044715 * pow_3;  pow_3 = None
        add_11: "f32[1, s70, 2048]" = x_21 + mul_9;  x_21 = mul_9 = None
        mul_10: "f32[1, s70, 2048]" = 0.7978845608028654 * add_11;  add_11 = None
        tanh_2: "f32[1, s70, 2048]" = torch.tanh(mul_10);  mul_10 = None
        add_12: "f32[1, s70, 2048]" = 1.0 + tanh_2;  tanh_2 = None
        hidden_states_17: "f32[1, s70, 2048]" = mul_8 * add_12;  mul_8 = add_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_32: "f32[s70, 2048]" = hidden_states_17.view(-1, 2048);  hidden_states_17 = None
        x_22: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_, view_32, l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_bias_ = view_32 = l_self_modules_h_modules_2_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_45 = torch.Size([1, s70, 512])
        x_23: "f32[1, s70, 512]" = x_22.view(size_45);  x_22 = size_45 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_18: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_23, 0.1, False, False);  x_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_19: "f32[1, s70, 512]" = hidden_states_15 + hidden_states_18;  hidden_states_15 = hidden_states_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_20: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_19, (512,), l_self_modules_h_modules_3_modules_ln_1_parameters_weight_, l_self_modules_h_modules_3_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_34: "f32[s70, 512]" = hidden_states_20.view(-1, 512);  hidden_states_20 = None
        x_24: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_, view_34, l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_bias_ = view_34 = l_self_modules_h_modules_3_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_47 = torch.Size([1, s70, 1536])
        x_25: "f32[1, s70, 1536]" = x_24.view(size_47);  x_24 = size_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_3 = x_25.split(512, dim = 2);  x_25 = None
        query_states_6: "f32[1, s70, 512]" = split_3[0]
        key_states_6: "f32[1, s70, 512]" = split_3[1]
        value_states_6: "f32[1, s70, 512]" = split_3[2];  split_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_36: "f32[1, s70, 8, 64]" = key_states_6.view((1, s70, -1, 64));  key_states_6 = None
        key_states_7: "f32[1, 8, s70, 64]" = view_36.transpose(1, 2);  view_36 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_37: "f32[1, s70, 8, 64]" = value_states_6.view((1, s70, -1, 64));  value_states_6 = None
        value_states_7: "f32[1, 8, s70, 64]" = view_37.transpose(1, 2);  view_37 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_38: "f32[1, s70, 8, 64]" = query_states_6.view((1, s70, -1, 64));  query_states_6 = None
        query_states_7: "f32[1, 8, s70, 64]" = view_38.transpose(1, 2);  view_38 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_3: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_12: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_7, key_states_7, value_states_7, attn_mask = attention_mask_3, dropout_p = 0.0, scale = None, is_causal = False);  query_states_7 = key_states_7 = value_states_7 = attention_mask_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_15: "f32[1, s70, 8, 64]" = attn_output_12.transpose(1, 2);  attn_output_12 = None
        attn_output_13: "f32[1, s70, 8, 64]" = transpose_15.contiguous();  transpose_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_3: "f32[1, s70, 512]" = attn_output_13.reshape(1, s70, -1);  attn_output_13 = None
        attn_output_14: "f32[1, s70, 512]" = reshape_3.contiguous();  reshape_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_39: "f32[s70, 512]" = attn_output_14.view(-1, 512);  attn_output_14 = None
        x_26: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_, view_39, l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_bias_ = view_39 = l_self_modules_h_modules_3_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_53 = torch.Size([1, s70, 512])
        x_27: "f32[1, s70, 512]" = x_26.view(size_53);  x_26 = size_53 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_15: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_27, 0.1, False, False);  x_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_21: "f32[1, s70, 512]" = attn_output_15 + hidden_states_19;  attn_output_15 = hidden_states_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_22: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_21, (512,), l_self_modules_h_modules_3_modules_ln_2_parameters_weight_, l_self_modules_h_modules_3_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_3_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_3_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_41: "f32[s70, 512]" = hidden_states_22.view(-1, 512);  hidden_states_22 = None
        x_28: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_, view_41, l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_bias_ = view_41 = l_self_modules_h_modules_3_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_55 = torch.Size([1, s70, 2048])
        x_29: "f32[1, s70, 2048]" = x_28.view(size_55);  x_28 = size_55 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_12: "f32[1, s70, 2048]" = 0.5 * x_29
        pow_4: "f32[1, s70, 2048]" = torch.pow(x_29, 3.0)
        mul_13: "f32[1, s70, 2048]" = 0.044715 * pow_4;  pow_4 = None
        add_15: "f32[1, s70, 2048]" = x_29 + mul_13;  x_29 = mul_13 = None
        mul_14: "f32[1, s70, 2048]" = 0.7978845608028654 * add_15;  add_15 = None
        tanh_3: "f32[1, s70, 2048]" = torch.tanh(mul_14);  mul_14 = None
        add_16: "f32[1, s70, 2048]" = 1.0 + tanh_3;  tanh_3 = None
        hidden_states_23: "f32[1, s70, 2048]" = mul_12 * add_16;  mul_12 = add_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_43: "f32[s70, 2048]" = hidden_states_23.view(-1, 2048);  hidden_states_23 = None
        x_30: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_, view_43, l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_bias_ = view_43 = l_self_modules_h_modules_3_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_57 = torch.Size([1, s70, 512])
        x_31: "f32[1, s70, 512]" = x_30.view(size_57);  x_30 = size_57 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_24: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_31, 0.1, False, False);  x_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_25: "f32[1, s70, 512]" = hidden_states_21 + hidden_states_24;  hidden_states_21 = hidden_states_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_26: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_25, (512,), l_self_modules_h_modules_4_modules_ln_1_parameters_weight_, l_self_modules_h_modules_4_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_45: "f32[s70, 512]" = hidden_states_26.view(-1, 512);  hidden_states_26 = None
        x_32: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_, view_45, l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_bias_ = view_45 = l_self_modules_h_modules_4_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_59 = torch.Size([1, s70, 1536])
        x_33: "f32[1, s70, 1536]" = x_32.view(size_59);  x_32 = size_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_4 = x_33.split(512, dim = 2);  x_33 = None
        query_states_8: "f32[1, s70, 512]" = split_4[0]
        key_states_8: "f32[1, s70, 512]" = split_4[1]
        value_states_8: "f32[1, s70, 512]" = split_4[2];  split_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_47: "f32[1, s70, 8, 64]" = key_states_8.view((1, s70, -1, 64));  key_states_8 = None
        key_states_9: "f32[1, 8, s70, 64]" = view_47.transpose(1, 2);  view_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_48: "f32[1, s70, 8, 64]" = value_states_8.view((1, s70, -1, 64));  value_states_8 = None
        value_states_9: "f32[1, 8, s70, 64]" = view_48.transpose(1, 2);  view_48 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_49: "f32[1, s70, 8, 64]" = query_states_8.view((1, s70, -1, 64));  query_states_8 = None
        query_states_9: "f32[1, 8, s70, 64]" = view_49.transpose(1, 2);  view_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_4: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_16: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_9, key_states_9, value_states_9, attn_mask = attention_mask_4, dropout_p = 0.0, scale = None, is_causal = False);  query_states_9 = key_states_9 = value_states_9 = attention_mask_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_19: "f32[1, s70, 8, 64]" = attn_output_16.transpose(1, 2);  attn_output_16 = None
        attn_output_17: "f32[1, s70, 8, 64]" = transpose_19.contiguous();  transpose_19 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_4: "f32[1, s70, 512]" = attn_output_17.reshape(1, s70, -1);  attn_output_17 = None
        attn_output_18: "f32[1, s70, 512]" = reshape_4.contiguous();  reshape_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_50: "f32[s70, 512]" = attn_output_18.view(-1, 512);  attn_output_18 = None
        x_34: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_, view_50, l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_bias_ = view_50 = l_self_modules_h_modules_4_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_65 = torch.Size([1, s70, 512])
        x_35: "f32[1, s70, 512]" = x_34.view(size_65);  x_34 = size_65 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_19: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_35, 0.1, False, False);  x_35 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_27: "f32[1, s70, 512]" = attn_output_19 + hidden_states_25;  attn_output_19 = hidden_states_25 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_28: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_27, (512,), l_self_modules_h_modules_4_modules_ln_2_parameters_weight_, l_self_modules_h_modules_4_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_4_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_4_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_52: "f32[s70, 512]" = hidden_states_28.view(-1, 512);  hidden_states_28 = None
        x_36: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_, view_52, l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_bias_ = view_52 = l_self_modules_h_modules_4_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_67 = torch.Size([1, s70, 2048])
        x_37: "f32[1, s70, 2048]" = x_36.view(size_67);  x_36 = size_67 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_16: "f32[1, s70, 2048]" = 0.5 * x_37
        pow_5: "f32[1, s70, 2048]" = torch.pow(x_37, 3.0)
        mul_17: "f32[1, s70, 2048]" = 0.044715 * pow_5;  pow_5 = None
        add_19: "f32[1, s70, 2048]" = x_37 + mul_17;  x_37 = mul_17 = None
        mul_18: "f32[1, s70, 2048]" = 0.7978845608028654 * add_19;  add_19 = None
        tanh_4: "f32[1, s70, 2048]" = torch.tanh(mul_18);  mul_18 = None
        add_20: "f32[1, s70, 2048]" = 1.0 + tanh_4;  tanh_4 = None
        hidden_states_29: "f32[1, s70, 2048]" = mul_16 * add_20;  mul_16 = add_20 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_54: "f32[s70, 2048]" = hidden_states_29.view(-1, 2048);  hidden_states_29 = None
        x_38: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_, view_54, l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_bias_ = view_54 = l_self_modules_h_modules_4_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_69 = torch.Size([1, s70, 512])
        x_39: "f32[1, s70, 512]" = x_38.view(size_69);  x_38 = size_69 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_30: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_39, 0.1, False, False);  x_39 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_31: "f32[1, s70, 512]" = hidden_states_27 + hidden_states_30;  hidden_states_27 = hidden_states_30 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:412 in forward, code: hidden_states = self.ln_1(hidden_states)
        hidden_states_32: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_31, (512,), l_self_modules_h_modules_5_modules_ln_1_parameters_weight_, l_self_modules_h_modules_5_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_56: "f32[s70, 512]" = hidden_states_32.view(-1, 512);  hidden_states_32 = None
        x_40: "f32[s70, 1536]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_, view_56, l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_bias_ = view_56 = l_self_modules_h_modules_5_modules_attn_modules_c_attn_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_71 = torch.Size([1, s70, 1536])
        x_41: "f32[1, s70, 1536]" = x_40.view(size_71);  x_40 = size_71 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:313 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_5 = x_41.split(512, dim = 2);  x_41 = None
        query_states_10: "f32[1, s70, 512]" = split_5[0]
        key_states_10: "f32[1, s70, 512]" = split_5[1]
        value_states_10: "f32[1, s70, 512]" = split_5[2];  split_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:315 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_58: "f32[1, s70, 8, 64]" = key_states_10.view((1, s70, -1, 64));  key_states_10 = None
        key_states_11: "f32[1, 8, s70, 64]" = view_58.transpose(1, 2);  view_58 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:316 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_59: "f32[1, s70, 8, 64]" = value_states_10.view((1, s70, -1, 64));  value_states_10 = None
        value_states_11: "f32[1, 8, s70, 64]" = view_59.transpose(1, 2);  view_59 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:319 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_60: "f32[1, s70, 8, 64]" = query_states_10.view((1, s70, -1, 64));  query_states_10 = None
        query_states_11: "f32[1, 8, s70, 64]" = view_60.transpose(1, 2);  view_60 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_5: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_20: "f32[1, 8, s70, 64]" = torch._C._nn.scaled_dot_product_attention(query_states_11, key_states_11, value_states_11, attn_mask = attention_mask_5, dropout_p = 0.0, scale = None, is_causal = False);  query_states_11 = key_states_11 = value_states_11 = attention_mask_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_23: "f32[1, s70, 8, 64]" = attn_output_20.transpose(1, 2);  attn_output_20 = None
        attn_output_21: "f32[1, s70, 8, 64]" = transpose_23.contiguous();  transpose_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:357 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        reshape_5: "f32[1, s70, 512]" = attn_output_21.reshape(1, s70, -1);  attn_output_21 = None
        attn_output_22: "f32[1, s70, 512]" = reshape_5.contiguous();  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_61: "f32[s70, 512]" = attn_output_22.view(-1, 512);  attn_output_22 = None
        x_42: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_, view_61, l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_bias_ = view_61 = l_self_modules_h_modules_5_modules_attn_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_77 = torch.Size([1, s70, 512])
        x_43: "f32[1, s70, 512]" = x_42.view(size_77);  x_42 = size_77 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:359 in forward, code: attn_output = self.resid_dropout(attn_output)
        attn_output_23: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_43, 0.1, False, False);  x_43 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:424 in forward, code: hidden_states = attn_output + residual
        hidden_states_33: "f32[1, s70, 512]" = attn_output_23 + hidden_states_31;  attn_output_23 = hidden_states_31 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:448 in forward, code: hidden_states = self.ln_2(hidden_states)
        hidden_states_34: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_33, (512,), l_self_modules_h_modules_5_modules_ln_2_parameters_weight_, l_self_modules_h_modules_5_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_5_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_5_modules_ln_2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_63: "f32[s70, 512]" = hidden_states_34.view(-1, 512);  hidden_states_34 = None
        x_44: "f32[s70, 2048]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_, view_63, l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_bias_ = view_63 = l_self_modules_h_modules_5_modules_mlp_modules_c_fc_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_79 = torch.Size([1, s70, 2048])
        x_45: "f32[1, s70, 2048]" = x_44.view(size_79);  x_44 = size_79 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_20: "f32[1, s70, 2048]" = 0.5 * x_45
        pow_6: "f32[1, s70, 2048]" = torch.pow(x_45, 3.0)
        mul_21: "f32[1, s70, 2048]" = 0.044715 * pow_6;  pow_6 = None
        add_23: "f32[1, s70, 2048]" = x_45 + mul_21;  x_45 = mul_21 = None
        mul_22: "f32[1, s70, 2048]" = 0.7978845608028654 * add_23;  add_23 = None
        tanh_5: "f32[1, s70, 2048]" = torch.tanh(mul_22);  mul_22 = None
        add_24: "f32[1, s70, 2048]" = 1.0 + tanh_5;  tanh_5 = None
        hidden_states_35: "f32[1, s70, 2048]" = mul_20 * add_24;  mul_20 = add_24 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:122 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_65: "f32[s70, 2048]" = hidden_states_35.view(-1, 2048);  hidden_states_35 = None
        x_46: "f32[s70, 512]" = torch.addmm(l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_, view_65, l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_);  l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_bias_ = view_65 = l_self_modules_h_modules_5_modules_mlp_modules_c_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/pytorch_utils.py:123 in forward, code: x = x.view(size_out)
        size_81 = torch.Size([1, s70, 512])
        x_47: "f32[1, s70, 512]" = x_46.view(size_81);  x_46 = size_81 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:377 in forward, code: hidden_states = self.dropout(hidden_states)
        hidden_states_36: "f32[1, s70, 512]" = torch.nn.functional.dropout(x_47, 0.1, False, False);  x_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:451 in forward, code: hidden_states = residual + feed_forward_hidden_states
        hidden_states_37: "f32[1, s70, 512]" = hidden_states_33 + hidden_states_36;  hidden_states_33 = hidden_states_36 = None
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:951 in forward, code: hidden_states = self.ln_f(hidden_states)
        hidden_states_74: "f32[1, s70, 512]" = torch.nn.functional.layer_norm(hidden_states_37, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  hidden_states_37 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gpt2/modeling_gpt2.py:953 in forward, code: hidden_states = hidden_states.view(output_shape)
        size_154 = torch.Size([-1, s70, 512]);  s70 = None
        hidden_states_75: "f32[1, s70, 512]" = hidden_states_74.view(size_154);  hidden_states_74 = size_154 = None
        return (hidden_states_75,)
        
