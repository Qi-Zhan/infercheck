class GraphModule(torch.nn.Module):
    def forward(self, L_pixel_values_: "f32[1, 3, 28, 28]", L_self_modules_patch_embedding_modules_linear_parameters_weight_: "f32[32, 588]", L_self_parameters_class_embedding_: "f32[32]", L_self_parameters_positional_embedding_vlm_: "f32[5, 32]", L_self_modules_layernorm_pre_parameters_weight_: "f32[32]", L_self_modules_layernorm_pre_parameters_bias_: "f32[32]", L_self_modules_rotary_embedding_freqs_ci: "c64[5, 1, 4]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_: "f32[32, 128]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_: "f32[32, 128]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_: "f32[32]", L_self_modules_layernorm_post_parameters_weight_: "f32[32]", L_self_modules_layernorm_post_parameters_bias_: "f32[32]", L_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_: "f32[64, 128]", L_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_: "f32[64, 64]"):
        l_pixel_values_ = L_pixel_values_
        l_self_modules_patch_embedding_modules_linear_parameters_weight_ = L_self_modules_patch_embedding_modules_linear_parameters_weight_
        l_self_parameters_class_embedding_ = L_self_parameters_class_embedding_
        l_self_parameters_positional_embedding_vlm_ = L_self_parameters_positional_embedding_vlm_
        l_self_modules_layernorm_pre_parameters_weight_ = L_self_modules_layernorm_pre_parameters_weight_
        l_self_modules_layernorm_pre_parameters_bias_ = L_self_modules_layernorm_pre_parameters_bias_
        l_self_modules_rotary_embedding_freqs_ci = L_self_modules_rotary_embedding_freqs_ci
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_layernorm_post_parameters_weight_ = L_self_modules_layernorm_post_parameters_weight_
        l_self_modules_layernorm_post_parameters_bias_ = L_self_modules_layernorm_post_parameters_bias_
        l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:976 in forward, code: hidden_states = self.unfold(hidden_states)
        hidden_states: "f32[1, 588, 4]" = torch.nn.functional.unfold(l_pixel_values_, (14, 14), 1, 0, 14);  l_pixel_values_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:977 in forward, code: hidden_states = hidden_states.permute(0, 2, 1)
        hidden_states_1: "f32[1, 4, 588]" = hidden_states.permute(0, 2, 1);  hidden_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:978 in forward, code: hidden_states = self.linear(hidden_states)
        hidden_states_2: "f32[1, 4, 32]" = torch._C._nn.linear(hidden_states_1, l_self_modules_patch_embedding_modules_linear_parameters_weight_, None);  hidden_states_1 = l_self_modules_patch_embedding_modules_linear_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1085 in forward, code: hidden_state = hidden_state.reshape(
        hidden_state: "f32[1, 4, 32]" = hidden_states_2.reshape(1, 4, 32);  hidden_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1088 in forward, code: class_embedding = self.class_embedding.expand(hidden_state.shape[0], 1, hidden_state.shape[-1])
        class_embedding: "f32[1, 1, 32]" = l_self_parameters_class_embedding_.expand(1, 1, 32);  l_self_parameters_class_embedding_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1089 in forward, code: hidden_state = torch.cat([hidden_state, class_embedding], dim=1)
        hidden_state_1: "f32[1, 5, 32]" = torch.cat([hidden_state, class_embedding], dim = 1);  hidden_state = class_embedding = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1093 in forward, code: hidden_state = hidden_state.reshape(
        hidden_state_2: "f32[1, 1, 5, 32]" = hidden_state_1.reshape(1, 1, 5, 32);  hidden_state_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1096 in forward, code: positional_embedding = self.positional_embedding_vlm.to(dtype=hidden_state.dtype, device=hidden_state.device)
        positional_embedding: "f32[5, 32]" = l_self_parameters_positional_embedding_vlm_.to(dtype = torch.float32, device = device(type='cpu'));  l_self_parameters_positional_embedding_vlm_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1097 in forward, code: hidden_state = hidden_state + positional_embedding
        hidden_state_3: "f32[1, 1, 5, 32]" = hidden_state_2 + positional_embedding;  hidden_state_2 = positional_embedding = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1099 in forward, code: hidden_state = self.layernorm_pre(hidden_state)
        hidden_state_4: "f32[1, 1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_3, (32,), l_self_modules_layernorm_pre_parameters_weight_, l_self_modules_layernorm_pre_parameters_bias_, 1e-05);  hidden_state_3 = l_self_modules_layernorm_pre_parameters_weight_ = l_self_modules_layernorm_pre_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1101 in forward, code: hidden_state = hidden_state.view(batch_size_times_num_tiles, -1, hidden_dim)
        hidden_state_5: "f32[1, 5, 32]" = hidden_state_4.view(1, -1, 32);  hidden_state_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1001 in forward, code: return self.freqs_ci.to(hidden_states.device)
        freqs_ci: "c64[5, 1, 4]" = l_self_modules_rotary_embedding_freqs_ci.to(device(type='cpu'));  l_self_modules_rotary_embedding_freqs_ci = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:857 in forward, code: hidden_state = self.input_layernorm(hidden_state)
        hidden_state_6: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_5, (32,), l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:789 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_1: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_6, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = None
        query_states: "f32[1, 5, 4, 8]" = linear_1.view((1, 5, -1, 8));  linear_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:790 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_2: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_6, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = None
        key_states: "f32[1, 5, 4, 8]" = linear_2.view((1, 5, -1, 8));  linear_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:791 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_3: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_6, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_);  hidden_state_6 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = None
        value_states: "f32[1, 5, 4, 8]" = linear_3.view((1, 5, -1, 8));  linear_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:753 in vision_apply_rotary_emb, code: query_ = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
        float_1: "f32[1, 5, 4, 8]" = query_states.float()
        reshape_2: "f32[1, 5, 4, 4, 2]" = float_1.reshape(1, 5, 4, -1, 2);  float_1 = None
        query_: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_2);  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:754 in vision_apply_rotary_emb, code: key_ = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
        float_2: "f32[1, 5, 4, 8]" = key_states.float()
        reshape_3: "f32[1, 5, 4, 4, 2]" = float_2.reshape(1, 5, 4, -1, 2);  float_2 = None
        key_: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_3);  reshape_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:745 in reshape_for_broadcast, code: return freqs_ci.view(*shape)
        freqs_ci_1: "c64[1, 5, 1, 4]" = freqs_ci.view(1, 5, 1, 4)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:756 in vision_apply_rotary_emb, code: freqs_ci = freqs_ci.to(query_.device)
        freqs_ci_2: "c64[1, 5, 1, 4]" = freqs_ci_1.to(device(type='cpu'));  freqs_ci_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:757 in vision_apply_rotary_emb, code: query_out = torch.view_as_real(query_ * freqs_ci).flatten(3)
        mul: "c64[1, 5, 4, 4]" = query_ * freqs_ci_2;  query_ = None
        view_as_real: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul);  mul = None
        query_out: "f32[1, 5, 4, 8]" = view_as_real.flatten(3);  view_as_real = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:758 in vision_apply_rotary_emb, code: key_out = torch.view_as_real(key_ * freqs_ci).flatten(3)
        mul_1: "c64[1, 5, 4, 4]" = key_ * freqs_ci_2;  key_ = freqs_ci_2 = None
        view_as_real_1: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_1);  mul_1 = None
        key_out: "f32[1, 5, 4, 8]" = view_as_real_1.flatten(3);  view_as_real_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:759 in vision_apply_rotary_emb, code: return query_out.type_as(query), key_out.type_as(key)  # but this drops to 8e-3
        query_states_1: "f32[1, 5, 4, 8]" = query_out.type_as(query_states);  query_out = query_states = None
        key_states_1: "f32[1, 5, 4, 8]" = key_out.type_as(key_states);  key_out = key_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:795 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_2: "f32[1, 4, 5, 8]" = query_states_1.transpose(1, 2);  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:796 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_2: "f32[1, 4, 5, 8]" = key_states_1.transpose(1, 2);  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:797 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_1: "f32[1, 4, 5, 8]" = value_states.transpose(1, 2);  value_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(query_states_2, key_states_2, value_states_1, attn_mask = None, dropout_p = 0.0, scale = None, is_causal = False, enable_gqa = True);  query_states_2 = key_states_2 = value_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_3: "f32[1, 5, 4, 8]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, 5, 4, 8]" = transpose_3.contiguous();  transpose_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:816 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_4: "f32[1, 5, 32]" = attn_output_1.reshape(1, 5, -1);  attn_output_1 = None
        attn_output_2: "f32[1, 5, 32]" = reshape_4.contiguous();  reshape_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:817 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_2, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_);  attn_output_2 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_ = None
        first_attn_output: "f32[1, 5, 32]" = attn_output_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:864 in forward, code: hidden_state = residual + hidden_state
        hidden_state_7: "f32[1, 5, 32]" = hidden_state_5 + attn_output_3;  hidden_state_5 = attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:868 in forward, code: hidden_state = self.post_attention_layernorm(hidden_state)
        hidden_state_8: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_7, (32,), l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:830 in forward, code: hidden_states = self.fc1(hidden_states)
        hidden_states_3: "f32[1, 5, 128]" = torch._C._nn.linear(hidden_state_8, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_);  hidden_state_8 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:831 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_4: "f32[1, 5, 128]" = torch._C._nn.gelu(hidden_states_3, approximate = 'none');  hidden_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:832 in forward, code: hidden_states = self.fc2(hidden_states)
        hidden_states_5: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_4, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_4 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:870 in forward, code: hidden_state = residual + hidden_state
        hidden_state_9: "f32[1, 5, 32]" = hidden_state_7 + hidden_states_5;  hidden_state_7 = hidden_states_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:857 in forward, code: hidden_state = self.input_layernorm(hidden_state)
        hidden_state_10: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_9, (32,), l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:789 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_7: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_10, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_ = None
        query_states_3: "f32[1, 5, 4, 8]" = linear_7.view((1, 5, -1, 8));  linear_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:790 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_8: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_10, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_ = None
        key_states_3: "f32[1, 5, 4, 8]" = linear_8.view((1, 5, -1, 8));  linear_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:791 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_9: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_state_10, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_);  hidden_state_10 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_ = None
        value_states_2: "f32[1, 5, 4, 8]" = linear_9.view((1, 5, -1, 8));  linear_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:753 in vision_apply_rotary_emb, code: query_ = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
        float_3: "f32[1, 5, 4, 8]" = query_states_3.float()
        reshape_5: "f32[1, 5, 4, 4, 2]" = float_3.reshape(1, 5, 4, -1, 2);  float_3 = None
        query__1: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_5);  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:754 in vision_apply_rotary_emb, code: key_ = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
        float_4: "f32[1, 5, 4, 8]" = key_states_3.float()
        reshape_6: "f32[1, 5, 4, 4, 2]" = float_4.reshape(1, 5, 4, -1, 2);  float_4 = None
        key__1: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_6);  reshape_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:745 in reshape_for_broadcast, code: return freqs_ci.view(*shape)
        freqs_ci_3: "c64[1, 5, 1, 4]" = freqs_ci.view(1, 5, 1, 4);  freqs_ci = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:756 in vision_apply_rotary_emb, code: freqs_ci = freqs_ci.to(query_.device)
        freqs_ci_4: "c64[1, 5, 1, 4]" = freqs_ci_3.to(device(type='cpu'));  freqs_ci_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:757 in vision_apply_rotary_emb, code: query_out = torch.view_as_real(query_ * freqs_ci).flatten(3)
        mul_2: "c64[1, 5, 4, 4]" = query__1 * freqs_ci_4;  query__1 = None
        view_as_real_2: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_2);  mul_2 = None
        query_out_1: "f32[1, 5, 4, 8]" = view_as_real_2.flatten(3);  view_as_real_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:758 in vision_apply_rotary_emb, code: key_out = torch.view_as_real(key_ * freqs_ci).flatten(3)
        mul_3: "c64[1, 5, 4, 4]" = key__1 * freqs_ci_4;  key__1 = freqs_ci_4 = None
        view_as_real_3: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_3);  mul_3 = None
        key_out_1: "f32[1, 5, 4, 8]" = view_as_real_3.flatten(3);  view_as_real_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:759 in vision_apply_rotary_emb, code: return query_out.type_as(query), key_out.type_as(key)  # but this drops to 8e-3
        query_states_4: "f32[1, 5, 4, 8]" = query_out_1.type_as(query_states_3);  query_out_1 = query_states_3 = None
        key_states_4: "f32[1, 5, 4, 8]" = key_out_1.type_as(key_states_3);  key_out_1 = key_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:795 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_5: "f32[1, 4, 5, 8]" = query_states_4.transpose(1, 2);  query_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:796 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_5: "f32[1, 4, 5, 8]" = key_states_4.transpose(1, 2);  key_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:797 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_3: "f32[1, 4, 5, 8]" = value_states_2.transpose(1, 2);  value_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(query_states_5, key_states_5, value_states_3, attn_mask = None, dropout_p = 0.0, scale = None, is_causal = False, enable_gqa = True);  query_states_5 = key_states_5 = value_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_7: "f32[1, 5, 4, 8]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, 5, 4, 8]" = transpose_7.contiguous();  transpose_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:816 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_7: "f32[1, 5, 32]" = attn_output_5.reshape(1, 5, -1);  attn_output_5 = None
        attn_output_6: "f32[1, 5, 32]" = reshape_7.contiguous();  reshape_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:817 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_6, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_);  attn_output_6 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:864 in forward, code: hidden_state = residual + hidden_state
        hidden_state_11: "f32[1, 5, 32]" = hidden_state_9 + attn_output_7;  hidden_state_9 = attn_output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:868 in forward, code: hidden_state = self.post_attention_layernorm(hidden_state)
        hidden_state_12: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_11, (32,), l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:830 in forward, code: hidden_states = self.fc1(hidden_states)
        hidden_states_6: "f32[1, 5, 128]" = torch._C._nn.linear(hidden_state_12, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_);  hidden_state_12 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:831 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_7: "f32[1, 5, 128]" = torch._C._nn.gelu(hidden_states_6, approximate = 'none');  hidden_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:832 in forward, code: hidden_states = self.fc2(hidden_states)
        hidden_states_8: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_7, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_7 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:870 in forward, code: hidden_state = residual + hidden_state
        hidden_state_13: "f32[1, 5, 32]" = hidden_state_11 + hidden_states_8;  hidden_state_11 = hidden_states_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1114 in forward, code: hidden_state = self.layernorm_post(hidden_state)
        hidden_state_14: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_13, (32,), l_self_modules_layernorm_post_parameters_weight_, l_self_modules_layernorm_post_parameters_bias_, 1e-05);  hidden_state_13 = l_self_modules_layernorm_post_parameters_weight_ = l_self_modules_layernorm_post_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:1116 in forward, code: hidden_state = hidden_state[:, :-1, :]
        hidden_state_15: "f32[1, 4, 32]" = hidden_state_14[(slice(None, None, None), slice(None, -1, None), slice(None, None, None))];  hidden_state_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:713 in pixel_shuffle, code: input_tensor = input_tensor.view(batch_size, patch_size, patch_size, -1)
        input_tensor: "f32[1, 2, 2, 32]" = hidden_state_15.view(1, 2, 2, -1);  hidden_state_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:716 in pixel_shuffle, code: reshaped_tensor = input_tensor.view(batch_size, height, int(width * shuffle_ratio), int(channels / shuffle_ratio))
        reshaped_tensor: "f32[1, 2, 1, 64]" = input_tensor.view(1, 2, 1, 64);  input_tensor = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:717 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.permute(0, 2, 1, 3).contiguous()
        permute_1: "f32[1, 1, 2, 64]" = reshaped_tensor.permute(0, 2, 1, 3);  reshaped_tensor = None
        reshaped_tensor_1: "f32[1, 1, 2, 64]" = permute_1.contiguous();  permute_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:719 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.view(
        reshaped_tensor_2: "f32[1, 1, 1, 128]" = reshaped_tensor_1.view(1, 1, 1, 128);  reshaped_tensor_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:722 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.permute(0, 2, 1, 3).contiguous()
        permute_2: "f32[1, 1, 1, 128]" = reshaped_tensor_2.permute(0, 2, 1, 3);  reshaped_tensor_2 = None
        reshaped_tensor_3: "f32[1, 1, 1, 128]" = permute_2.contiguous();  permute_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:724 in pixel_shuffle, code: output_tensor = reshaped_tensor.view(batch_size, -1, reshaped_tensor.shape[-1])
        output_tensor: "f32[1, 1, 128]" = reshaped_tensor_3.view(1, -1, 128);  reshaped_tensor_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:688 in forward, code: hidden_states = self.fc1(hidden_states)
        hidden_states_9: "f32[1, 1, 64]" = torch._C._nn.linear(output_tensor, l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_, None);  output_tensor = l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:689 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_10: "f32[1, 1, 64]" = torch._C._nn.gelu(hidden_states_9, approximate = 'none');  hidden_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:690 in forward, code: hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states_11: "f32[1, 1, 64]" = torch.nn.functional.dropout(hidden_states_10, p = 0.0, training = False);  hidden_states_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/llama4/modeling_llama4.py:691 in forward, code: return self.activation_fn(self.fc2(hidden_states))
        linear_14: "f32[1, 1, 64]" = torch._C._nn.linear(hidden_states_11, l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_, None);  hidden_states_11 = l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_ = None
        hidden_state_16: "f32[1, 1, 64]" = torch._C._nn.gelu(linear_14, approximate = 'none');  linear_14 = None
        return (first_attn_output,)
        
