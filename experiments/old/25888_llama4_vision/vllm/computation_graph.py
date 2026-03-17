class GraphModule(torch.nn.Module):
    def forward(self, L_images_flattened_: "f32[1, 3, 28, 28]", L_self_modules_patch_embedding_modules_linear_parameters_weight_: "f32[32, 588]", L_self_parameters_class_embedding_: "f32[32]", L_self_parameters_positional_embedding_vlm_: "f32[5, 32]", L_self_modules_layernorm_pre_parameters_weight_: "f32[32]", L_self_modules_layernorm_pre_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "f32[96]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f32[96, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "f32[5, 1, 4]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_: "f32[32, 128]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "f32[96]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "f32[96, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_: "f32[32, 128]", L_self_modules_layernorm_post_parameters_weight_: "f32[32]", L_self_modules_layernorm_post_parameters_bias_: "f32[32]", L_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_: "f32[64, 128]", L_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_: "f32[64, 64]"):
        l_images_flattened_ = L_images_flattened_
        l_self_modules_patch_embedding_modules_linear_parameters_weight_ = L_self_modules_patch_embedding_modules_linear_parameters_weight_
        l_self_parameters_class_embedding_ = L_self_parameters_class_embedding_
        l_self_parameters_positional_embedding_vlm_ = L_self_parameters_positional_embedding_vlm_
        l_self_modules_layernorm_pre_parameters_weight_ = L_self_modules_layernorm_pre_parameters_weight_
        l_self_modules_layernorm_pre_parameters_bias_ = L_self_modules_layernorm_pre_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_layernorm_post_parameters_weight_ = L_self_modules_layernorm_post_parameters_weight_
        l_self_modules_layernorm_post_parameters_bias_ = L_self_modules_layernorm_post_parameters_bias_
        l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:453 in forward, code: hidden_states = self.unfold(hidden_states)
        hidden_states: "f32[1, 588, 4]" = torch.nn.functional.unfold(l_images_flattened_, (14, 14), 1, 0, 14);  l_images_flattened_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:454 in forward, code: hidden_states = hidden_states.permute(0, 2, 1)
        hidden_states_1: "f32[1, 4, 588]" = hidden_states.permute(0, 2, 1);  hidden_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel: "f32[1, 4, 32]" = torch._C._nn.linear(hidden_states_1, l_self_modules_patch_embedding_modules_linear_parameters_weight_, None);  hidden_states_1 = l_self_modules_patch_embedding_modules_linear_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:516 in forward, code: class_embedding = self.class_embedding.expand(
        class_embedding: "f32[1, 1, 32]" = l_self_parameters_class_embedding_.expand(1, 1, 32);  l_self_parameters_class_embedding_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:519 in forward, code: hidden_state = torch.cat([hidden_state, class_embedding], dim=1)
        hidden_state: "f32[1, 5, 32]" = torch.cat([output_parallel, class_embedding], dim = 1);  output_parallel = class_embedding = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:523 in forward, code: hidden_state = hidden_state.reshape(
        hidden_state_1: "f32[1, 1, 5, 32]" = hidden_state.reshape(1, 1, 5, 32);  hidden_state = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:529 in forward, code: positional_embedding = self.positional_embedding_vlm.to(
        positional_embedding: "f32[5, 32]" = l_self_parameters_positional_embedding_vlm_.to(dtype = torch.float32, device = device(type='cpu'));  l_self_parameters_positional_embedding_vlm_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:532 in forward, code: hidden_state = hidden_state + positional_embedding
        hidden_state_2: "f32[1, 1, 5, 32]" = hidden_state_1 + positional_embedding;  hidden_state_1 = positional_embedding = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:533 in forward, code: hidden_state = self.layernorm_pre(hidden_state)
        hidden_state_3: "f32[1, 1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_2, (32,), l_self_modules_layernorm_pre_parameters_weight_, l_self_modules_layernorm_pre_parameters_bias_, 1e-05);  hidden_state_2 = l_self_modules_layernorm_pre_parameters_weight_ = l_self_modules_layernorm_pre_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:534 in forward, code: hidden_state = hidden_state.view(num_tiles, -1, hidden_dim)
        hidden_state_4: "f32[1, 5, 32]" = hidden_state_3.view(1, -1, 32);  hidden_state_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:372 in forward, code: hidden_state = self.input_layernorm(hidden_state)
        hidden_state_5: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_4, (32,), l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output: "f32[1, 5, 96]" = torch._C._nn.linear(hidden_state_5, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_);  hidden_state_5 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:317 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        split = output.split([32, 32, 32], dim = -1);  output = None
        q: "f32[1, 5, 32]" = split[0]
        k: "f32[1, 5, 32]" = split[1]
        v: "f32[1, 5, 32]" = split[2];  split = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:319 in forward, code: q = q.view(q.shape[0], q.shape[1], self.num_local_heads, self.head_dim)
        q_1: "f32[1, 5, 4, 8]" = q.view(1, 5, 4, 8);  q = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:320 in forward, code: k = k.view(k.shape[0], k.shape[1], self.num_local_heads, self.head_dim)
        k_1: "f32[1, 5, 4, 8]" = k.view(1, 5, 4, 8);  k = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:63 in forward_native, code: self.cos_sin_cache: torch.Tensor = self.cos_sin_cache.to(query.device)
        to_1: "f32[5, 1, 4]" = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.to(device(type='cpu'));  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:64 in forward_native, code: query_ = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
        float_1: "f32[1, 5, 4, 8]" = q_1.float()
        reshape_1: "f32[1, 5, 4, 4, 2]" = float_1.reshape(1, 5, 4, -1, 2);  float_1 = None
        view_as_complex: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_1);  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:65 in forward_native, code: key_ = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
        float_2: "f32[1, 5, 4, 8]" = k_1.float()
        reshape_2: "f32[1, 5, 4, 4, 2]" = float_2.reshape(1, 5, 4, -1, 2);  float_2 = None
        key_: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_2);  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:70 in forward_native, code: freqs_ci = self.cos_sin_cache.view(*broadcast_shape)
        freqs_ci: "f32[1, 5, 1, 4]" = to_1.view(1, 5, 1, 4)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:71 in forward_native, code: query_out = torch.view_as_real(query_ * freqs_ci).flatten(3)
        mul: "c64[1, 5, 4, 4]" = view_as_complex * freqs_ci;  view_as_complex = None
        view_as_real: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul);  mul = None
        query_out: "f32[1, 5, 4, 8]" = view_as_real.flatten(3);  view_as_real = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:72 in forward_native, code: key_out = torch.view_as_real(key_ * freqs_ci).flatten(3)
        mul_1: "c64[1, 5, 4, 4]" = key_ * freqs_ci;  key_ = freqs_ci = None
        view_as_real_1: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_1);  mul_1 = None
        key_out: "f32[1, 5, 4, 8]" = view_as_real_1.flatten(3);  view_as_real_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:73 in forward_native, code: return query_out.type_as(query), key_out.type_as(key)
        q_2: "f32[1, 5, 4, 8]" = query_out.type_as(q_1);  query_out = q_1 = None
        k_2: "f32[1, 5, 4, 8]" = key_out.type_as(k_1);  key_out = k_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:323 in forward, code: q = q.view(q.shape[0], q.shape[1], -1)
        q_3: "f32[1, 5, 32]" = q_2.view(1, 5, -1);  q_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:324 in forward, code: k = k.view(k.shape[0], k.shape[1], -1)
        k_3: "f32[1, 5, 32]" = k_2.view(1, 5, -1);  k_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:494 in forward, code: query = query.view(bsz, q_len, self.num_heads, self.head_size)
        query: "f32[1, 5, 4, 8]" = q_3.view(1, 5, 4, 8);  q_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:495 in forward, code: key = key.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        key: "f32[1, 5, 4, 8]" = k_3.view(1, 5, 4, 8);  k_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:496 in forward, code: value = value.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        value: "f32[1, 5, 4, 8]" = v.view(1, 5, 4, 8);  v = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:523 in <genexpr>, code: query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        query_1: "f32[1, 4, 5, 8]" = query.transpose(1, 2);  query = None
        key_1: "f32[1, 4, 5, 8]" = key.transpose(1, 2);  key = None
        value_1: "f32[1, 4, 5, 8]" = value.transpose(1, 2);  value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:524 in forward, code: out = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        out: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(query_1, key_1, value_1, scale = 0.3535533905932738);  query_1 = key_1 = value_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:525 in forward, code: out = out.transpose(1, 2)
        out_1: "f32[1, 5, 4, 8]" = out.transpose(1, 2);  out = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:538 in forward, code: return out.reshape(bsz, q_len, -1)
        attn_output: "f32[1, 5, 32]" = out_1.reshape(1, 5, -1);  out_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:327 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_4: "f32[1, 5, 32]" = attn_output.reshape(1, 5, -1);  attn_output = None
        attn_output_1: "f32[1, 5, 32]" = reshape_4.contiguous();  reshape_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_1: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_);  attn_output_1 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_bias_ = None
        first_attn_output: "f32[1, 5, 32]" = output_1
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:374 in forward, code: hidden_state = residual + hidden_state
        hidden_state_6: "f32[1, 5, 32]" = hidden_state_4 + output_1;  hidden_state_4 = output_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:378 in forward, code: hidden_state = self.post_attention_layernorm(hidden_state)
        hidden_state_7: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_6, (32,), l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_1: "f32[1, 5, 128]" = torch._C._nn.linear(hidden_state_7, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_);  hidden_state_7 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:151 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_2: "f32[1, 5, 128]" = torch._C._nn.gelu(output_parallel_1, approximate = 'none');  output_parallel_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_2: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_2, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_2 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:380 in forward, code: hidden_state = residual + hidden_state
        hidden_state_8: "f32[1, 5, 32]" = hidden_state_6 + output_parallel_2;  hidden_state_6 = output_parallel_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:372 in forward, code: hidden_state = self.input_layernorm(hidden_state)
        hidden_state_9: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_8, (32,), l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_2: "f32[1, 5, 96]" = torch._C._nn.linear(hidden_state_9, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_);  hidden_state_9 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:317 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        split_1 = output_2.split([32, 32, 32], dim = -1);  output_2 = None
        q_4: "f32[1, 5, 32]" = split_1[0]
        k_4: "f32[1, 5, 32]" = split_1[1]
        v_1: "f32[1, 5, 32]" = split_1[2];  split_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:319 in forward, code: q = q.view(q.shape[0], q.shape[1], self.num_local_heads, self.head_dim)
        q_5: "f32[1, 5, 4, 8]" = q_4.view(1, 5, 4, 8);  q_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:320 in forward, code: k = k.view(k.shape[0], k.shape[1], self.num_local_heads, self.head_dim)
        k_5: "f32[1, 5, 4, 8]" = k_4.view(1, 5, 4, 8);  k_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:63 in forward_native, code: self.cos_sin_cache: torch.Tensor = self.cos_sin_cache.to(query.device)
        to_2: "f32[5, 1, 4]" = to_1.to(device(type='cpu'));  to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:64 in forward_native, code: query_ = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
        float_3: "f32[1, 5, 4, 8]" = q_5.float()
        reshape_5: "f32[1, 5, 4, 4, 2]" = float_3.reshape(1, 5, 4, -1, 2);  float_3 = None
        view_as_complex_2: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_5);  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:65 in forward_native, code: key_ = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
        float_4: "f32[1, 5, 4, 8]" = k_5.float()
        reshape_6: "f32[1, 5, 4, 4, 2]" = float_4.reshape(1, 5, 4, -1, 2);  float_4 = None
        key__1: "c64[1, 5, 4, 4]" = torch.view_as_complex(reshape_6);  reshape_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:70 in forward_native, code: freqs_ci = self.cos_sin_cache.view(*broadcast_shape)
        freqs_ci_1: "f32[1, 5, 1, 4]" = to_2.view(1, 5, 1, 4)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:71 in forward_native, code: query_out = torch.view_as_real(query_ * freqs_ci).flatten(3)
        mul_2: "c64[1, 5, 4, 4]" = view_as_complex_2 * freqs_ci_1;  view_as_complex_2 = None
        view_as_real_2: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_2);  mul_2 = None
        query_out_1: "f32[1, 5, 4, 8]" = view_as_real_2.flatten(3);  view_as_real_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:72 in forward_native, code: key_out = torch.view_as_real(key_ * freqs_ci).flatten(3)
        mul_3: "c64[1, 5, 4, 4]" = key__1 * freqs_ci_1;  key__1 = freqs_ci_1 = None
        view_as_real_3: "f32[1, 5, 4, 4, 2]" = torch.view_as_real(mul_3);  mul_3 = None
        key_out_1: "f32[1, 5, 4, 8]" = view_as_real_3.flatten(3);  view_as_real_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/llama4_vision_rope.py:73 in forward_native, code: return query_out.type_as(query), key_out.type_as(key)
        q_6: "f32[1, 5, 4, 8]" = query_out_1.type_as(q_5);  query_out_1 = q_5 = None
        k_6: "f32[1, 5, 4, 8]" = key_out_1.type_as(k_5);  key_out_1 = k_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:323 in forward, code: q = q.view(q.shape[0], q.shape[1], -1)
        q_7: "f32[1, 5, 32]" = q_6.view(1, 5, -1);  q_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:324 in forward, code: k = k.view(k.shape[0], k.shape[1], -1)
        k_7: "f32[1, 5, 32]" = k_6.view(1, 5, -1);  k_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:494 in forward, code: query = query.view(bsz, q_len, self.num_heads, self.head_size)
        query_2: "f32[1, 5, 4, 8]" = q_7.view(1, 5, 4, 8);  q_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:495 in forward, code: key = key.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        key_2: "f32[1, 5, 4, 8]" = k_7.view(1, 5, 4, 8);  k_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:496 in forward, code: value = value.view(bsz, kv_len, self.num_kv_heads, self.head_size)
        value_2: "f32[1, 5, 4, 8]" = v_1.view(1, 5, 4, 8);  v_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:523 in <genexpr>, code: query, key, value = (x.transpose(1, 2) for x in (query, key, value))
        query_3: "f32[1, 4, 5, 8]" = query_2.transpose(1, 2);  query_2 = None
        key_3: "f32[1, 4, 5, 8]" = key_2.transpose(1, 2);  key_2 = None
        value_3: "f32[1, 4, 5, 8]" = value_2.transpose(1, 2);  value_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:524 in forward, code: out = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        out_2: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(query_3, key_3, value_3, scale = 0.3535533905932738);  query_3 = key_3 = value_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:525 in forward, code: out = out.transpose(1, 2)
        out_3: "f32[1, 5, 4, 8]" = out_2.transpose(1, 2);  out_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:538 in forward, code: return out.reshape(bsz, q_len, -1)
        attn_output_2: "f32[1, 5, 32]" = out_3.reshape(1, 5, -1);  out_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:327 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_8: "f32[1, 5, 32]" = attn_output_2.reshape(1, 5, -1);  attn_output_2 = None
        attn_output_3: "f32[1, 5, 32]" = reshape_8.contiguous();  reshape_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_3: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_3, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_);  attn_output_3 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:374 in forward, code: hidden_state = residual + hidden_state
        hidden_state_10: "f32[1, 5, 32]" = hidden_state_8 + output_3;  hidden_state_8 = output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:378 in forward, code: hidden_state = self.post_attention_layernorm(hidden_state)
        hidden_state_11: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_10, (32,), l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_3: "f32[1, 5, 128]" = torch._C._nn.linear(hidden_state_11, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_);  hidden_state_11 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:151 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_3: "f32[1, 5, 128]" = torch._C._nn.gelu(output_parallel_3, approximate = 'none');  output_parallel_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_4: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_3 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:380 in forward, code: hidden_state = residual + hidden_state
        hidden_state_12: "f32[1, 5, 32]" = hidden_state_10 + output_parallel_4;  hidden_state_10 = output_parallel_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:538 in forward, code: hidden_state = self.layernorm_post(hidden_state)
        hidden_state_13: "f32[1, 5, 32]" = torch.nn.functional.layer_norm(hidden_state_12, (32,), l_self_modules_layernorm_post_parameters_weight_, l_self_modules_layernorm_post_parameters_bias_, 1e-05);  hidden_state_12 = l_self_modules_layernorm_post_parameters_weight_ = l_self_modules_layernorm_post_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:541 in forward, code: hidden_state = hidden_state[:, :-1, :]
        hidden_state_14: "f32[1, 4, 32]" = hidden_state_13[(slice(None, None, None), slice(None, -1, None), slice(None, None, None))];  hidden_state_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:185 in pixel_shuffle, code: input_tensor = input_tensor.view(batch_size, patch_size, patch_size, -1)
        input_tensor: "f32[1, 2, 2, 32]" = hidden_state_14.view(1, 2, 2, -1);  hidden_state_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:188 in pixel_shuffle, code: reshaped_tensor = input_tensor.view(
        reshaped_tensor: "f32[1, 2, 1, 64]" = input_tensor.view(1, 2, 1, 64);  input_tensor = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:191 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.permute(0, 2, 1, 3).contiguous()
        permute_1: "f32[1, 1, 2, 64]" = reshaped_tensor.permute(0, 2, 1, 3);  reshaped_tensor = None
        reshaped_tensor_1: "f32[1, 1, 2, 64]" = permute_1.contiguous();  permute_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:193 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.view(
        reshaped_tensor_2: "f32[1, 1, 1, 128]" = reshaped_tensor_1.view(1, 1, 1, 128);  reshaped_tensor_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:199 in pixel_shuffle, code: reshaped_tensor = reshaped_tensor.permute(0, 2, 1, 3).contiguous()
        permute_2: "f32[1, 1, 1, 128]" = reshaped_tensor_2.permute(0, 2, 1, 3);  reshaped_tensor_2 = None
        reshaped_tensor_3: "f32[1, 1, 1, 128]" = permute_2.contiguous();  permute_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:201 in pixel_shuffle, code: output_tensor = reshaped_tensor.view(batch_size, -1, reshaped_tensor.shape[-1])
        output_tensor: "f32[1, 1, 128]" = reshaped_tensor_3.view(1, -1, 128);  reshaped_tensor_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_5: "f32[1, 1, 64]" = torch._C._nn.linear(output_tensor, l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_, None);  output_tensor = l_self_modules_vision_adapter_modules_mlp_modules_fc1_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:151 in forward, code: hidden_states = self.activation_fn(hidden_states)
        hidden_states_4: "f32[1, 1, 64]" = torch._C._nn.gelu(output_parallel_5, approximate = 'none');  output_parallel_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/parameter.py:126 in __torch_function__, code: return super().__torch_function__(func, types, args, kwargs)
        output_parallel_6: "f32[1, 1, 64]" = torch._C._nn.linear(hidden_states_4, l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_, None);  hidden_states_4 = l_self_modules_vision_adapter_modules_mlp_modules_fc2_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/mllama4.py:154 in forward, code: return self.activation_fn(hidden_states)
        hidden_state_15: "f32[1, 1, 64]" = torch._C._nn.gelu(output_parallel_6, approximate = 'none');  output_parallel_6 = None
        return (first_attn_output,)
        
