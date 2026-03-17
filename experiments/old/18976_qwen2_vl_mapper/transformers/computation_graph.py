class GraphModule(torch.nn.Module):
    def forward(self, L_inputs_embeds_: "f32[5, 32]", L_positions_: "i64[3, 5]", L_self_modules_rotary_emb_buffers_inv_freq_: "f32[4]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_: "f32[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 64]", L_self_modules_norm_parameters_weight_: "f32[32]"):
        l_inputs_embeds_ = L_inputs_embeds_
        l_positions_ = L_positions_
        l_self_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
         # 
        hidden_states: "f32[1, 5, 32]" = l_inputs_embeds_.unsqueeze(0);  l_inputs_embeds_ = None
        
         # 
        unsqueeze_1: "i64[3, 1, 5]" = l_positions_.unsqueeze(1);  l_positions_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:803 in forward, code: cache_position = torch.arange(
        cache_position: "i64[5]" = torch.arange(0, 5, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[5]" = torch.arange(5, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[5]" = kv_arange;  kv_arange = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:386 in sdpa_mask_recent_torch, code: batch_arange = torch.arange(batch_size, device=cache_position.device)
        batch_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:387 in sdpa_mask_recent_torch, code: head_arange = torch.arange(1, device=cache_position.device)
        head_arange: "i64[1]" = torch.arange(1, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child: "i64[]" = torch._functorch.predispatch._add_batch_dim(batch_arange, 0, 1);  batch_arange = child = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_1 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_1 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_1 = torch._functorch.predispatch._vmap_increment_nesting(1, 'error');  _vmap_increment_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_1: "i64[]" = torch._functorch.predispatch._add_batch_dim(head_arange, 0, 2);  head_arange = child_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_2 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_2 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_2 = torch._functorch.predispatch._vmap_increment_nesting(5, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._functorch.predispatch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._functorch.predispatch._vmap_increment_nesting(5, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        _add_batch_dim_3: "i64[]" = torch._functorch.predispatch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        batched_outputs: "b8[]" = _add_batch_dim_3.le(child_2);  _add_batch_dim_3 = child_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs, 4, 5, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_1, 3, 5, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_3: "b8[1, 5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_2, 2, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, 5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_3, 1, 1, 0);  batched_outputs_3 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:135 in forward, code: inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        getitem: "f32[1, 1, 4, 1]" = l_self_modules_rotary_emb_buffers_inv_freq_[(None, None, slice(None, None, None), None)];  l_self_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 1, 4, 1]" = getitem.float();  getitem = None
        inv_freq_expanded: "f32[3, 1, 4, 1]" = float_1.expand(3, 1, -1, 1);  float_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:136 in forward, code: position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)
        getitem_1: "i64[3, 1, 1, 5]" = unsqueeze_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None))];  unsqueeze_1 = None
        position_ids_expanded: "f32[3, 1, 1, 5]" = getitem_1.float();  getitem_1 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:140 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        float_3: "f32[3, 1, 4, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[3, 1, 1, 5]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[3, 1, 4, 5]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[3, 1, 5, 4]" = matmul.transpose(2, 3);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:141 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[3, 1, 5, 8]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:142 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[3, 1, 5, 8]" = emb.cos()
        cos_1: "f32[3, 1, 5, 8]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:143 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[3, 1, 5, 8]" = emb.sin();  emb = None
        sin_1: "f32[3, 1, 5, 8]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:145 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f32[3, 1, 5, 8]" = cos_1.to(dtype = torch.float32);  cos_1 = None
        sin_2: "f32[3, 1, 5, 8]" = sin_1.to(dtype = torch.float32);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_1: "f32[1, 5, 32]" = hidden_states.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_1: "f32[1, 5, 32]" = hidden_states_1.pow(2)
        variance: "f32[1, 5, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add: "f32[1, 5, 1]" = variance + 1e-06;  variance = None
        rsqrt: "f32[1, 5, 1]" = torch.rsqrt(add);  add = None
        hidden_states_2: "f32[1, 5, 32]" = hidden_states_1 * rsqrt;  hidden_states_1 = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_3: "f32[1, 5, 32]" = hidden_states_2.to(torch.float32);  hidden_states_2 = None
        hidden_states_3: "f32[1, 5, 32]" = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ * to_3;  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = to_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:505 in forward, code: query_states = self.q_proj(hidden_states)
        query_states: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:506 in forward, code: key_states = self.k_proj(hidden_states)
        key_states: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:507 in forward, code: value_states = self.v_proj(hidden_states)
        value_states: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_);  hidden_states_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:509 in forward, code: query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view: "f32[1, 5, 4, 8]" = query_states.view(1, 5, -1, 8);  query_states = None
        query_states_1: "f32[1, 4, 5, 8]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:510 in forward, code: key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view_1: "f32[1, 5, 4, 8]" = key_states.view(1, 5, -1, 8);  key_states = None
        key_states_1: "f32[1, 4, 5, 8]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:511 in forward, code: value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view_2: "f32[1, 5, 4, 8]" = value_states.view(1, 5, -1, 8);  value_states = None
        value_states_1: "f32[1, 4, 5, 8]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in apply_multimodal_rotary_pos_emb, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        split = cos_2.split([2, 1, 1, 2, 1, 1], dim = -1)
        x: "f32[3, 1, 5, 2]" = split[0]
        x_1: "f32[3, 1, 5, 1]" = split[1]
        x_2: "f32[3, 1, 5, 1]" = split[2]
        x_3: "f32[3, 1, 5, 2]" = split[3]
        x_4: "f32[3, 1, 5, 1]" = split[4]
        x_5: "f32[3, 1, 5, 1]" = split[5];  split = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in <listcomp>, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        getitem_8: "f32[1, 5, 2]" = x[0];  x = None
        getitem_9: "f32[1, 5, 1]" = x_1[1];  x_1 = None
        getitem_10: "f32[1, 5, 1]" = x_2[2];  x_2 = None
        getitem_11: "f32[1, 5, 2]" = x_3[0];  x_3 = None
        getitem_12: "f32[1, 5, 1]" = x_4[1];  x_4 = None
        getitem_13: "f32[1, 5, 1]" = x_5[2];  x_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in apply_multimodal_rotary_pos_emb, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        cat_1: "f32[1, 5, 8]" = torch.cat([getitem_8, getitem_9, getitem_10, getitem_11, getitem_12, getitem_13], dim = -1);  getitem_8 = getitem_9 = getitem_10 = getitem_11 = getitem_12 = getitem_13 = None
        cos_3: "f32[1, 1, 5, 8]" = cat_1.unsqueeze(1);  cat_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in apply_multimodal_rotary_pos_emb, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        split_1 = sin_2.split([2, 1, 1, 2, 1, 1], dim = -1)
        x_6: "f32[3, 1, 5, 2]" = split_1[0]
        x_7: "f32[3, 1, 5, 1]" = split_1[1]
        x_8: "f32[3, 1, 5, 1]" = split_1[2]
        x_9: "f32[3, 1, 5, 2]" = split_1[3]
        x_10: "f32[3, 1, 5, 1]" = split_1[4]
        x_11: "f32[3, 1, 5, 1]" = split_1[5];  split_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in <listcomp>, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        getitem_20: "f32[1, 5, 2]" = x_6[0];  x_6 = None
        getitem_21: "f32[1, 5, 1]" = x_7[1];  x_7 = None
        getitem_22: "f32[1, 5, 1]" = x_8[2];  x_8 = None
        getitem_23: "f32[1, 5, 2]" = x_9[0];  x_9 = None
        getitem_24: "f32[1, 5, 1]" = x_10[1];  x_10 = None
        getitem_25: "f32[1, 5, 1]" = x_11[2];  x_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in apply_multimodal_rotary_pos_emb, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        cat_2: "f32[1, 5, 8]" = torch.cat([getitem_20, getitem_21, getitem_22, getitem_23, getitem_24, getitem_25], dim = -1);  getitem_20 = getitem_21 = getitem_22 = getitem_23 = getitem_24 = getitem_25 = None
        sin_3: "f32[1, 1, 5, 8]" = cat_2.unsqueeze(1);  cat_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:196 in apply_multimodal_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_4: "f32[1, 4, 5, 8]" = query_states_1 * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:151 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1: "f32[1, 4, 5, 4]" = query_states_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:152 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2: "f32[1, 4, 5, 4]" = query_states_1[(Ellipsis, slice(4, None, None))];  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:153 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "f32[1, 4, 5, 4]" = -x2;  x2 = None
        cat_3: "f32[1, 4, 5, 8]" = torch.cat((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:196 in apply_multimodal_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "f32[1, 4, 5, 8]" = cat_3 * sin_3;  cat_3 = None
        q_embed: "f32[1, 4, 5, 8]" = mul_4 + mul_5;  mul_4 = mul_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:197 in apply_multimodal_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_6: "f32[1, 4, 5, 8]" = key_states_1 * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:151 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_1: "f32[1, 4, 5, 4]" = key_states_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:152 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_1: "f32[1, 4, 5, 4]" = key_states_1[(Ellipsis, slice(4, None, None))];  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:153 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "f32[1, 4, 5, 4]" = -x2_1;  x2_1 = None
        cat_4: "f32[1, 4, 5, 8]" = torch.cat((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:197 in apply_multimodal_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "f32[1, 4, 5, 8]" = cat_4 * sin_3;  cat_4 = sin_3 = None
        k_embed: "f32[1, 4, 5, 8]" = mul_6 + mul_7;  mul_6 = mul_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, 5, 5]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 5, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(q_embed, k_embed, value_states_1, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  q_embed = k_embed = value_states_1 = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f32[1, 5, 4, 8]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, 5, 4, 8]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:539 in forward, code: attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        reshape: "f32[1, 5, 32]" = attn_output_1.reshape(1, 5, -1);  attn_output_1 = None
        attn_output_2: "f32[1, 5, 32]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:540 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_2, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:612 in forward, code: hidden_states = residual + hidden_states
        hidden_states_4: "f32[1, 5, 32]" = hidden_states + attn_output_3;  hidden_states = attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_5: "f32[1, 5, 32]" = hidden_states_4.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, 5, 32]" = hidden_states_5.pow(2)
        variance_1: "f32[1, 5, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_4: "f32[1, 5, 1]" = variance_1 + 1e-06;  variance_1 = None
        rsqrt_1: "f32[1, 5, 1]" = torch.rsqrt(add_4);  add_4 = None
        hidden_states_6: "f32[1, 5, 32]" = hidden_states_5 * rsqrt_1;  hidden_states_5 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_5: "f32[1, 5, 32]" = hidden_states_6.to(torch.float32);  hidden_states_6 = None
        hidden_states_7: "f32[1, 5, 32]" = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ * to_5;  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = to_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:446 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_4: "f32[1, 5, 64]" = torch._C._nn.linear(hidden_states_7, l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "f32[1, 5, 64]" = torch.nn.functional.silu(linear_4);  linear_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:446 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_5: "f32[1, 5, 64]" = torch._C._nn.linear(hidden_states_7, l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_7 = l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_10: "f32[1, 5, 64]" = silu * linear_5;  silu = linear_5 = None
        down_proj: "f32[1, 5, 32]" = torch._C._nn.linear(mul_10, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_10 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:618 in forward, code: hidden_states = residual + hidden_states
        hidden_states_8: "f32[1, 5, 32]" = hidden_states_4 + down_proj;  hidden_states_4 = down_proj = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_9: "f32[1, 5, 32]" = hidden_states_8.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, 5, 32]" = hidden_states_9.pow(2)
        variance_2: "f32[1, 5, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_6: "f32[1, 5, 1]" = variance_2 + 1e-06;  variance_2 = None
        rsqrt_2: "f32[1, 5, 1]" = torch.rsqrt(add_6);  add_6 = None
        hidden_states_10: "f32[1, 5, 32]" = hidden_states_9 * rsqrt_2;  hidden_states_9 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_7: "f32[1, 5, 32]" = hidden_states_10.to(torch.float32);  hidden_states_10 = None
        hidden_states_11: "f32[1, 5, 32]" = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ * to_7;  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = to_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:505 in forward, code: query_states = self.q_proj(hidden_states)
        query_states_2: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_11, l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:506 in forward, code: key_states = self.k_proj(hidden_states)
        key_states_2: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_11, l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:507 in forward, code: value_states = self.v_proj(hidden_states)
        value_states_2: "f32[1, 5, 32]" = torch._C._nn.linear(hidden_states_11, l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_);  hidden_states_11 = l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:509 in forward, code: query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view_3: "f32[1, 5, 4, 8]" = query_states_2.view(1, 5, -1, 8);  query_states_2 = None
        query_states_3: "f32[1, 4, 5, 8]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:510 in forward, code: key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view_4: "f32[1, 5, 4, 8]" = key_states_2.view(1, 5, -1, 8);  key_states_2 = None
        key_states_3: "f32[1, 4, 5, 8]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:511 in forward, code: value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        view_5: "f32[1, 5, 4, 8]" = value_states_2.view(1, 5, -1, 8);  value_states_2 = None
        value_states_3: "f32[1, 4, 5, 8]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in apply_multimodal_rotary_pos_emb, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        split_2 = cos_2.split([2, 1, 1, 2, 1, 1], dim = -1);  cos_2 = None
        x_12: "f32[3, 1, 5, 2]" = split_2[0]
        x_13: "f32[3, 1, 5, 1]" = split_2[1]
        x_14: "f32[3, 1, 5, 1]" = split_2[2]
        x_15: "f32[3, 1, 5, 2]" = split_2[3]
        x_16: "f32[3, 1, 5, 1]" = split_2[4]
        x_17: "f32[3, 1, 5, 1]" = split_2[5];  split_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in <listcomp>, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        getitem_37: "f32[1, 5, 2]" = x_12[0];  x_12 = None
        getitem_38: "f32[1, 5, 1]" = x_13[1];  x_13 = None
        getitem_39: "f32[1, 5, 1]" = x_14[2];  x_14 = None
        getitem_40: "f32[1, 5, 2]" = x_15[0];  x_15 = None
        getitem_41: "f32[1, 5, 1]" = x_16[1];  x_16 = None
        getitem_42: "f32[1, 5, 1]" = x_17[2];  x_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:189 in apply_multimodal_rotary_pos_emb, code: cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        cat_5: "f32[1, 5, 8]" = torch.cat([getitem_37, getitem_38, getitem_39, getitem_40, getitem_41, getitem_42], dim = -1);  getitem_37 = getitem_38 = getitem_39 = getitem_40 = getitem_41 = getitem_42 = None
        cos_4: "f32[1, 1, 5, 8]" = cat_5.unsqueeze(1);  cat_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in apply_multimodal_rotary_pos_emb, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        split_3 = sin_2.split([2, 1, 1, 2, 1, 1], dim = -1);  sin_2 = None
        x_18: "f32[3, 1, 5, 2]" = split_3[0]
        x_19: "f32[3, 1, 5, 1]" = split_3[1]
        x_20: "f32[3, 1, 5, 1]" = split_3[2]
        x_21: "f32[3, 1, 5, 2]" = split_3[3]
        x_22: "f32[3, 1, 5, 1]" = split_3[4]
        x_23: "f32[3, 1, 5, 1]" = split_3[5];  split_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in <listcomp>, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        getitem_49: "f32[1, 5, 2]" = x_18[0];  x_18 = None
        getitem_50: "f32[1, 5, 1]" = x_19[1];  x_19 = None
        getitem_51: "f32[1, 5, 1]" = x_20[2];  x_20 = None
        getitem_52: "f32[1, 5, 2]" = x_21[0];  x_21 = None
        getitem_53: "f32[1, 5, 1]" = x_22[1];  x_22 = None
        getitem_54: "f32[1, 5, 1]" = x_23[2];  x_23 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:192 in apply_multimodal_rotary_pos_emb, code: sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        cat_6: "f32[1, 5, 8]" = torch.cat([getitem_49, getitem_50, getitem_51, getitem_52, getitem_53, getitem_54], dim = -1);  getitem_49 = getitem_50 = getitem_51 = getitem_52 = getitem_53 = getitem_54 = None
        sin_4: "f32[1, 1, 5, 8]" = cat_6.unsqueeze(1);  cat_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:196 in apply_multimodal_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_13: "f32[1, 4, 5, 8]" = query_states_3 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:151 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_2: "f32[1, 4, 5, 4]" = query_states_3[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:152 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_2: "f32[1, 4, 5, 4]" = query_states_3[(Ellipsis, slice(4, None, None))];  query_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:153 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "f32[1, 4, 5, 4]" = -x2_2;  x2_2 = None
        cat_7: "f32[1, 4, 5, 8]" = torch.cat((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:196 in apply_multimodal_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_14: "f32[1, 4, 5, 8]" = cat_7 * sin_4;  cat_7 = None
        q_embed_1: "f32[1, 4, 5, 8]" = mul_13 + mul_14;  mul_13 = mul_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:197 in apply_multimodal_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_15: "f32[1, 4, 5, 8]" = key_states_3 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:151 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_3: "f32[1, 4, 5, 4]" = key_states_3[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:152 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_3: "f32[1, 4, 5, 4]" = key_states_3[(Ellipsis, slice(4, None, None))];  key_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:153 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "f32[1, 4, 5, 4]" = -x2_3;  x2_3 = None
        cat_8: "f32[1, 4, 5, 8]" = torch.cat((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:197 in apply_multimodal_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_16: "f32[1, 4, 5, 8]" = cat_8 * sin_4;  cat_8 = sin_4 = None
        k_embed_1: "f32[1, 4, 5, 8]" = mul_15 + mul_16;  mul_15 = mul_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, 5, 5]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 5, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(q_embed_1, k_embed_1, value_states_3, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  q_embed_1 = k_embed_1 = value_states_3 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "f32[1, 5, 4, 8]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, 5, 4, 8]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:539 in forward, code: attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        reshape_1: "f32[1, 5, 32]" = attn_output_5.reshape(1, 5, -1);  attn_output_5 = None
        attn_output_6: "f32[1, 5, 32]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:540 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_6, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_6 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:612 in forward, code: hidden_states = residual + hidden_states
        hidden_states_12: "f32[1, 5, 32]" = hidden_states_8 + attn_output_7;  hidden_states_8 = attn_output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_13: "f32[1, 5, 32]" = hidden_states_12.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_4: "f32[1, 5, 32]" = hidden_states_13.pow(2)
        variance_3: "f32[1, 5, 1]" = pow_4.mean(-1, keepdim = True);  pow_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_10: "f32[1, 5, 1]" = variance_3 + 1e-06;  variance_3 = None
        rsqrt_3: "f32[1, 5, 1]" = torch.rsqrt(add_10);  add_10 = None
        hidden_states_14: "f32[1, 5, 32]" = hidden_states_13 * rsqrt_3;  hidden_states_13 = rsqrt_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_9: "f32[1, 5, 32]" = hidden_states_14.to(torch.float32);  hidden_states_14 = None
        hidden_states_15: "f32[1, 5, 32]" = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ * to_9;  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = to_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:446 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_11: "f32[1, 5, 64]" = torch._C._nn.linear(hidden_states_15, l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_1: "f32[1, 5, 64]" = torch.nn.functional.silu(linear_11);  linear_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:446 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_12: "f32[1, 5, 64]" = torch._C._nn.linear(hidden_states_15, l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_15 = l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_19: "f32[1, 5, 64]" = silu_1 * linear_12;  silu_1 = linear_12 = None
        down_proj_1: "f32[1, 5, 32]" = torch._C._nn.linear(mul_19, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_19 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2_vl/modeling_qwen2_vl.py:618 in forward, code: hidden_states = residual + hidden_states
        hidden_states_16: "f32[1, 5, 32]" = hidden_states_12 + down_proj_1;  hidden_states_12 = down_proj_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:198 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_17: "f32[1, 5, 32]" = hidden_states_16.to(torch.float32);  hidden_states_16 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:199 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_5: "f32[1, 5, 32]" = hidden_states_17.pow(2)
        variance_4: "f32[1, 5, 1]" = pow_5.mean(-1, keepdim = True);  pow_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:200 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_12: "f32[1, 5, 1]" = variance_4 + 1e-06;  variance_4 = None
        rsqrt_4: "f32[1, 5, 1]" = torch.rsqrt(add_12);  add_12 = None
        hidden_states_18: "f32[1, 5, 32]" = hidden_states_17 * rsqrt_4;  hidden_states_17 = rsqrt_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/qwen2/modeling_qwen2.py:201 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_11: "f32[1, 5, 32]" = hidden_states_18.to(torch.float32);  hidden_states_18 = None
        hidden_states_19: "f32[1, 5, 32]" = l_self_modules_norm_parameters_weight_ * to_11;  l_self_modules_norm_parameters_weight_ = to_11 = None
        
         # 
        squeeze: "f32[5, 32]" = hidden_states_19.squeeze(0);  hidden_states_19 = None
        return (squeeze,)
        
