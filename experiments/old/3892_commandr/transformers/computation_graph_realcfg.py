class GraphModule(torch.nn.Module):
    def forward(self, s27: "Sym(s27)", L_kwargs_input_ids_: "i64[1, s27]", L_self_modules_embed_tokens_parameters_weight_: "f32[50257, 32]", s70: "Sym(s27)", L_kwargs_position_ids_: "i64[1, s27]", L_self_modules_rotary_emb_buffers_inv_freq_: "f32[4]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 64]", L_self_modules_norm_parameters_weight_: "f32[32]"):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_self_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:396 in forward, code: inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
        inputs_embeds: "f32[1, s27, 32]" = torch.nn.functional.embedding(l_kwargs_input_ids_, l_self_modules_embed_tokens_parameters_weight_, 0, None, 2.0, False, False);  l_kwargs_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:403 in forward, code: cache_position: torch.Tensor = torch.arange(
        cache_position: "i64[s27]" = torch.arange(0, s27, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_11: "i64[1, 1]" = l_kwargs_position_ids_[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_11 - 1;  getitem_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s27]" = torch.diff(l_kwargs_position_ids_, prepend = first_dummy_value, dim = -1);  first_dummy_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s27]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s27]" = ne.cumsum(-1);  ne = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s27]" = torch.arange(s27, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s27]" = kv_arange;  kv_arange = None
        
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
        _vmap_increment_nesting_2 = torch._functorch.predispatch._vmap_increment_nesting(s27, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._functorch.predispatch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._functorch.predispatch._vmap_increment_nesting(s27, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._functorch.predispatch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype = torch.bool)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to: "b8[]" = le.to(device(type='cpu'));  le = None
        result_1: "b8[]" = result.__and__(to);  result = to = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:99 in forward, code: return torch.ops.aten.index(x, indices)
        index: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_2]);  child_2 = None
        index_1: "i64[]" = torch.ops.aten.index(packed_sequence_mask, [child, child_3]);  packed_sequence_mask = child = child_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        eq: "b8[]" = index.__eq__(index_1);  index = index_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = eq.to(device(type='cpu'));  eq = None
        result_2: "b8[]" = result_1.__and__(to_1);  result_1 = to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[s27]" = torch._functorch.predispatch._remove_batch_dim(result_2, 4, s27, 0);  result_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs, 3, s27, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_1, 2, 1, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, s27, s27]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_2, 1, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:91 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        getitem_16: "f32[1, 4, 1]" = l_self_modules_rotary_emb_buffers_inv_freq_[(None, slice(None, None, None), None)];  l_self_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 4, 1]" = getitem_16.float();  getitem_16 = None
        inv_freq_expanded: "f32[1, 4, 1]" = float_1.expand(1, -1, 1);  float_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:92 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s27]" = l_kwargs_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s27]" = getitem_19.float();  getitem_19 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:96 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 4, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[1, 1, s27]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 4, s27]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[1, s27, 4]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:97 in forward, code: emb = torch.repeat_interleave(freqs, 2, dim=-1)  # diff from Llama: we interleave() instead of cat()
        emb: "f32[1, s27, 8]" = torch.repeat_interleave(freqs, 2, dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:98 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s27, 8]" = emb.cos()
        cos_1: "f32[1, s27, 8]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:99 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s27, 8]" = emb.sin();  emb = None
        sin_1: "f32[1, s27, 8]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:101 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f32[1, s27, 8]" = cos_1.to(dtype = torch.float32);  cos_1 = None
        sin_2: "f32[1, s27, 8]" = sin_1.to(dtype = torch.float32);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states: "f32[1, s27, 32]" = inputs_embeds.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean: "f32[1, s27, 1]" = hidden_states.mean(-1, keepdim = True)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_1: "f32[1, s27, 32]" = hidden_states - mean
        pow_1: "f32[1, s27, 32]" = sub_1.pow(2);  sub_1 = None
        variance: "f32[1, s27, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_2: "f32[1, s27, 32]" = hidden_states - mean;  hidden_states = mean = None
        add_1: "f32[1, s27, 1]" = variance + 1e-05;  variance = None
        rsqrt: "f32[1, s27, 1]" = torch.rsqrt(add_1);  add_1 = None
        hidden_states_1: "f32[1, s27, 32]" = sub_2 * rsqrt;  sub_2 = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_5: "f32[32]" = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.to(torch.float32);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
        hidden_states_2: "f32[1, s27, 32]" = to_5 * hidden_states_1;  to_5 = hidden_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_3: "f32[1, s27, 32]" = hidden_states_2.to(torch.float32);  hidden_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = None
        query_states: "f32[1, s27, 4, 8]" = linear.view((1, s27, -1, 8));  linear = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_1: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = None
        key_states: "f32[1, s27, 4, 8]" = linear_1.view((1, s27, -1, 8));  linear_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_2: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = None
        value_states: "f32[1, s27, 4, 8]" = linear_2.view((1, s27, -1, 8));  linear_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_1: "f32[1, 4, s27, 8]" = query_states.transpose(1, 2);  query_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_1: "f32[1, 4, s27, 8]" = key_states.transpose(1, 2);  key_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_1: "f32[1, 4, s27, 8]" = value_states.transpose(1, 2);  value_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q: "f32[1, 4, s27, 8]" = query_states_1.float();  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k: "f32[1, 4, s27, 8]" = key_states_1.float();  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "f32[1, 1, s27, 8]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "f32[1, 1, s27, 8]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_4: "f32[1, 4, s27, 8]" = q * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1: "f32[1, 4, s27, 4]" = q[(Ellipsis, slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2: "f32[1, 4, s27, 4]" = q[(Ellipsis, slice(1, None, 2))];  q = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg: "f32[1, 4, s27, 4]" = -x2;  x2 = None
        stack: "f32[1, 4, s27, 4, 2]" = torch.stack([neg, x1], dim = -1);  neg = x1 = None
        rot_x: "f32[1, 4, s27, 8]" = stack.flatten(-2);  stack = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "f32[1, 4, s27, 8]" = rot_x * sin_3;  rot_x = None
        q_embed: "f32[1, 4, s27, 8]" = mul_4 + mul_5;  mul_4 = mul_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_6: "f32[1, 4, s27, 8]" = k * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_1: "f32[1, 4, s27, 4]" = k[(Ellipsis, slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_1: "f32[1, 4, s27, 4]" = k[(Ellipsis, slice(1, None, 2))];  k = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_1: "f32[1, 4, s27, 4]" = -x2_1;  x2_1 = None
        stack_1: "f32[1, 4, s27, 4, 2]" = torch.stack([neg_1, x1_1], dim = -1);  neg_1 = x1_1 = None
        rot_x_1: "f32[1, 4, s27, 8]" = stack_1.flatten(-2);  stack_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "f32[1, 4, s27, 8]" = rot_x_1 * sin_3;  rot_x_1 = sin_3 = None
        k_embed: "f32[1, 4, s27, 8]" = mul_6 + mul_7;  mul_6 = mul_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_2: "f32[1, 4, s27, 8]" = q_embed.to(dtype = torch.float32);  q_embed = None
        key_states_2: "f32[1, 4, s27, 8]" = k_embed.to(dtype = torch.float32);  k_embed = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, s27, 8]" = torch._C._nn.scaled_dot_product_attention(query_states_2, key_states_2, value_states_1, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  query_states_2 = key_states_2 = value_states_1 = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f32[1, s27, 4, 8]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, s27, 4, 8]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape: "f32[1, s27, 32]" = attn_output_1.reshape(1, s27, -1);  attn_output_1 = None
        attn_output_2: "f32[1, s27, 32]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f32[1, s27, 32]" = torch._C._nn.linear(attn_output_2, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_4: "f32[1, s27, 64]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "f32[1, s27, 64]" = torch.nn.functional.silu(linear_4);  linear_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_5: "f32[1, s27, 64]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_3 = l_self_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_8: "f32[1, s27, 64]" = silu * linear_5;  silu = linear_5 = None
        down_proj: "f32[1, s27, 32]" = torch._C._nn.linear(mul_8, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_8 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_4: "f32[1, s27, 32]" = inputs_embeds + attn_output_3;  inputs_embeds = attn_output_3 = None
        hidden_states_4: "f32[1, s27, 32]" = add_4 + down_proj;  add_4 = down_proj = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_5: "f32[1, s27, 32]" = hidden_states_4.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_3: "f32[1, s27, 1]" = hidden_states_5.mean(-1, keepdim = True)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_3: "f32[1, s27, 32]" = hidden_states_5 - mean_3
        pow_2: "f32[1, s27, 32]" = sub_3.pow(2);  sub_3 = None
        variance_1: "f32[1, s27, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_4: "f32[1, s27, 32]" = hidden_states_5 - mean_3;  hidden_states_5 = mean_3 = None
        add_6: "f32[1, s27, 1]" = variance_1 + 1e-05;  variance_1 = None
        rsqrt_1: "f32[1, s27, 1]" = torch.rsqrt(add_6);  add_6 = None
        hidden_states_6: "f32[1, s27, 32]" = sub_4 * rsqrt_1;  sub_4 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_10: "f32[32]" = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_.to(torch.float32);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
        hidden_states_7: "f32[1, s27, 32]" = to_10 * hidden_states_6;  to_10 = hidden_states_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_8: "f32[1, s27, 32]" = hidden_states_7.to(torch.float32);  hidden_states_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape)
        linear_7: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = None
        query_states_3: "f32[1, s27, 4, 8]" = linear_7.view((1, s27, -1, 8));  linear_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape)
        linear_8: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = None
        key_states_3: "f32[1, s27, 4, 8]" = linear_8.view((1, s27, -1, 8));  linear_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape)
        linear_9: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = None
        value_states_2: "f32[1, s27, 4, 8]" = linear_9.view((1, s27, -1, 8));  linear_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:252 in forward, code: query_states = query_states.transpose(1, 2)
        query_states_4: "f32[1, 4, s27, 8]" = query_states_3.transpose(1, 2);  query_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:253 in forward, code: key_states = key_states.transpose(1, 2)
        key_states_4: "f32[1, 4, s27, 8]" = key_states_3.transpose(1, 2);  key_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:254 in forward, code: value_states = value_states.transpose(1, 2)
        value_states_3: "f32[1, 4, s27, 8]" = value_states_2.transpose(1, 2);  value_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:187 in apply_rotary_pos_emb, code: q = q.float()
        q_1: "f32[1, 4, s27, 8]" = query_states_4.float();  query_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:188 in apply_rotary_pos_emb, code: k = k.float()
        k_1: "f32[1, 4, s27, 8]" = key_states_4.float();  key_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:189 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "f32[1, 1, s27, 8]" = cos_2.unsqueeze(1);  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:190 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "f32[1, 1, s27, 8]" = sin_2.unsqueeze(1);  sin_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_11: "f32[1, 4, s27, 8]" = q_1 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_2: "f32[1, 4, s27, 4]" = q_1[(Ellipsis, slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_2: "f32[1, 4, s27, 4]" = q_1[(Ellipsis, slice(1, None, 2))];  q_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_2: "f32[1, 4, s27, 4]" = -x2_2;  x2_2 = None
        stack_2: "f32[1, 4, s27, 4, 2]" = torch.stack([neg_2, x1_2], dim = -1);  neg_2 = x1_2 = None
        rot_x_2: "f32[1, 4, s27, 8]" = stack_2.flatten(-2);  stack_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:191 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_12: "f32[1, 4, s27, 8]" = rot_x_2 * sin_4;  rot_x_2 = None
        q_embed_1: "f32[1, 4, s27, 8]" = mul_11 + mul_12;  mul_11 = mul_12 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_13: "f32[1, 4, s27, 8]" = k_1 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:160 in rotate_half, code: x1 = x[..., ::2]
        x1_3: "f32[1, 4, s27, 4]" = k_1[(Ellipsis, slice(None, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:161 in rotate_half, code: x2 = x[..., 1::2]
        x2_3: "f32[1, 4, s27, 4]" = k_1[(Ellipsis, slice(1, None, 2))];  k_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:162 in rotate_half, code: rot_x = torch.stack([-x2, x1], dim=-1).flatten(-2)
        neg_3: "f32[1, 4, s27, 4]" = -x2_3;  x2_3 = None
        stack_3: "f32[1, 4, s27, 4, 2]" = torch.stack([neg_3, x1_3], dim = -1);  neg_3 = x1_3 = None
        rot_x_3: "f32[1, 4, s27, 8]" = stack_3.flatten(-2);  stack_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:192 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_14: "f32[1, 4, s27, 8]" = rot_x_3 * sin_4;  rot_x_3 = sin_4 = None
        k_embed_1: "f32[1, 4, s27, 8]" = mul_13 + mul_14;  mul_13 = mul_14 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:193 in apply_rotary_pos_emb, code: return q_embed.to(dtype=dtype), k_embed.to(dtype=dtype)
        query_states_5: "f32[1, 4, s27, 8]" = q_embed_1.to(dtype = torch.float32);  q_embed_1 = None
        key_states_5: "f32[1, 4, s27, 8]" = k_embed_1.to(dtype = torch.float32);  k_embed_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 4, s27, 8]" = torch._C._nn.scaled_dot_product_attention(query_states_5, key_states_5, value_states_3, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  query_states_5 = key_states_5 = value_states_3 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "f32[1, s27, 4, 8]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, s27, 4, 8]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:279 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_1: "f32[1, s27, 32]" = attn_output_5.reshape(1, s27, -1);  attn_output_5 = s27 = None
        attn_output_6: "f32[1, s27, 32]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:280 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "f32[1, s27, 32]" = torch._C._nn.linear(attn_output_6, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_6 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_11: "f32[1, s27, 64]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_1: "f32[1, s27, 64]" = torch.nn.functional.silu(linear_11);  linear_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:116 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_12: "f32[1, s27, 64]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_8 = l_self_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_15: "f32[1, s27, 64]" = silu_1 * linear_12;  silu_1 = linear_12 = None
        down_proj_1: "f32[1, s27, 32]" = torch._C._nn.linear(mul_15, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_15 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:338 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
        add_9: "f32[1, s27, 32]" = hidden_states_4 + attn_output_7;  hidden_states_4 = attn_output_7 = None
        hidden_states_9: "f32[1, s27, 32]" = add_9 + down_proj_1;  add_9 = down_proj_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:60 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_10: "f32[1, s27, 32]" = hidden_states_9.to(torch.float32);  hidden_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:61 in forward, code: mean = hidden_states.mean(-1, keepdim=True)
        mean_6: "f32[1, s27, 1]" = hidden_states_10.mean(-1, keepdim = True)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:62 in forward, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
        sub_5: "f32[1, s27, 32]" = hidden_states_10 - mean_6
        pow_3: "f32[1, s27, 32]" = sub_5.pow(2);  sub_5 = None
        variance_2: "f32[1, s27, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:63 in forward, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + self.variance_epsilon)
        sub_6: "f32[1, s27, 32]" = hidden_states_10 - mean_6;  hidden_states_10 = mean_6 = None
        add_11: "f32[1, s27, 1]" = variance_2 + 1e-05;  variance_2 = None
        rsqrt_2: "f32[1, s27, 1]" = torch.rsqrt(add_11);  add_11 = None
        hidden_states_11: "f32[1, s27, 32]" = sub_6 * rsqrt_2;  sub_6 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:64 in forward, code: hidden_states = self.weight.to(torch.float32) * hidden_states
        to_15: "f32[32]" = l_self_modules_norm_parameters_weight_.to(torch.float32);  l_self_modules_norm_parameters_weight_ = None
        hidden_states_12: "f32[1, s27, 32]" = to_15 * hidden_states_11;  to_15 = hidden_states_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/cohere/modeling_cohere.py:65 in forward, code: return hidden_states.to(input_dtype)
        hidden_states_13: "f32[1, s27, 32]" = hidden_states_12.to(torch.float32);  hidden_states_12 = None
        return (hidden_states_13,)
        
