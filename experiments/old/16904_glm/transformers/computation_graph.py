class GraphModule(torch.nn.Module):
    def forward(self, s27: "Sym(s27)", L_kwargs_input_ids_: "i64[1, s27]", L_self_modules_embed_tokens_parameters_weight_: "f32[50257, 64]", s70: "Sym(s27)", L_kwargs_position_ids_: "i64[1, s27]", L_self_modules_rotary_emb_buffers_inv_freq_: "f32[4]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f32[64, 64]", L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f32[32, 64]", L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f32[32, 64]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[64, 64]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f32[512, 64]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f32[64, 256]", L_self_modules_norm_parameters_weight_: "f32[64]"):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_self_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:378 in forward, code: inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
        inputs_embeds: "f32[1, s27, 64]" = torch.nn.functional.embedding(l_kwargs_input_ids_, l_self_modules_embed_tokens_parameters_weight_, 50256, None, 2.0, False, False);  l_kwargs_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:385 in forward, code: cache_position: torch.Tensor = torch.arange(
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
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:265 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        getitem_16: "f32[1, 4, 1]" = l_self_modules_rotary_emb_buffers_inv_freq_[(None, slice(None, None, None), None)];  l_self_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 4, 1]" = getitem_16.float();  getitem_16 = None
        expand: "f32[1, 4, 1]" = float_1.expand(1, -1, 1);  float_1 = None
        inv_freq_expanded: "f32[1, 4, 1]" = expand.to(device(type='cpu'));  expand = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:266 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s27]" = l_kwargs_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s27]" = getitem_19.float();  getitem_19 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:270 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 4, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[1, 1, s27]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 4, s27]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[1, s27, 4]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:271 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[1, s27, 8]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:272 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s27, 8]" = emb.cos()
        cos_1: "f32[1, s27, 8]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:273 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s27, 8]" = emb.sin();  emb = None
        sin_1: "f32[1, s27, 8]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:275 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f32[1, s27, 8]" = cos_1.to(dtype = torch.float32);  cos_1 = None
        sin_2: "f32[1, s27, 8]" = sin_1.to(dtype = torch.float32);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:233 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states: "f32[1, s27, 64]" = inputs_embeds.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:234 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_1: "f32[1, s27, 64]" = hidden_states.pow(2)
        variance: "f32[1, s27, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:235 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_1: "f32[1, s27, 1]" = variance + 1.5625e-07;  variance = None
        rsqrt: "f32[1, s27, 1]" = torch.rsqrt(add_1);  add_1 = None
        hidden_states_1: "f32[1, s27, 64]" = hidden_states * rsqrt;  hidden_states = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:236 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_6: "f32[1, s27, 64]" = hidden_states_1.to(torch.float32);  hidden_states_1 = None
        hidden_states_2: "f32[1, s27, 64]" = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ * to_6;  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = to_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:189 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear: "f32[1, s27, 64]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view: "f32[1, s27, 4, 16]" = linear.view((1, s27, -1, 16));  linear = None
        query_states: "f32[1, 4, s27, 16]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:190 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_1: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_1: "f32[1, s27, 2, 16]" = linear_1.view((1, s27, -1, 16));  linear_1 = None
        key_states: "f32[1, 2, s27, 16]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:191 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_2: "f32[1, s27, 32]" = torch._C._nn.linear(hidden_states_2, l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_2: "f32[1, s27, 2, 16]" = linear_2.view((1, s27, -1, 16));  linear_2 = None
        value_states: "f32[1, 2, s27, 16]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:130 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "f32[1, 1, s27, 8]" = cos_2.unsqueeze(1);  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:131 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "f32[1, 1, s27, 8]" = sin_2.unsqueeze(1);  sin_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:134 in apply_rotary_pos_emb, code: cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim=-1)
        getitem_27: "f32[1, 1, s27, 4]" = cos_3[(Ellipsis, slice(None, 4, None))];  cos_3 = None
        cos_4: "f32[1, 1, s27, 8]" = getitem_27.repeat_interleave(2, dim = -1);  getitem_27 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:135 in apply_rotary_pos_emb, code: sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim=-1)
        getitem_32: "f32[1, 1, s27, 4]" = sin_3[(Ellipsis, slice(None, 4, None))];  sin_3 = None
        sin_4: "f32[1, 1, s27, 8]" = getitem_32.repeat_interleave(2, dim = -1);  getitem_32 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:139 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        q_rot: "f32[1, 4, s27, 8]" = query_states[(Ellipsis, slice(None, 8, None))]
        q_pass: "f32[1, 4, s27, 8]" = query_states[(Ellipsis, slice(8, None, None))];  query_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:140 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rot: "f32[1, 2, s27, 8]" = key_states[(Ellipsis, slice(None, 8, None))]
        k_pass: "f32[1, 2, s27, 8]" = key_states[(Ellipsis, slice(8, None, None))];  key_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:143 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_4: "f32[1, 4, s27, 8]" = q_rot * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:105 in rotate_half, code: x1 = x[..., 0::2]
        x1: "f32[1, 4, s27, 4]" = q_rot[(Ellipsis, slice(0, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:106 in rotate_half, code: x2 = x[..., 1::2]
        x2: "f32[1, 4, s27, 4]" = q_rot[(Ellipsis, slice(1, None, 2))];  q_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:107 in rotate_half, code: return torch.stack((-x2, x1), dim=-1).flatten(-2)
        neg: "f32[1, 4, s27, 4]" = -x2;  x2 = None
        stack: "f32[1, 4, s27, 4, 2]" = torch.stack((neg, x1), dim = -1);  neg = x1 = None
        flatten: "f32[1, 4, s27, 8]" = stack.flatten(-2);  stack = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:143 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_5: "f32[1, 4, s27, 8]" = flatten * sin_4;  flatten = None
        q_embed: "f32[1, 4, s27, 8]" = mul_4 + mul_5;  mul_4 = mul_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:144 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_6: "f32[1, 2, s27, 8]" = k_rot * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:105 in rotate_half, code: x1 = x[..., 0::2]
        x1_1: "f32[1, 2, s27, 4]" = k_rot[(Ellipsis, slice(0, None, 2))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:106 in rotate_half, code: x2 = x[..., 1::2]
        x2_1: "f32[1, 2, s27, 4]" = k_rot[(Ellipsis, slice(1, None, 2))];  k_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:107 in rotate_half, code: return torch.stack((-x2, x1), dim=-1).flatten(-2)
        neg_1: "f32[1, 2, s27, 4]" = -x2_1;  x2_1 = None
        stack_1: "f32[1, 2, s27, 4, 2]" = torch.stack((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        flatten_1: "f32[1, 2, s27, 8]" = stack_1.flatten(-2);  stack_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:144 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_7: "f32[1, 2, s27, 8]" = flatten_1 * sin_4;  flatten_1 = sin_4 = None
        k_embed: "f32[1, 2, s27, 8]" = mul_6 + mul_7;  mul_6 = mul_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:147 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        q_embed_1: "f32[1, 4, s27, 16]" = torch.cat([q_embed, q_pass], dim = -1);  q_embed = q_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:148 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        k_embed_1: "f32[1, 2, s27, 16]" = torch.cat([k_embed, k_pass], dim = -1);  k_embed = k_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_49: "f32[1, 2, 1, s27, 16]" = k_embed_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_1 = None
        hidden_states_3: "f32[1, 2, 2, s27, 16]" = getitem_49.expand(1, 2, 2, s27, 16);  getitem_49 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key: "f32[1, 4, s27, 16]" = hidden_states_3.reshape(1, 4, s27, 16);  hidden_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_54: "f32[1, 2, 1, s27, 16]" = value_states[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states = None
        hidden_states_4: "f32[1, 2, 2, s27, 16]" = getitem_54.expand(1, 2, 2, s27, 16);  getitem_54 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value: "f32[1, 4, s27, 16]" = hidden_states_4.reshape(1, 4, s27, 16);  hidden_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, s27, 16]" = torch._C._nn.scaled_dot_product_attention(q_embed_1, key, value, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.25, is_causal = False);  q_embed_1 = key = value = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f32[1, s27, 4, 16]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, s27, 4, 16]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:216 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_2: "f32[1, s27, 64]" = attn_output_1.reshape(1, s27, -1);  attn_output_1 = s27 = None
        attn_output_2: "f32[1, s27, 64]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:217 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f32[1, s27, 64]" = torch._C._nn.linear(attn_output_2, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:314 in forward, code: hidden_states = residual + hidden_states
        hidden_states_5: "f32[1, s27, 64]" = inputs_embeds + attn_output_3;  inputs_embeds = attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:233 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_6: "f32[1, s27, 64]" = hidden_states_5.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:234 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, s27, 64]" = hidden_states_6.pow(2)
        variance_1: "f32[1, s27, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:235 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_5: "f32[1, s27, 1]" = variance_1 + 1.5625e-07;  variance_1 = None
        rsqrt_1: "f32[1, s27, 1]" = torch.rsqrt(add_5);  add_5 = None
        hidden_states_7: "f32[1, s27, 64]" = hidden_states_6 * rsqrt_1;  hidden_states_6 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:236 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_8: "f32[1, s27, 64]" = hidden_states_7.to(torch.float32);  hidden_states_7 = None
        hidden_states_8: "f32[1, s27, 64]" = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ * to_8;  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = to_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:57 in forward, code: up_states = self.gate_up_proj(hidden_states)
        up_states: "f32[1, s27, 512]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  hidden_states_8 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:59 in forward, code: gate, up_states = up_states.chunk(2, dim=-1)
        chunk = up_states.chunk(2, dim = -1);  up_states = None
        gate: "f32[1, s27, 256]" = chunk[0]
        up_states_1: "f32[1, s27, 256]" = chunk[1];  chunk = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "f32[1, s27, 256]" = torch.nn.functional.silu(gate);  gate = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:60 in forward, code: up_states = up_states * self.activation_fn(gate)
        up_states_2: "f32[1, s27, 256]" = up_states_1 * silu;  up_states_1 = silu = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:62 in forward, code: return self.down_proj(up_states)
        hidden_states_9: "f32[1, s27, 64]" = torch._C._nn.linear(up_states_2, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  up_states_2 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:320 in forward, code: hidden_states = residual + hidden_states
        hidden_states_10: "f32[1, s27, 64]" = hidden_states_5 + hidden_states_9;  hidden_states_5 = hidden_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:233 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_11: "f32[1, s27, 64]" = hidden_states_10.to(torch.float32);  hidden_states_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:234 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, s27, 64]" = hidden_states_11.pow(2)
        variance_2: "f32[1, s27, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:235 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_7: "f32[1, s27, 1]" = variance_2 + 1.5625e-07;  variance_2 = None
        rsqrt_2: "f32[1, s27, 1]" = torch.rsqrt(add_7);  add_7 = None
        hidden_states_12: "f32[1, s27, 64]" = hidden_states_11 * rsqrt_2;  hidden_states_11 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/glm/modeling_glm.py:236 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_10: "f32[1, s27, 64]" = hidden_states_12.to(torch.float32);  hidden_states_12 = None
        hidden_states_13: "f32[1, s27, 64]" = l_self_modules_norm_parameters_weight_ * to_10;  l_self_modules_norm_parameters_weight_ = to_10 = None
        return (hidden_states_13,)
        
