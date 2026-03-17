class GraphModule(torch.nn.Module):
    def forward(self, s27: "Sym(s27)", L_kwargs_input_ids_: "i64[1, s27]", L_self_modules_model_modules_embed_tokens_parameters_weight_: "bf16[256000, 8]", s70: "Sym(s27)", L_kwargs_position_ids_: "i64[1, s27]", L_self_modules_model_modules_rotary_emb_buffers_inv_freq_: "f32[128]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[8]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[1024, 8]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[512, 8]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[512, 8]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[8, 1024]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[8]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[32, 8]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_: "bf16[32, 8]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[8, 32]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[8]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "bf16[1024, 8]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "bf16[512, 8]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "bf16[512, 8]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[8, 1024]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[8]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_: "bf16[32, 8]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_: "bf16[32, 8]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[8, 32]", L_self_modules_model_modules_norm_parameters_weight_: "bf16[8]"):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_model_modules_embed_tokens_parameters_weight_ = L_self_modules_model_modules_embed_tokens_parameters_weight_
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_model_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_norm_parameters_weight_ = L_self_modules_model_modules_norm_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:368 in forward, code: inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds: "bf16[1, s27, 8]" = torch.nn.functional.embedding(l_kwargs_input_ids_, l_self_modules_model_modules_embed_tokens_parameters_weight_, 0, None, 2.0, False, False);  l_kwargs_input_ids_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:375 in forward, code: cache_position = torch.arange(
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
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:105 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        getitem_16: "f32[1, 128, 1]" = l_self_modules_model_modules_rotary_emb_buffers_inv_freq_[(None, slice(None, None, None), None)];  l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 128, 1]" = getitem_16.float();  getitem_16 = None
        expand: "f32[1, 128, 1]" = float_1.expand(1, -1, 1);  float_1 = None
        inv_freq_expanded: "f32[1, 128, 1]" = expand.to(device(type='cpu'));  expand = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:106 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s27]" = l_kwargs_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s27]" = getitem_19.float();  getitem_19 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:110 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 128, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[1, 1, s27]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 128, s27]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[1, s27, 128]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:111 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[1, s27, 256]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:112 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s27, 256]" = emb.cos()
        cos_1: "f32[1, s27, 256]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:113 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s27, 256]" = emb.sin();  emb = None
        sin_1: "f32[1, s27, 256]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:115 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "bf16[1, s27, 256]" = cos_1.to(dtype = torch.bfloat16);  cos_1 = None
        sin_2: "bf16[1, s27, 256]" = sin_1.to(dtype = torch.bfloat16);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:400 in forward, code: normalizer = torch.tensor(self.config.hidden_size**0.5, dtype=hidden_states.dtype)
        normalizer: "bf16[]" = torch.tensor(2.8284271247461903, dtype = torch.bfloat16)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:401 in forward, code: hidden_states = hidden_states * normalizer
        hidden_states: "bf16[1, s27, 8]" = inputs_embeds * normalizer;  inputs_embeds = normalizer = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:56 in forward, code: output = self._norm(x.float())
        float_5: "f32[1, s27, 8]" = hidden_states.float()
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:53 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_1: "f32[1, s27, 8]" = float_5.pow(2)
        mean: "f32[1, s27, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
        add_1: "f32[1, s27, 1]" = mean + 1e-06;  mean = None
        rsqrt: "f32[1, s27, 1]" = torch.rsqrt(add_1);  add_1 = None
        output: "f32[1, s27, 8]" = float_5 * rsqrt;  float_5 = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:59 in forward, code: output = output * (1.0 + self.weight.float())
        float_6: "f32[8]" = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
        add_2: "f32[8]" = 1.0 + float_6;  float_6 = None
        output_1: "f32[1, s27, 8]" = output * add_2;  output = add_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:60 in forward, code: return output.type_as(x)
        hidden_states_1: "bf16[1, s27, 8]" = output_1.type_as(hidden_states);  output_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:229 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view: "bf16[1, s27, 4, 256]" = linear.view((1, s27, -1, 256));  linear = None
        query_states: "bf16[1, 4, s27, 256]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:230 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_1: "bf16[1, s27, 512]" = torch._C._nn.linear(hidden_states_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_1: "bf16[1, s27, 2, 256]" = linear_1.view((1, s27, -1, 256));  linear_1 = None
        key_states: "bf16[1, 2, s27, 256]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:231 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_2: "bf16[1, s27, 512]" = torch._C._nn.linear(hidden_states_1, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_1 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_2: "bf16[1, s27, 2, 256]" = linear_2.view((1, s27, -1, 256));  linear_2 = None
        value_states: "bf16[1, 2, s27, 256]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:145 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "bf16[1, 1, s27, 256]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:146 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "bf16[1, 1, s27, 256]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "bf16[1, 4, s27, 256]" = query_states * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:120 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1: "bf16[1, 4, s27, 128]" = query_states[(Ellipsis, slice(None, 128, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:121 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2: "bf16[1, 4, s27, 128]" = query_states[(Ellipsis, slice(128, None, None))];  query_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:122 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "bf16[1, 4, s27, 128]" = -x2;  x2 = None
        cat_1: "bf16[1, 4, s27, 256]" = torch.cat((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_6: "bf16[1, 4, s27, 256]" = cat_1 * sin_3;  cat_1 = None
        q_embed: "bf16[1, 4, s27, 256]" = mul_5 + mul_6;  mul_5 = mul_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "bf16[1, 2, s27, 256]" = key_states * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:120 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_1: "bf16[1, 2, s27, 128]" = key_states[(Ellipsis, slice(None, 128, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:121 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_1: "bf16[1, 2, s27, 128]" = key_states[(Ellipsis, slice(128, None, None))];  key_states = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:122 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "bf16[1, 2, s27, 128]" = -x2_1;  x2_1 = None
        cat_2: "bf16[1, 2, s27, 256]" = torch.cat((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_8: "bf16[1, 2, s27, 256]" = cat_2 * sin_3;  cat_2 = sin_3 = None
        k_embed: "bf16[1, 2, s27, 256]" = mul_7 + mul_8;  mul_7 = mul_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_47: "bf16[1, 2, 1, s27, 256]" = k_embed[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed = None
        hidden_states_2: "bf16[1, 2, 2, s27, 256]" = getitem_47.expand(1, 2, 2, s27, 256);  getitem_47 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key: "bf16[1, 4, s27, 256]" = hidden_states_2.reshape(1, 4, s27, 256);  hidden_states_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_52: "bf16[1, 2, 1, s27, 256]" = value_states[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states = None
        hidden_states_3: "bf16[1, 2, 2, s27, 256]" = getitem_52.expand(1, 2, 2, s27, 256);  getitem_52 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value: "bf16[1, 4, s27, 256]" = hidden_states_3.reshape(1, 4, s27, 256);  hidden_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "bf16[1, 4, s27, 256]" = torch._C._nn.scaled_dot_product_attention(q_embed, key, value, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.0625, is_causal = False);  q_embed = key = value = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "bf16[1, s27, 4, 256]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "bf16[1, s27, 4, 256]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:256 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_2: "bf16[1, s27, 1024]" = attn_output_1.reshape(1, s27, -1);  attn_output_1 = None
        attn_output_2: "bf16[1, s27, 1024]" = reshape_2.contiguous();  reshape_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:257 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "bf16[1, s27, 8]" = torch._C._nn.linear(attn_output_2, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:297 in forward, code: hidden_states = residual + hidden_states
        hidden_states_4: "bf16[1, s27, 8]" = hidden_states + attn_output_3;  hidden_states = attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:56 in forward, code: output = self._norm(x.float())
        float_7: "f32[1, s27, 8]" = hidden_states_4.float()
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:53 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_2: "f32[1, s27, 8]" = float_7.pow(2)
        mean_1: "f32[1, s27, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        add_6: "f32[1, s27, 1]" = mean_1 + 1e-06;  mean_1 = None
        rsqrt_1: "f32[1, s27, 1]" = torch.rsqrt(add_6);  add_6 = None
        output_2: "f32[1, s27, 8]" = float_7 * rsqrt_1;  float_7 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:59 in forward, code: output = output * (1.0 + self.weight.float())
        float_8: "f32[8]" = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None
        add_7: "f32[8]" = 1.0 + float_8;  float_8 = None
        output_3: "f32[1, s27, 8]" = output_2 * add_7;  output_2 = add_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:60 in forward, code: return output.type_as(x)
        hidden_states_5: "bf16[1, s27, 8]" = output_3.type_as(hidden_states_4);  output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:78 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_4: "bf16[1, s27, 32]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:51 in forward, code: return self.act(input)
        gelu: "bf16[1, s27, 32]" = torch._C._nn.gelu(linear_4, approximate = 'tanh');  linear_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:78 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_5: "bf16[1, s27, 32]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_5 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_11: "bf16[1, s27, 32]" = gelu * linear_5;  gelu = linear_5 = None
        down_proj: "bf16[1, s27, 8]" = torch._C._nn.linear(mul_11, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_11 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:303 in forward, code: hidden_states = residual + hidden_states
        hidden_states_6: "bf16[1, s27, 8]" = hidden_states_4 + down_proj;  hidden_states_4 = down_proj = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:56 in forward, code: output = self._norm(x.float())
        float_9: "f32[1, s27, 8]" = hidden_states_6.float()
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:53 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_3: "f32[1, s27, 8]" = float_9.pow(2)
        mean_2: "f32[1, s27, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        add_9: "f32[1, s27, 1]" = mean_2 + 1e-06;  mean_2 = None
        rsqrt_2: "f32[1, s27, 1]" = torch.rsqrt(add_9);  add_9 = None
        output_4: "f32[1, s27, 8]" = float_9 * rsqrt_2;  float_9 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:59 in forward, code: output = output * (1.0 + self.weight.float())
        float_10: "f32[8]" = l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
        add_10: "f32[8]" = 1.0 + float_10;  float_10 = None
        output_5: "f32[1, s27, 8]" = output_4 * add_10;  output_4 = add_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:60 in forward, code: return output.type_as(x)
        hidden_states_7: "bf16[1, s27, 8]" = output_5.type_as(hidden_states_6);  output_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:229 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_7: "bf16[1, s27, 1024]" = torch._C._nn.linear(hidden_states_7, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = None
        view_3: "bf16[1, s27, 4, 256]" = linear_7.view((1, s27, -1, 256));  linear_7 = None
        query_states_1: "bf16[1, 4, s27, 256]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:230 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_8: "bf16[1, s27, 512]" = torch._C._nn.linear(hidden_states_7, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = None
        view_4: "bf16[1, s27, 2, 256]" = linear_8.view((1, s27, -1, 256));  linear_8 = None
        key_states_1: "bf16[1, 2, s27, 256]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:231 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_9: "bf16[1, s27, 512]" = torch._C._nn.linear(hidden_states_7, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, None);  hidden_states_7 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = None
        view_5: "bf16[1, s27, 2, 256]" = linear_9.view((1, s27, -1, 256));  linear_9 = None
        value_states_1: "bf16[1, 2, s27, 256]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:145 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "bf16[1, 1, s27, 256]" = cos_2.unsqueeze(1);  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:146 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "bf16[1, 1, s27, 256]" = sin_2.unsqueeze(1);  sin_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_14: "bf16[1, 4, s27, 256]" = query_states_1 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:120 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_2: "bf16[1, 4, s27, 128]" = query_states_1[(Ellipsis, slice(None, 128, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:121 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_2: "bf16[1, 4, s27, 128]" = query_states_1[(Ellipsis, slice(128, None, None))];  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:122 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "bf16[1, 4, s27, 128]" = -x2_2;  x2_2 = None
        cat_3: "bf16[1, 4, s27, 256]" = torch.cat((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_15: "bf16[1, 4, s27, 256]" = cat_3 * sin_4;  cat_3 = None
        q_embed_1: "bf16[1, 4, s27, 256]" = mul_14 + mul_15;  mul_14 = mul_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_16: "bf16[1, 2, s27, 256]" = key_states_1 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:120 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_3: "bf16[1, 2, s27, 128]" = key_states_1[(Ellipsis, slice(None, 128, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:121 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_3: "bf16[1, 2, s27, 128]" = key_states_1[(Ellipsis, slice(128, None, None))];  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:122 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "bf16[1, 2, s27, 128]" = -x2_3;  x2_3 = None
        cat_4: "bf16[1, 2, s27, 256]" = torch.cat((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_17: "bf16[1, 2, s27, 256]" = cat_4 * sin_4;  cat_4 = sin_4 = None
        k_embed_1: "bf16[1, 2, s27, 256]" = mul_16 + mul_17;  mul_16 = mul_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_89: "bf16[1, 2, 1, s27, 256]" = k_embed_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  k_embed_1 = None
        hidden_states_8: "bf16[1, 2, 2, s27, 256]" = getitem_89.expand(1, 2, 2, s27, 256);  getitem_89 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        key_1: "bf16[1, 4, s27, 256]" = hidden_states_8.reshape(1, 4, s27, 256);  hidden_states_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:26 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        getitem_94: "bf16[1, 2, 1, s27, 256]" = value_states_1[(slice(None, None, None), slice(None, None, None), None, slice(None, None, None), slice(None, None, None))];  value_states_1 = None
        hidden_states_9: "bf16[1, 2, 2, s27, 256]" = getitem_94.expand(1, 2, 2, s27, 256);  getitem_94 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        value_1: "bf16[1, 4, s27, 256]" = hidden_states_9.reshape(1, 4, s27, 256);  hidden_states_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s27, s27]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s27, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "bf16[1, 4, s27, 256]" = torch._C._nn.scaled_dot_product_attention(q_embed_1, key_1, value_1, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.0625, is_causal = False);  q_embed_1 = key_1 = value_1 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "bf16[1, s27, 4, 256]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "bf16[1, s27, 4, 256]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:256 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_5: "bf16[1, s27, 1024]" = attn_output_5.reshape(1, s27, -1);  attn_output_5 = s27 = None
        attn_output_6: "bf16[1, s27, 1024]" = reshape_5.contiguous();  reshape_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:257 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "bf16[1, s27, 8]" = torch._C._nn.linear(attn_output_6, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_6 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:297 in forward, code: hidden_states = residual + hidden_states
        hidden_states_10: "bf16[1, s27, 8]" = hidden_states_6 + attn_output_7;  hidden_states_6 = attn_output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:56 in forward, code: output = self._norm(x.float())
        float_11: "f32[1, s27, 8]" = hidden_states_10.float()
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:53 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_4: "f32[1, s27, 8]" = float_11.pow(2)
        mean_3: "f32[1, s27, 1]" = pow_4.mean(-1, keepdim = True);  pow_4 = None
        add_14: "f32[1, s27, 1]" = mean_3 + 1e-06;  mean_3 = None
        rsqrt_3: "f32[1, s27, 1]" = torch.rsqrt(add_14);  add_14 = None
        output_6: "f32[1, s27, 8]" = float_11 * rsqrt_3;  float_11 = rsqrt_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:59 in forward, code: output = output * (1.0 + self.weight.float())
        float_12: "f32[8]" = l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_.float();  l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = None
        add_15: "f32[8]" = 1.0 + float_12;  float_12 = None
        output_7: "f32[1, s27, 8]" = output_6 * add_15;  output_6 = add_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:60 in forward, code: return output.type_as(x)
        hidden_states_11: "bf16[1, s27, 8]" = output_7.type_as(hidden_states_10);  output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:78 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_11: "bf16[1, s27, 32]" = torch._C._nn.linear(hidden_states_11, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_, None);  l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:51 in forward, code: return self.act(input)
        gelu_1: "bf16[1, s27, 32]" = torch._C._nn.gelu(linear_11, approximate = 'tanh');  linear_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:78 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        linear_12: "bf16[1, s27, 32]" = torch._C._nn.linear(hidden_states_11, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_, None);  hidden_states_11 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_up_proj_parameters_weight_ = None
        mul_20: "bf16[1, s27, 32]" = gelu_1 * linear_12;  gelu_1 = linear_12 = None
        down_proj_1: "bf16[1, s27, 8]" = torch._C._nn.linear(mul_20, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_20 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:303 in forward, code: hidden_states = residual + hidden_states
        hidden_states_12: "bf16[1, s27, 8]" = hidden_states_10 + down_proj_1;  hidden_states_10 = down_proj_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:56 in forward, code: output = self._norm(x.float())
        float_13: "f32[1, s27, 8]" = hidden_states_12.float()
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:53 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_5: "f32[1, s27, 8]" = float_13.pow(2)
        mean_4: "f32[1, s27, 1]" = pow_5.mean(-1, keepdim = True);  pow_5 = None
        add_17: "f32[1, s27, 1]" = mean_4 + 1e-06;  mean_4 = None
        rsqrt_4: "f32[1, s27, 1]" = torch.rsqrt(add_17);  add_17 = None
        output_8: "f32[1, s27, 8]" = float_13 * rsqrt_4;  float_13 = rsqrt_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:59 in forward, code: output = output * (1.0 + self.weight.float())
        float_14: "f32[8]" = l_self_modules_model_modules_norm_parameters_weight_.float();  l_self_modules_model_modules_norm_parameters_weight_ = None
        add_18: "f32[8]" = 1.0 + float_14;  float_14 = None
        output_9: "f32[1, s27, 8]" = output_8 * add_18;  output_8 = add_18 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/gemma/modeling_gemma.py:60 in forward, code: return output.type_as(x)
        hidden_states_13: "bf16[1, s27, 8]" = output_9.type_as(hidden_states_12);  output_9 = hidden_states_12 = None
        
        return (hidden_states_13,)
        
