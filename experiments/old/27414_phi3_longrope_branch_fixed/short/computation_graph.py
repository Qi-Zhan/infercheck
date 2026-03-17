class GraphModule(torch.nn.Module):
    def forward(self, L_kwargs_input_ids_: "i64[1, 5]", L_self_modules_model_modules_embed_tokens_parameters_weight_: "f32[1024, 32]", L_kwargs_position_ids_: "i64[1, 5]", L_kwargs_attention_mask_: "i64[1, 5]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "f32[96, 32]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "f32[256, 32]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 128]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "f32[96, 32]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "f32[32, 32]", L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "f32[32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "f32[256, 32]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "f32[32, 128]", L_self_modules_model_modules_norm_parameters_weight_: "f32[32]", L_self_modules_lm_head_parameters_weight_: "f32[1024, 32]"):
        l_kwargs_input_ids_ = L_kwargs_input_ids_
        l_self_modules_model_modules_embed_tokens_parameters_weight_ = L_self_modules_model_modules_embed_tokens_parameters_weight_
        l_kwargs_position_ids_ = L_kwargs_position_ids_
        l_kwargs_attention_mask_ = L_kwargs_attention_mask_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_model_modules_norm_parameters_weight_ = L_self_modules_model_modules_norm_parameters_weight_
        l_self_modules_lm_head_parameters_weight_ = L_self_modules_lm_head_parameters_weight_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:373 in forward, code: inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds: "f32[1, 5, 32]" = torch.nn.functional.embedding(l_kwargs_input_ids_, l_self_modules_model_modules_embed_tokens_parameters_weight_, 2, None, 2.0, False, False);  l_kwargs_input_ids_ = l_self_modules_model_modules_embed_tokens_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:380 in forward, code: cache_position = torch.arange(
        cache_position: "i64[5]" = torch.arange(0, 5, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:723 in _preprocess_mask_arguments, code: attention_mask = attention_mask.to(device=cache_position.device, dtype=torch.bool)
        attention_mask: "b8[1, 5]" = l_kwargs_attention_mask_.to(device = device(type='cpu'), dtype = torch.bool);  l_kwargs_attention_mask_ = None
        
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
        _vmap_increment_nesting_2 = torch._functorch.predispatch._vmap_increment_nesting(5, 'error');  _vmap_increment_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_2: "i64[]" = torch._functorch.predispatch._add_batch_dim(cache_position, 0, 3);  cache_position = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:261 in vmap_impl, code: lazy_load_decompositions()
        lazy_load_decompositions_3 = torch._functorch.predispatch.lazy_load_decompositions();  lazy_load_decompositions_3 = None
        
        # No stacktrace found for following nodes
        _vmap_increment_nesting_3 = torch._functorch.predispatch._vmap_increment_nesting(5, 'error');  _vmap_increment_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:158 in <listcomp>, code: arg if in_dim is None else _add_batch_dim(arg, in_dim, vmap_level)
        child_3: "i64[]" = torch._functorch.predispatch._add_batch_dim(kv_arange_1, 0, 4);  kv_arange_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        result: "b8[]" = child_2.new_ones((), dtype = torch.bool)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        le: "b8[]" = child_3.le(child_2);  child_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_1: "b8[]" = le.to(device(type='cpu'));  le = None
        result_1: "b8[]" = result.__and__(to_1);  result = to_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:99 in forward, code: return torch.ops.aten.index(x, indices)
        index: "b8[]" = torch.ops.aten.index(attention_mask, [child, child_3]);  attention_mask = child = child_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/_trace_wrapped_higher_order_op.py:146 in __torch_function__, code: return func(*args, **(kwargs or {}))
        to_2: "b8[]" = index.to(device(type='cpu'));  index = None
        result_2: "b8[]" = result_1.__and__(to_2);  result_1 = to_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs: "b8[5]" = torch._functorch.predispatch._remove_batch_dim(result_2, 4, 5, 0);  result_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_1: "b8[5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs, 3, 5, 0);  batched_outputs = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_1 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        batched_outputs_2: "b8[1, 5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_1, 2, 1, 0);  batched_outputs_1 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_2 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_functorch/vmap.py:183 in _maybe_remove_batch_dim, code: return _remove_batch_dim(batched_output, vmap_level, batch_size, out_dim)
        causal_mask: "b8[1, 1, 5, 5]" = torch._functorch.predispatch._remove_batch_dim(batched_outputs_2, 1, 1, 0);  batched_outputs_2 = None
        
        # No stacktrace found for following nodes
        _vmap_decrement_nesting_3 = torch._functorch.predispatch._vmap_decrement_nesting();  _vmap_decrement_nesting_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/modeling_rope_utils.py:446 in _compute_longrope_parameters, code: ext_factors = torch.tensor(short_factor, dtype=torch.float32, device=device)
        ext_factors: "f32[4]" = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype = torch.float32, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/modeling_rope_utils.py:447 in _compute_longrope_parameters, code: inv_freq_shape = torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim
        arange_4: "i64[4]" = torch.arange(0, 8, 2, dtype = torch.int64, device = device(type='cpu'))
        float_1: "f32[4]" = arange_4.float();  arange_4 = None
        inv_freq_shape: "f32[4]" = float_1 / 8;  float_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/modeling_rope_utils.py:448 in _compute_longrope_parameters, code: inv_freq = 1.0 / (ext_factors * base**inv_freq_shape)
        pow_1: "f32[4]" = 10000.0 ** inv_freq_shape;  inv_freq_shape = None
        mul: "f32[4]" = ext_factors * pow_1;  ext_factors = pow_1 = None
        inv_freq: "f32[4]" = 1.0 / mul;  mul = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:55 in fixed_forward, code: inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        getitem: "f32[1, 4, 1]" = inv_freq[(None, slice(None, None, None), None)];  inv_freq = None
        float_2: "f32[1, 4, 1]" = getitem.float();  getitem = None
        expand: "f32[1, 4, 1]" = float_2.expand(1, -1, 1);  float_2 = None
        inv_freq_expanded: "f32[1, 4, 1]" = expand.to(device(type='cpu'));  expand = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:57 in fixed_forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_1: "i64[1, 1, 5]" = l_kwargs_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_kwargs_position_ids_ = None
        position_ids_expanded: "f32[1, 1, 5]" = getitem_1.float();  getitem_1 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:64 in fixed_forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_4: "f32[1, 4, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_5: "f32[1, 1, 5]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 4, 5]" = float_4 @ float_5;  float_4 = float_5 = None
        freqs: "f32[1, 5, 4]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:65 in fixed_forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[1, 5, 8]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:66 in fixed_forward, code: cos = emb.cos() * attention_scaling
        cos: "f32[1, 5, 8]" = emb.cos()
        cos_1: "f32[1, 5, 8]" = cos * 1.0954451150103321;  cos = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:67 in fixed_forward, code: sin = emb.sin() * attention_scaling
        sin: "f32[1, 5, 8]" = emb.sin();  emb = None
        sin_1: "f32[1, 5, 8]" = sin * 1.0954451150103321;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /data-1/anonymous/infercheck/scratch/repro_old_27414_phi3_longrope_branch_fixed.py:68 in fixed_forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f32[1, 5, 8]" = cos_1.to(dtype = torch.float32);  cos_1 = None
        sin_2: "f32[1, 5, 8]" = sin_1.to(dtype = torch.float32);  sin_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:227 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states: "f32[1, 5, 32]" = inputs_embeds.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:228 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, 5, 32]" = hidden_states.pow(2)
        variance: "f32[1, 5, 1]" = pow_2.mean(-1, keepdim = True);  pow_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:229 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add: "f32[1, 5, 1]" = variance + 1e-05;  variance = None
        rsqrt: "f32[1, 5, 1]" = torch.rsqrt(add);  add = None
        hidden_states_1: "f32[1, 5, 32]" = hidden_states * rsqrt;  hidden_states = rsqrt = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:230 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_7: "f32[1, 5, 32]" = hidden_states_1.to(torch.float32);  hidden_states_1 = None
        hidden_states_2: "f32[1, 5, 32]" = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ * to_7;  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = to_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:176 in forward, code: qkv = self.qkv_proj(hidden_states)
        qkv: "f32[1, 5, 96]" = torch._C._nn.linear(hidden_states_2, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  hidden_states_2 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:178 in forward, code: query_states = qkv[..., :query_pos]
        query_states: "f32[1, 5, 32]" = qkv[(Ellipsis, slice(None, 32, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:179 in forward, code: key_states = qkv[..., query_pos : query_pos + self.num_key_value_heads * self.head_dim]
        key_states: "f32[1, 5, 32]" = qkv[(Ellipsis, slice(32, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:180 in forward, code: value_states = qkv[..., query_pos + self.num_key_value_heads * self.head_dim :]
        value_states: "f32[1, 5, 32]" = qkv[(Ellipsis, slice(64, None, None))];  qkv = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:182 in forward, code: query_states = query_states.view(hidden_shape).transpose(1, 2)
        view: "f32[1, 5, 4, 8]" = query_states.view((1, 5, -1, 8));  query_states = None
        query_states_1: "f32[1, 4, 5, 8]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:183 in forward, code: key_states = key_states.view(hidden_shape).transpose(1, 2)
        view_1: "f32[1, 5, 4, 8]" = key_states.view((1, 5, -1, 8));  key_states = None
        key_states_1: "f32[1, 4, 5, 8]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:184 in forward, code: value_states = value_states.view(hidden_shape).transpose(1, 2)
        view_2: "f32[1, 5, 4, 8]" = value_states.view((1, 5, -1, 8));  value_states = None
        value_states_1: "f32[1, 4, 5, 8]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:133 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "f32[1, 1, 5, 8]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:134 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "f32[1, 1, 5, 8]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:137 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        q_rot: "f32[1, 4, 5, 8]" = query_states_1[(Ellipsis, slice(None, 8, None))]
        q_pass: "f32[1, 4, 5, 0]" = query_states_1[(Ellipsis, slice(8, None, None))];  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:138 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rot: "f32[1, 4, 5, 8]" = key_states_1[(Ellipsis, slice(None, 8, None))]
        k_pass: "f32[1, 4, 5, 0]" = key_states_1[(Ellipsis, slice(8, None, None))];  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:140 in apply_rotary_pos_emb, code: q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
        mul_5: "f32[1, 4, 5, 8]" = q_rot * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:70 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1: "f32[1, 4, 5, 4]" = q_rot[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:71 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2: "f32[1, 4, 5, 4]" = q_rot[(Ellipsis, slice(4, None, None))];  q_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:72 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "f32[1, 4, 5, 4]" = -x2;  x2 = None
        cat_1: "f32[1, 4, 5, 8]" = torch.cat((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:140 in apply_rotary_pos_emb, code: q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
        mul_6: "f32[1, 4, 5, 8]" = cat_1 * sin_3;  cat_1 = None
        add_1: "f32[1, 4, 5, 8]" = mul_5 + mul_6;  mul_5 = mul_6 = None
        q_embed: "f32[1, 4, 5, 8]" = torch.cat([add_1, q_pass], dim = -1);  add_1 = q_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:141 in apply_rotary_pos_emb, code: k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
        mul_7: "f32[1, 4, 5, 8]" = k_rot * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:70 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_1: "f32[1, 4, 5, 4]" = k_rot[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:71 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_1: "f32[1, 4, 5, 4]" = k_rot[(Ellipsis, slice(4, None, None))];  k_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:72 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "f32[1, 4, 5, 4]" = -x2_1;  x2_1 = None
        cat_3: "f32[1, 4, 5, 8]" = torch.cat((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:141 in apply_rotary_pos_emb, code: k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
        mul_8: "f32[1, 4, 5, 8]" = cat_3 * sin_3;  cat_3 = sin_3 = None
        add_2: "f32[1, 4, 5, 8]" = mul_7 + mul_8;  mul_7 = mul_8 = None
        k_embed: "f32[1, 4, 5, 8]" = torch.cat([add_2, k_pass], dim = -1);  add_2 = k_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, 5, 5]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 5, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(q_embed, k_embed, value_states_1, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  q_embed = k_embed = value_states_1 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f32[1, 5, 4, 8]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, 5, 4, 8]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:210 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape: "f32[1, 5, 32]" = attn_output_1.reshape(1, 5, -1);  attn_output_1 = None
        attn_output_2: "f32[1, 5, 32]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:211 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_3: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_2, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_2 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:273 in forward, code: hidden_states = residual + self.resid_attn_dropout(hidden_states)  # main diff with Llama
        dropout: "f32[1, 5, 32]" = torch.nn.functional.dropout(attn_output_3, 0.0, False, False);  attn_output_3 = None
        hidden_states_3: "f32[1, 5, 32]" = inputs_embeds + dropout;  inputs_embeds = dropout = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:227 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_4: "f32[1, 5, 32]" = hidden_states_3.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:228 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, 5, 32]" = hidden_states_4.pow(2)
        variance_1: "f32[1, 5, 1]" = pow_3.mean(-1, keepdim = True);  pow_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:229 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_4: "f32[1, 5, 1]" = variance_1 + 1e-05;  variance_1 = None
        rsqrt_1: "f32[1, 5, 1]" = torch.rsqrt(add_4);  add_4 = None
        hidden_states_5: "f32[1, 5, 32]" = hidden_states_4 * rsqrt_1;  hidden_states_4 = rsqrt_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:230 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_9: "f32[1, 5, 32]" = hidden_states_5.to(torch.float32);  hidden_states_5 = None
        hidden_states_6: "f32[1, 5, 32]" = l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ * to_9;  l_self_modules_model_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = to_9 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:60 in forward, code: up_states = self.gate_up_proj(hidden_states)
        up_states: "f32[1, 5, 256]" = torch._C._nn.linear(hidden_states_6, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  hidden_states_6 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:62 in forward, code: gate, up_states = up_states.chunk(2, dim=-1)
        chunk = up_states.chunk(2, dim = -1);  up_states = None
        gate: "f32[1, 5, 128]" = chunk[0]
        up_states_1: "f32[1, 5, 128]" = chunk[1];  chunk = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu: "f32[1, 5, 128]" = torch.nn.functional.silu(gate);  gate = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:63 in forward, code: up_states = up_states * self.activation_fn(gate)
        up_states_2: "f32[1, 5, 128]" = up_states_1 * silu;  up_states_1 = silu = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:65 in forward, code: return self.down_proj(up_states)
        hidden_states_7: "f32[1, 5, 32]" = torch._C._nn.linear(up_states_2, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  up_states_2 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:278 in forward, code: hidden_states = residual + self.resid_mlp_dropout(hidden_states)  # main diff with Llama
        dropout_1: "f32[1, 5, 32]" = torch.nn.functional.dropout(hidden_states_7, 0.0, False, False);  hidden_states_7 = None
        hidden_states_8: "f32[1, 5, 32]" = hidden_states_3 + dropout_1;  hidden_states_3 = dropout_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:227 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_9: "f32[1, 5, 32]" = hidden_states_8.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:228 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_4: "f32[1, 5, 32]" = hidden_states_9.pow(2)
        variance_2: "f32[1, 5, 1]" = pow_4.mean(-1, keepdim = True);  pow_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:229 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_6: "f32[1, 5, 1]" = variance_2 + 1e-05;  variance_2 = None
        rsqrt_2: "f32[1, 5, 1]" = torch.rsqrt(add_6);  add_6 = None
        hidden_states_10: "f32[1, 5, 32]" = hidden_states_9 * rsqrt_2;  hidden_states_9 = rsqrt_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:230 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_11: "f32[1, 5, 32]" = hidden_states_10.to(torch.float32);  hidden_states_10 = None
        hidden_states_11: "f32[1, 5, 32]" = l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ * to_11;  l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = to_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:176 in forward, code: qkv = self.qkv_proj(hidden_states)
        qkv_1: "f32[1, 5, 96]" = torch._C._nn.linear(hidden_states_11, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  hidden_states_11 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:178 in forward, code: query_states = qkv[..., :query_pos]
        query_states_2: "f32[1, 5, 32]" = qkv_1[(Ellipsis, slice(None, 32, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:179 in forward, code: key_states = qkv[..., query_pos : query_pos + self.num_key_value_heads * self.head_dim]
        key_states_2: "f32[1, 5, 32]" = qkv_1[(Ellipsis, slice(32, 64, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:180 in forward, code: value_states = qkv[..., query_pos + self.num_key_value_heads * self.head_dim :]
        value_states_2: "f32[1, 5, 32]" = qkv_1[(Ellipsis, slice(64, None, None))];  qkv_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:182 in forward, code: query_states = query_states.view(hidden_shape).transpose(1, 2)
        view_3: "f32[1, 5, 4, 8]" = query_states_2.view((1, 5, -1, 8));  query_states_2 = None
        query_states_3: "f32[1, 4, 5, 8]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:183 in forward, code: key_states = key_states.view(hidden_shape).transpose(1, 2)
        view_4: "f32[1, 5, 4, 8]" = key_states_2.view((1, 5, -1, 8));  key_states_2 = None
        key_states_3: "f32[1, 4, 5, 8]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:184 in forward, code: value_states = value_states.view(hidden_shape).transpose(1, 2)
        view_5: "f32[1, 5, 4, 8]" = value_states_2.view((1, 5, -1, 8));  value_states_2 = None
        value_states_3: "f32[1, 4, 5, 8]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:133 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "f32[1, 1, 5, 8]" = cos_2.unsqueeze(1);  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:134 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "f32[1, 1, 5, 8]" = sin_2.unsqueeze(1);  sin_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:137 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        q_rot_1: "f32[1, 4, 5, 8]" = query_states_3[(Ellipsis, slice(None, 8, None))]
        q_pass_1: "f32[1, 4, 5, 0]" = query_states_3[(Ellipsis, slice(8, None, None))];  query_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:138 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rot_1: "f32[1, 4, 5, 8]" = key_states_3[(Ellipsis, slice(None, 8, None))]
        k_pass_1: "f32[1, 4, 5, 0]" = key_states_3[(Ellipsis, slice(8, None, None))];  key_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:140 in apply_rotary_pos_emb, code: q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
        mul_14: "f32[1, 4, 5, 8]" = q_rot_1 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:70 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_2: "f32[1, 4, 5, 4]" = q_rot_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:71 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_2: "f32[1, 4, 5, 4]" = q_rot_1[(Ellipsis, slice(4, None, None))];  q_rot_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:72 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "f32[1, 4, 5, 4]" = -x2_2;  x2_2 = None
        cat_5: "f32[1, 4, 5, 8]" = torch.cat((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:140 in apply_rotary_pos_emb, code: q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
        mul_15: "f32[1, 4, 5, 8]" = cat_5 * sin_4;  cat_5 = None
        add_7: "f32[1, 4, 5, 8]" = mul_14 + mul_15;  mul_14 = mul_15 = None
        q_embed_1: "f32[1, 4, 5, 8]" = torch.cat([add_7, q_pass_1], dim = -1);  add_7 = q_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:141 in apply_rotary_pos_emb, code: k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
        mul_16: "f32[1, 4, 5, 8]" = k_rot_1 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:70 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_3: "f32[1, 4, 5, 4]" = k_rot_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:71 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_3: "f32[1, 4, 5, 4]" = k_rot_1[(Ellipsis, slice(4, None, None))];  k_rot_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:72 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "f32[1, 4, 5, 4]" = -x2_3;  x2_3 = None
        cat_7: "f32[1, 4, 5, 8]" = torch.cat((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:141 in apply_rotary_pos_emb, code: k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
        mul_17: "f32[1, 4, 5, 8]" = cat_7 * sin_4;  cat_7 = sin_4 = None
        add_8: "f32[1, 4, 5, 8]" = mul_16 + mul_17;  mul_16 = mul_17 = None
        k_embed_1: "f32[1, 4, 5, 8]" = torch.cat([add_8, k_pass_1], dim = -1);  add_8 = k_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_2: "b8[1, 1, 5, 5]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, 5, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 4, 5, 8]" = torch._C._nn.scaled_dot_product_attention(q_embed_1, k_embed_1, value_states_3, attn_mask = attention_mask_2, dropout_p = 0.0, scale = 0.3535533905932738, is_causal = False);  q_embed_1 = k_embed_1 = value_states_3 = attention_mask_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "f32[1, 5, 4, 8]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, 5, 4, 8]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:210 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_1: "f32[1, 5, 32]" = attn_output_5.reshape(1, 5, -1);  attn_output_5 = None
        attn_output_6: "f32[1, 5, 32]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:211 in forward, code: attn_output = self.o_proj(attn_output)
        attn_output_7: "f32[1, 5, 32]" = torch._C._nn.linear(attn_output_6, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  attn_output_6 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:273 in forward, code: hidden_states = residual + self.resid_attn_dropout(hidden_states)  # main diff with Llama
        dropout_2: "f32[1, 5, 32]" = torch.nn.functional.dropout(attn_output_7, 0.0, False, False);  attn_output_7 = None
        hidden_states_12: "f32[1, 5, 32]" = hidden_states_8 + dropout_2;  hidden_states_8 = dropout_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:227 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_13: "f32[1, 5, 32]" = hidden_states_12.to(torch.float32)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:228 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_5: "f32[1, 5, 32]" = hidden_states_13.pow(2)
        variance_3: "f32[1, 5, 1]" = pow_5.mean(-1, keepdim = True);  pow_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:229 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_10: "f32[1, 5, 1]" = variance_3 + 1e-05;  variance_3 = None
        rsqrt_3: "f32[1, 5, 1]" = torch.rsqrt(add_10);  add_10 = None
        hidden_states_14: "f32[1, 5, 32]" = hidden_states_13 * rsqrt_3;  hidden_states_13 = rsqrt_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:230 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_13: "f32[1, 5, 32]" = hidden_states_14.to(torch.float32);  hidden_states_14 = None
        hidden_states_15: "f32[1, 5, 32]" = l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ * to_13;  l_self_modules_model_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = to_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:60 in forward, code: up_states = self.gate_up_proj(hidden_states)
        up_states_3: "f32[1, 5, 256]" = torch._C._nn.linear(hidden_states_15, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  hidden_states_15 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:62 in forward, code: gate, up_states = up_states.chunk(2, dim=-1)
        chunk_1 = up_states_3.chunk(2, dim = -1);  up_states_3 = None
        gate_1: "f32[1, 5, 128]" = chunk_1[0]
        up_states_4: "f32[1, 5, 128]" = chunk_1[1];  chunk_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:99 in forward, code: return nn.functional.silu(input)
        silu_1: "f32[1, 5, 128]" = torch.nn.functional.silu(gate_1);  gate_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:63 in forward, code: up_states = up_states * self.activation_fn(gate)
        up_states_5: "f32[1, 5, 128]" = up_states_4 * silu_1;  up_states_4 = silu_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:65 in forward, code: return self.down_proj(up_states)
        hidden_states_16: "f32[1, 5, 32]" = torch._C._nn.linear(up_states_5, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  up_states_5 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:278 in forward, code: hidden_states = residual + self.resid_mlp_dropout(hidden_states)  # main diff with Llama
        dropout_3: "f32[1, 5, 32]" = torch.nn.functional.dropout(hidden_states_16, 0.0, False, False);  hidden_states_16 = None
        hidden_states_17: "f32[1, 5, 32]" = hidden_states_12 + dropout_3;  hidden_states_12 = dropout_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:227 in forward, code: hidden_states = hidden_states.to(torch.float32)
        hidden_states_18: "f32[1, 5, 32]" = hidden_states_17.to(torch.float32);  hidden_states_17 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:228 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_6: "f32[1, 5, 32]" = hidden_states_18.pow(2)
        variance_4: "f32[1, 5, 1]" = pow_6.mean(-1, keepdim = True);  pow_6 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:229 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_12: "f32[1, 5, 1]" = variance_4 + 1e-05;  variance_4 = None
        rsqrt_4: "f32[1, 5, 1]" = torch.rsqrt(add_12);  add_12 = None
        hidden_states_19: "f32[1, 5, 32]" = hidden_states_18 * rsqrt_4;  hidden_states_18 = rsqrt_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:230 in forward, code: return self.weight * hidden_states.to(input_dtype)
        to_15: "f32[1, 5, 32]" = hidden_states_19.to(torch.float32);  hidden_states_19 = None
        hidden_states_20: "f32[1, 5, 32]" = l_self_modules_model_modules_norm_parameters_weight_ * to_15;  l_self_modules_model_modules_norm_parameters_weight_ = to_15 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi3/modeling_phi3.py:479 in forward, code: logits = self.lm_head(hidden_states[:, slice_indices, :])
        getitem_30: "f32[1, 5, 32]" = hidden_states_20[(slice(None, None, None), slice(0, None, None), slice(None, None, None))];  hidden_states_20 = None
        logits: "f32[1, 5, 1024]" = torch._C._nn.linear(getitem_30, l_self_modules_lm_head_parameters_weight_, None);  getitem_30 = l_self_modules_lm_head_parameters_weight_ = None
        return (logits,)
        
