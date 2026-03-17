class GraphModule(torch.nn.Module):
    def forward(self, s70: "Sym(s70)", L_input_ids_: "i64[1, s70]", L_self_modules_model_modules_embed_tokens_parameters_weight_: "f32[10, 64]", s9: "Sym(s70)", L_position_ids_: "i64[1, s70]", L_self_modules_model_modules_rotary_emb_buffers_inv_freq_: "f32[4]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_weight_: "f32[16]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_bias_: "f32[16]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_weight_: "f32[16]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_bias_: "f32[16]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 64]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_: "f32[64, 128]", L_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_weight_: "f32[16]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_bias_: "f32[16]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_weight_: "f32[16]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_bias_: "f32[16]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_: "f32[64, 64]", L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_: "f32[64]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_: "f32[128, 64]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_: "f32[128]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_: "f32[64, 128]", L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_: "f32[64]", L_self_modules_model_modules_final_layernorm_parameters_weight_: "f32[64]", L_self_modules_model_modules_final_layernorm_parameters_bias_: "f32[64]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_model_modules_embed_tokens_parameters_weight_ = L_self_modules_model_modules_embed_tokens_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = L_self_modules_model_modules_rotary_emb_buffers_inv_freq_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_
        l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_ = L_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_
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
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_model_modules_final_layernorm_parameters_weight_ = L_self_modules_model_modules_final_layernorm_parameters_weight_
        l_self_modules_model_modules_final_layernorm_parameters_bias_ = L_self_modules_model_modules_final_layernorm_parameters_bias_
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:364 in forward, code: inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds: "f32[1, s70, 64]" = torch.nn.functional.embedding(l_input_ids_, l_self_modules_model_modules_embed_tokens_parameters_weight_, None, None, 2.0, False, False);  l_input_ids_ = l_self_modules_model_modules_embed_tokens_parameters_weight_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:371 in forward, code: cache_position = torch.arange(
        cache_position: "i64[s70]" = torch.arange(0, s70, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:655 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        getitem_11: "i64[1, 1]" = l_position_ids_[(slice(None, None, None), slice(None, 1, None))]
        first_dummy_value: "i64[1, 1]" = getitem_11 - 1;  getitem_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:656 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        position_diff: "i64[1, s70]" = torch.diff(l_position_ids_, prepend = first_dummy_value, dim = -1);  first_dummy_value = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:657 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, s70]" = position_diff != 1;  position_diff = None
        packed_sequence_mask: "i64[1, s70]" = ne.cumsum(-1);  ne = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:379 in sdpa_mask_recent_torch, code: kv_arange = torch.arange(kv_length, device=cache_position.device)
        kv_arange: "i64[s70]" = torch.arange(s70, device = device(type='cpu'))
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/masking_utils.py:380 in sdpa_mask_recent_torch, code: kv_arange += kv_offset
        kv_arange += 0;  kv_arange_1: "i64[s70]" = kv_arange;  kv_arange = None
        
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
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:387 in forward, code: inputs_embeds = self.embed_dropout(inputs_embeds)  # diff with Llama
        inputs_embeds_1: "f32[1, s70, 64]" = torch.nn.functional.dropout(inputs_embeds, 0.0, False, False);  inputs_embeds = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:282 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        getitem_16: "f32[1, 4, 1]" = l_self_modules_model_modules_rotary_emb_buffers_inv_freq_[(None, slice(None, None, None), None)];  l_self_modules_model_modules_rotary_emb_buffers_inv_freq_ = None
        float_1: "f32[1, 4, 1]" = getitem_16.float();  getitem_16 = None
        expand: "f32[1, 4, 1]" = float_1.expand(1, -1, 1);  float_1 = None
        inv_freq_expanded: "f32[1, 4, 1]" = expand.to(device(type='cpu'));  expand = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:283 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
        getitem_19: "i64[1, 1, s70]" = l_position_ids_[(slice(None, None, None), None, slice(None, None, None))];  l_position_ids_ = None
        position_ids_expanded: "f32[1, 1, s70]" = getitem_19.float();  getitem_19 = None
        
        # No stacktrace found for following nodes
        _enter_autocast = torch.amp.autocast_mode._enter_autocast('cpu', None, False, None)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:287 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        float_3: "f32[1, 4, 1]" = inv_freq_expanded.float();  inv_freq_expanded = None
        float_4: "f32[1, 1, s70]" = position_ids_expanded.float();  position_ids_expanded = None
        matmul: "f32[1, 4, s70]" = float_3 @ float_4;  float_3 = float_4 = None
        freqs: "f32[1, s70, 4]" = matmul.transpose(1, 2);  matmul = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:288 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        emb: "f32[1, s70, 8]" = torch.cat((freqs, freqs), dim = -1);  freqs = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:289 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, s70, 8]" = emb.cos()
        cos_1: "f32[1, s70, 8]" = cos * 1.0;  cos = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:290 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, s70, 8]" = emb.sin();  emb = None
        sin_1: "f32[1, s70, 8]" = sin * 1.0;  sin = None
        
        # No stacktrace found for following nodes
        _exit_autocast = torch.amp.autocast_mode._exit_autocast(_enter_autocast);  _enter_autocast = _exit_autocast = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:292 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        cos_2: "f32[1, s70, 8]" = cos_1.to(dtype = torch.float32);  cos_1 = None
        sin_2: "f32[1, s70, 8]" = sin_1.to(dtype = torch.float32);  sin_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/torch/_dynamo/polyfills/__init__.py:280 in instantiate_user_defined_class_object, code: obj.__init__(*args, **kwargs)
        _log_api_usage_once = torch._C._log_api_usage_once('python.nn_module');  _log_api_usage_once = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:233 in forward, code: hidden_states = self.input_layernorm(hidden_states)
        hidden_states: "f32[1, s70, 64]" = torch.nn.functional.layer_norm(inputs_embeds_1, (64,), l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:145 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_proj_parameters_bias_ = None
        view: "f32[1, s70, 4, 16]" = linear.view((1, s70, -1, 16));  linear = None
        query_states: "f32[1, 4, s70, 16]" = view.transpose(1, 2);  view = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:146 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_1: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_proj_parameters_bias_ = None
        view_1: "f32[1, s70, 4, 16]" = linear_1.view((1, s70, -1, 16));  linear_1 = None
        key_states: "f32[1, 4, s70, 16]" = view_1.transpose(1, 2);  view_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:147 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_2: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_v_proj_parameters_bias_ = None
        view_2: "f32[1, s70, 4, 16]" = linear_2.view((1, s70, -1, 16));  linear_2 = None
        value_states: "f32[1, 4, s70, 16]" = view_2.transpose(1, 2);  view_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:150 in forward, code: query_states = self.q_layernorm(query_states)
        query_states_1: "f32[1, 4, s70, 16]" = torch.nn.functional.layer_norm(query_states, (16,), l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_bias_, 1e-05);  query_states = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_q_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:151 in forward, code: key_states = self.k_layernorm(key_states)
        key_states_1: "f32[1, 4, s70, 16]" = torch.nn.functional.layer_norm(key_states, (16,), l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_bias_, 1e-05);  key_states = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_k_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:156 in forward, code: query_states[..., : self.rotary_ndims],
        query_rot: "f32[1, 4, s70, 8]" = query_states_1[(Ellipsis, slice(None, 8, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:157 in forward, code: query_states[..., self.rotary_ndims :],
        query_pass: "f32[1, 4, s70, 8]" = query_states_1[(Ellipsis, slice(8, None, None))];  query_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:160 in forward, code: key_states[..., : self.rotary_ndims],
        key_rot: "f32[1, 4, s70, 8]" = key_states_1[(Ellipsis, slice(None, 8, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:161 in forward, code: key_states[..., self.rotary_ndims :],
        key_pass: "f32[1, 4, s70, 8]" = key_states_1[(Ellipsis, slice(8, None, None))];  key_states_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:61 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_3: "f32[1, 1, s70, 8]" = cos_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:62 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_3: "f32[1, 1, s70, 8]" = sin_2.unsqueeze(1)
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:63 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_2: "f32[1, 4, s70, 8]" = query_rot * cos_3
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:36 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1: "f32[1, 4, s70, 4]" = query_rot[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:37 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2: "f32[1, 4, s70, 4]" = query_rot[(Ellipsis, slice(4, None, None))];  query_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:38 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "f32[1, 4, s70, 4]" = -x2;  x2 = None
        cat_1: "f32[1, 4, s70, 8]" = torch.cat((neg, x1), dim = -1);  neg = x1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:63 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_3: "f32[1, 4, s70, 8]" = cat_1 * sin_3;  cat_1 = None
        q_embed: "f32[1, 4, s70, 8]" = mul_2 + mul_3;  mul_2 = mul_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:64 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_4: "f32[1, 4, s70, 8]" = key_rot * cos_3;  cos_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:36 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_1: "f32[1, 4, s70, 4]" = key_rot[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:37 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_1: "f32[1, 4, s70, 4]" = key_rot[(Ellipsis, slice(4, None, None))];  key_rot = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:38 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "f32[1, 4, s70, 4]" = -x2_1;  x2_1 = None
        cat_2: "f32[1, 4, s70, 8]" = torch.cat((neg_1, x1_1), dim = -1);  neg_1 = x1_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:64 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_5: "f32[1, 4, s70, 8]" = cat_2 * sin_3;  cat_2 = sin_3 = None
        k_embed: "f32[1, 4, s70, 8]" = mul_4 + mul_5;  mul_4 = mul_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:167 in forward, code: query_states = torch.cat((query_rot, query_pass), dim=-1)
        query_states_2: "f32[1, 4, s70, 16]" = torch.cat((q_embed, query_pass), dim = -1);  q_embed = query_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:168 in forward, code: key_states = torch.cat((key_rot, key_pass), dim=-1)
        key_states_2: "f32[1, 4, s70, 16]" = torch.cat((k_embed, key_pass), dim = -1);  k_embed = key_pass = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output: "f32[1, 4, s70, 16]" = torch._C._nn.scaled_dot_product_attention(query_states_2, key_states_2, value_states, attn_mask = attention_mask, dropout_p = 0.0, scale = 0.25, is_causal = False);  query_states_2 = key_states_2 = value_states = attention_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_4: "f32[1, s70, 4, 16]" = attn_output.transpose(1, 2);  attn_output = None
        attn_output_1: "f32[1, s70, 4, 16]" = transpose_4.contiguous();  transpose_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:190 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape: "f32[1, s70, 64]" = attn_output_1.reshape(1, s70, -1);  attn_output_1 = None
        attn_output_2: "f32[1, s70, 64]" = reshape.contiguous();  reshape = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:191 in forward, code: attn_output = self.dense(attn_output)
        attn_output_3: "f32[1, s70, 64]" = torch._C._nn.linear(attn_output_2, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_);  attn_output_2 = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:247 in forward, code: attn_outputs = self.resid_dropout(attn_outputs)
        attn_outputs: "f32[1, s70, 64]" = torch.nn.functional.dropout(attn_output_3, 0.0, False, False);  attn_output_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:204 in forward, code: hidden_states = self.fc1(hidden_states)
        hidden_states_1: "f32[1, s70, 128]" = torch._C._nn.linear(hidden_states, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_);  hidden_states = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_6: "f32[1, s70, 128]" = 0.5 * hidden_states_1
        pow_1: "f32[1, s70, 128]" = torch.pow(hidden_states_1, 3.0)
        mul_7: "f32[1, s70, 128]" = 0.044715 * pow_1;  pow_1 = None
        add_3: "f32[1, s70, 128]" = hidden_states_1 + mul_7;  hidden_states_1 = mul_7 = None
        mul_8: "f32[1, s70, 128]" = 0.7978845608028654 * add_3;  add_3 = None
        tanh: "f32[1, s70, 128]" = torch.tanh(mul_8);  mul_8 = None
        add_4: "f32[1, s70, 128]" = 1.0 + tanh;  tanh = None
        hidden_states_2: "f32[1, s70, 128]" = mul_6 * add_4;  mul_6 = add_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:206 in forward, code: hidden_states = self.fc2(hidden_states)
        hidden_states_3: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states_2, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_2 = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:249 in forward, code: feed_forward_hidden_states = self.resid_dropout(self.mlp(hidden_states))
        feed_forward_hidden_states: "f32[1, s70, 64]" = torch.nn.functional.dropout(hidden_states_3, 0.0, False, False);  hidden_states_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:250 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_5: "f32[1, s70, 64]" = attn_outputs + feed_forward_hidden_states;  attn_outputs = feed_forward_hidden_states = None
        hidden_states_4: "f32[1, s70, 64]" = add_5 + inputs_embeds_1;  add_5 = inputs_embeds_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:233 in forward, code: hidden_states = self.input_layernorm(hidden_states)
        hidden_states_5: "f32[1, s70, 64]" = torch.nn.functional.layer_norm(hidden_states_4, (64,), l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:145 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_6: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_proj_parameters_bias_ = None
        view_3: "f32[1, s70, 4, 16]" = linear_6.view((1, s70, -1, 16));  linear_6 = None
        query_states_3: "f32[1, 4, s70, 16]" = view_3.transpose(1, 2);  view_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:146 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_7: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_proj_parameters_bias_ = None
        view_4: "f32[1, s70, 4, 16]" = linear_7.view((1, s70, -1, 16));  linear_7 = None
        key_states_3: "f32[1, 4, s70, 16]" = view_4.transpose(1, 2);  view_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:147 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        linear_8: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_);  l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_v_proj_parameters_bias_ = None
        view_5: "f32[1, s70, 4, 16]" = linear_8.view((1, s70, -1, 16));  linear_8 = None
        value_states_1: "f32[1, 4, s70, 16]" = view_5.transpose(1, 2);  view_5 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:150 in forward, code: query_states = self.q_layernorm(query_states)
        query_states_4: "f32[1, 4, s70, 16]" = torch.nn.functional.layer_norm(query_states_3, (16,), l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_bias_, 1e-05);  query_states_3 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_q_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:151 in forward, code: key_states = self.k_layernorm(key_states)
        key_states_4: "f32[1, 4, s70, 16]" = torch.nn.functional.layer_norm(key_states_3, (16,), l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_bias_, 1e-05);  key_states_3 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_k_layernorm_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:156 in forward, code: query_states[..., : self.rotary_ndims],
        query_rot_1: "f32[1, 4, s70, 8]" = query_states_4[(Ellipsis, slice(None, 8, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:157 in forward, code: query_states[..., self.rotary_ndims :],
        query_pass_1: "f32[1, 4, s70, 8]" = query_states_4[(Ellipsis, slice(8, None, None))];  query_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:160 in forward, code: key_states[..., : self.rotary_ndims],
        key_rot_1: "f32[1, 4, s70, 8]" = key_states_4[(Ellipsis, slice(None, 8, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:161 in forward, code: key_states[..., self.rotary_ndims :],
        key_pass_1: "f32[1, 4, s70, 8]" = key_states_4[(Ellipsis, slice(8, None, None))];  key_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:61 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        cos_4: "f32[1, 1, s70, 8]" = cos_2.unsqueeze(1);  cos_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:62 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        sin_4: "f32[1, 1, s70, 8]" = sin_2.unsqueeze(1);  sin_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:63 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_10: "f32[1, 4, s70, 8]" = query_rot_1 * cos_4
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:36 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_2: "f32[1, 4, s70, 4]" = query_rot_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:37 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_2: "f32[1, 4, s70, 4]" = query_rot_1[(Ellipsis, slice(4, None, None))];  query_rot_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:38 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "f32[1, 4, s70, 4]" = -x2_2;  x2_2 = None
        cat_5: "f32[1, 4, s70, 8]" = torch.cat((neg_2, x1_2), dim = -1);  neg_2 = x1_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:63 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_11: "f32[1, 4, s70, 8]" = cat_5 * sin_4;  cat_5 = None
        q_embed_1: "f32[1, 4, s70, 8]" = mul_10 + mul_11;  mul_10 = mul_11 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:64 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_12: "f32[1, 4, s70, 8]" = key_rot_1 * cos_4;  cos_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:36 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        x1_3: "f32[1, 4, s70, 4]" = key_rot_1[(Ellipsis, slice(None, 4, None))]
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:37 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        x2_3: "f32[1, 4, s70, 4]" = key_rot_1[(Ellipsis, slice(4, None, None))];  key_rot_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:38 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "f32[1, 4, s70, 4]" = -x2_3;  x2_3 = None
        cat_6: "f32[1, 4, s70, 8]" = torch.cat((neg_3, x1_3), dim = -1);  neg_3 = x1_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:64 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_13: "f32[1, 4, s70, 8]" = cat_6 * sin_4;  cat_6 = sin_4 = None
        k_embed_1: "f32[1, 4, s70, 8]" = mul_12 + mul_13;  mul_12 = mul_13 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:167 in forward, code: query_states = torch.cat((query_rot, query_pass), dim=-1)
        query_states_5: "f32[1, 4, s70, 16]" = torch.cat((q_embed_1, query_pass_1), dim = -1);  q_embed_1 = query_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:168 in forward, code: key_states = torch.cat((key_rot, key_pass), dim=-1)
        key_states_5: "f32[1, 4, s70, 16]" = torch.cat((k_embed_1, key_pass_1), dim = -1);  k_embed_1 = key_pass_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:73 in sdpa_attention_forward, code: attention_mask = attention_mask[:, :, :, : key.shape[-2]]
        attention_mask_1: "b8[1, 1, s70, s70]" = causal_mask[(slice(None, None, None), slice(None, None, None), slice(None, None, None), slice(None, s70, None))];  causal_mask = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:96 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        attn_output_4: "f32[1, 4, s70, 16]" = torch._C._nn.scaled_dot_product_attention(query_states_5, key_states_5, value_states_1, attn_mask = attention_mask_1, dropout_p = 0.0, scale = 0.25, is_causal = False);  query_states_5 = key_states_5 = value_states_1 = attention_mask_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/integrations/sdpa_attention.py:106 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        transpose_8: "f32[1, s70, 4, 16]" = attn_output_4.transpose(1, 2);  attn_output_4 = None
        attn_output_5: "f32[1, s70, 4, 16]" = transpose_8.contiguous();  transpose_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:190 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        reshape_1: "f32[1, s70, 64]" = attn_output_5.reshape(1, s70, -1);  attn_output_5 = s70 = None
        attn_output_6: "f32[1, s70, 64]" = reshape_1.contiguous();  reshape_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:191 in forward, code: attn_output = self.dense(attn_output)
        attn_output_7: "f32[1, s70, 64]" = torch._C._nn.linear(attn_output_6, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_);  attn_output_6 = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:247 in forward, code: attn_outputs = self.resid_dropout(attn_outputs)
        attn_outputs_1: "f32[1, s70, 64]" = torch.nn.functional.dropout(attn_output_7, 0.0, False, False);  attn_output_7 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:204 in forward, code: hidden_states = self.fc1(hidden_states)
        hidden_states_6: "f32[1, s70, 128]" = torch._C._nn.linear(hidden_states_5, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_);  hidden_states_5 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/activations.py:62 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_14: "f32[1, s70, 128]" = 0.5 * hidden_states_6
        pow_2: "f32[1, s70, 128]" = torch.pow(hidden_states_6, 3.0)
        mul_15: "f32[1, s70, 128]" = 0.044715 * pow_2;  pow_2 = None
        add_9: "f32[1, s70, 128]" = hidden_states_6 + mul_15;  hidden_states_6 = mul_15 = None
        mul_16: "f32[1, s70, 128]" = 0.7978845608028654 * add_9;  add_9 = None
        tanh_1: "f32[1, s70, 128]" = torch.tanh(mul_16);  mul_16 = None
        add_10: "f32[1, s70, 128]" = 1.0 + tanh_1;  tanh_1 = None
        hidden_states_7: "f32[1, s70, 128]" = mul_14 * add_10;  mul_14 = add_10 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:206 in forward, code: hidden_states = self.fc2(hidden_states)
        hidden_states_8: "f32[1, s70, 64]" = torch._C._nn.linear(hidden_states_7, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_);  hidden_states_7 = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_model_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:249 in forward, code: feed_forward_hidden_states = self.resid_dropout(self.mlp(hidden_states))
        feed_forward_hidden_states_1: "f32[1, s70, 64]" = torch.nn.functional.dropout(hidden_states_8, 0.0, False, False);  hidden_states_8 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:250 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
        add_11: "f32[1, s70, 64]" = attn_outputs_1 + feed_forward_hidden_states_1;  attn_outputs_1 = feed_forward_hidden_states_1 = None
        hidden_states_9: "f32[1, s70, 64]" = add_11 + hidden_states_4;  add_11 = hidden_states_4 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phi/modeling_phi.py:418 in forward, code: hidden_states = self.final_layernorm(hidden_states)  # diff with Llama
        hidden_states_10: "f32[1, s70, 64]" = torch.nn.functional.layer_norm(hidden_states_9, (64,), l_self_modules_model_modules_final_layernorm_parameters_weight_, l_self_modules_model_modules_final_layernorm_parameters_bias_, 1e-05);  hidden_states_9 = l_self_modules_model_modules_final_layernorm_parameters_weight_ = l_self_modules_model_modules_final_layernorm_parameters_bias_ = None
        return (hidden_states_10,)
        
