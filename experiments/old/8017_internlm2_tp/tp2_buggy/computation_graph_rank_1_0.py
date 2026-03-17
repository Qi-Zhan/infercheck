from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_tok_embeddings_parameters_weight_: "f32[46272, 64]", L_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_: "f32[96, 64]", L_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_: "f32[64, 16]", s80: "Sym(s72)", L_positions_: "i64[s72]", L_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_: "f32[256, 64]", L_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_: "f32[64, 128]", L_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_: "f32[96, 64]", L_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_: "f32[64, 32]", L_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_: "f32[64]", L_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_: "f32[256, 64]", L_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_: "f32[64, 128]", L_self_modules_norm_parameters_weight_: "f32[64]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_tok_embeddings_parameters_weight_ = L_self_modules_tok_embeddings_parameters_weight_
        l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_ = L_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_
        l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_ = L_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_
        l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_ = L_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_
        l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_ = L_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_
        l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_ = L_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_
        l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_ = L_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_
        l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_ = L_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_
        l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_ = L_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_
        l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_ = L_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_
        l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_ = L_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_tok_embeddings_parameters_weight_, l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_, l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_tok_embeddings_parameters_weight_ = l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_ = l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_, l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_, getitem_4, l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_, l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_, l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_ = l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_ = getitem_4 = l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_ = l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_ = l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_ = l_positions_ = l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8);  getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_, l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_, getitem_9, l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_, l_self_modules_norm_parameters_weight_);  getitem_8 = s72 = l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_ = l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_ = getitem_9 = l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_ = l_self_modules_norm_parameters_weight_ = None
        return (submod_4,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_tok_embeddings_parameters_weight_: "f32[46272, 64]", l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_: "f32[64]", l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_: "f32[96, 64]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_: "f32[64, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:167 in get_masked_input_and_mask, code: org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
            ge: "b8[s72]" = l_input_ids_ >= 46272
            lt: "b8[s72]" = l_input_ids_ < 92544
            and_: "b8[s72]" = ge & lt;  ge = lt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:168 in get_masked_input_and_mask, code: added_vocab_mask = (input_ >= added_vocab_start_index) & (
            ge_1: "b8[s72]" = l_input_ids_ >= 92544
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:169 in get_masked_input_and_mask, code: input_ < added_vocab_end_index
            lt_1: "b8[s72]" = l_input_ids_ < 92544
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:168 in get_masked_input_and_mask, code: added_vocab_mask = (input_ >= added_vocab_start_index) & (
            and__1: "b8[s72]" = ge_1 & lt_1;  ge_1 = lt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:176 in get_masked_input_and_mask, code: valid_offset = (org_vocab_start_index * org_vocab_mask) + (
            mul: "i64[s72]" = 46272 * and_
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:177 in get_masked_input_and_mask, code: added_offset * added_vocab_mask
            mul_1: "i64[s72]" = 46272 * and__1
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:176 in get_masked_input_and_mask, code: valid_offset = (org_vocab_start_index * org_vocab_mask) + (
            add: "i64[s72]" = mul + mul_1;  mul = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:179 in get_masked_input_and_mask, code: vocab_mask = org_vocab_mask | added_vocab_mask
            or_: "b8[s72]" = and_ | and__1;  and_ = and__1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:180 in get_masked_input_and_mask, code: input_ = vocab_mask * (input_ - valid_offset)
            sub: "i64[s72]" = l_input_ids_ - add;  l_input_ids_ = add = None
            mul_2: "i64[s72]" = or_ * sub;  sub = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:181 in get_masked_input_and_mask, code: return input_, ~vocab_mask
            invert: "b8[s72]" = ~or_;  or_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = mul_2.long();  mul_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "f32[s72, 64]" = torch.nn.functional.embedding(long, l_self_modules_tok_embeddings_parameters_weight_);  long = l_self_modules_tok_embeddings_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:478 in forward_native, code: output_parallel.masked_fill_(input_mask.unsqueeze(-1), 0)
            unsqueeze: "b8[s72, 1]" = invert.unsqueeze(-1);  invert = None
            masked_fill_: "f32[s72, 64]" = embedding.masked_fill_(unsqueeze, 0);  unsqueeze = masked_fill_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "f32[s72, 64]" = torch.ops.vllm.all_reduce(embedding, group_name = 'tp:0');  embedding = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "f32[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_);  l_self_modules_layers_modules_0_modules_attention_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 64]" = all_reduce.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = to.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-05;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul_3: "f32[s72, 64]" = to * rsqrt;  to = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_1: "f32[s72, 64]" = mul_3.to(torch.float32);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "f32[s72, 64]" = to_1 * _get_data_attr;  to_1 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f32[s72, 96]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_, None);  mul_4 = l_self_modules_layers_modules_0_modules_attention_modules_wqkv_parameters_weight_ = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:23 in buggy_split_qkv, code: qkv = qkv.view(-1, self.num_kv_heads, self.key_value_groups + 2, self.head_dim)
            view: "f32[s72, 2, 3, 16]" = linear.view(-1, 2, 3, 16);  linear = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:24 in buggy_split_qkv, code: q, k, v = torch.split(qkv, [self.key_value_groups, 1, 1], dim=2)
            split = torch.functional.split(view, [1, 1, 1], dim = 2);  view = None
            getitem: "f32[s72, 2, 1, 16]" = split[0]
            getitem_1: "f32[s72, 2, 1, 16]" = split[1]
            getitem_2: "f32[s72, 2, 1, 16]" = split[2];  split = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:25 in buggy_split_qkv, code: q = q.reshape(-1, self.q_size)
            reshape: "f32[s72, 32]" = getitem.reshape(-1, 32);  getitem = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:26 in buggy_split_qkv, code: k = k.reshape(-1, self.kv_size)
            reshape_1: "f32[s72, 32]" = getitem_1.reshape(-1, 32);  getitem_1 = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:27 in buggy_split_qkv, code: v = v.reshape(-1, self.kv_size)
            reshape_2: "f32[s72, 32]" = getitem_2.reshape(-1, 32);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "f32[s72, 16]" = l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "f32[s72, 8]" = chunk[0]
            getitem_4: "f32[s72, 8]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "f32[s72, 2, 16]" = reshape.view(s72, -1, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "f32[s72, 2, 16]" = view_1[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "f32[s72, 2, 0]" = view_1[(Ellipsis, slice(16, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f32[s72, 1, 8]" = getitem_3.unsqueeze(-2)
            to_2: "f32[s72, 1, 8]" = unsqueeze_1.to(torch.float32);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f32[s72, 1, 8]" = getitem_4.unsqueeze(-2)
            to_3: "f32[s72, 1, 8]" = unsqueeze_2.to(torch.float32);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "f32[s72, 2, 8]" = chunk_1[0]
            getitem_8: "f32[s72, 2, 8]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "f32[s72, 2, 8]" = getitem_7 * to_2
            mul_6: "f32[s72, 2, 8]" = getitem_8 * to_3
            sub_1: "f32[s72, 2, 8]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "f32[s72, 2, 8]" = getitem_8 * to_2;  getitem_8 = to_2 = None
            mul_8: "f32[s72, 2, 8]" = getitem_7 * to_3;  getitem_7 = to_3 = None
            add_2: "f32[s72, 2, 8]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "f32[s72, 2, 16]" = torch.cat((sub_1, add_2), dim = -1);  sub_1 = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "f32[s72, 2, 16]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape_3: "f32[s72, 32]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = reshape_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "f32[s72, 2, 16]" = reshape_1.view(s72, -1, 16);  reshape_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "f32[s72, 2, 16]" = view_2[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "f32[s72, 2, 0]" = view_2[(Ellipsis, slice(16, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f32[s72, 1, 8]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_4: "f32[s72, 1, 8]" = unsqueeze_3.to(torch.float32);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_4: "f32[s72, 1, 8]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_5: "f32[s72, 1, 8]" = unsqueeze_4.to(torch.float32);  unsqueeze_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "f32[s72, 2, 8]" = chunk_2[0]
            getitem_12: "f32[s72, 2, 8]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "f32[s72, 2, 8]" = getitem_11 * to_4
            mul_10: "f32[s72, 2, 8]" = getitem_12 * to_5
            sub_2: "f32[s72, 2, 8]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "f32[s72, 2, 8]" = getitem_12 * to_4;  getitem_12 = to_4 = None
            mul_12: "f32[s72, 2, 8]" = getitem_11 * to_5;  getitem_11 = to_5 = None
            add_3: "f32[s72, 2, 8]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "f32[s72, 2, 16]" = torch.cat((sub_2, add_3), dim = -1);  sub_2 = add_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "f32[s72, 2, 16]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_4: "f32[s72, 32]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "f32[s72, 32]" = torch.empty(size_2, dtype = torch.float32, device = device(type='cuda', index=1));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "f32[s72, 2, 16]" = reshape_3.view(-1, 2, 16);  reshape_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "f32[s72, 2, 16]" = empty.view(-1, 2, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "f32[s72, 2, 16]" = reshape_4.view(-1, 2, 16);  reshape_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f32[s72, 2, 16]" = reshape_2.view(-1, 2, 16);  reshape_2 = None
            return (view_3, view_5, view_6, view_4, all_reduce)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "f32[s72, 2, 16]", s72: "Sym(s72)", key_2: "f32[s72, 2, 16]", value: "f32[s72, 2, 16]", output_4: "f32[s72, 2, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_4, 'model.layers.0.attention.attn');  query_2 = key_2 = value = output_4 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_4: "f32[s72, 2, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_: "f32[64, 32]", l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_: "f32[64]", output: "f32[s72, 64]", l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_: "f32[256, 64]", l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_: "f32[64, 128]", l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_: "f32[64]", l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_: "f32[96, 64]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_: "f32[64, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "f32[s72, 32]" = output_4.view(-1, 32);  output_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f32[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_attention_modules_wo_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "f32[s72, 64]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "f32[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_);  l_self_modules_layers_modules_0_modules_ffn_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 64]" = all_reduce.to(torch.float32);  all_reduce = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 64]" = to + output;  to = output = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "f32[s72, 64]" = add.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-05;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 64]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "f32[s72, 64]" = mul.to(torch.float32);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "f32[s72, 64]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f32[s72, 256]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_0_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f32[s72, 128]" = linear_1[(Ellipsis, slice(None, 128, None))]
            silu: "f32[s72, 128]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "f32[s72, 128]" = linear_1[(Ellipsis, slice(128, None, None))];  linear_1 = None
            mul_2: "f32[s72, 128]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f32[s72, 64]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_0_modules_feed_forward_modules_w2_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "f32[s72, 64]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "f32[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_);  l_self_modules_layers_modules_1_modules_attention_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 64]" = all_reduce_1.to(torch.float32);  all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 64]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "f32[s72, 64]" = add_2.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 64]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-05;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 64]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "f32[s72, 64]" = mul_3.to(torch.float32);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "f32[s72, 64]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "f32[s72, 96]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_, None);  mul_4 = l_self_modules_layers_modules_1_modules_attention_modules_wqkv_parameters_weight_ = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:23 in buggy_split_qkv, code: qkv = qkv.view(-1, self.num_kv_heads, self.key_value_groups + 2, self.head_dim)
            view_1: "f32[s72, 2, 3, 16]" = linear_3.view(-1, 2, 3, 16);  linear_3 = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:24 in buggy_split_qkv, code: q, k, v = torch.split(qkv, [self.key_value_groups, 1, 1], dim=2)
            split = torch.functional.split(view_1, [1, 1, 1], dim = 2);  view_1 = None
            getitem_2: "f32[s72, 2, 1, 16]" = split[0]
            getitem_3: "f32[s72, 2, 1, 16]" = split[1]
            getitem_4: "f32[s72, 2, 1, 16]" = split[2];  split = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:25 in buggy_split_qkv, code: q = q.reshape(-1, self.q_size)
            reshape: "f32[s72, 32]" = getitem_2.reshape(-1, 32);  getitem_2 = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:26 in buggy_split_qkv, code: k = k.reshape(-1, self.kv_size)
            reshape_1: "f32[s72, 32]" = getitem_3.reshape(-1, 32);  getitem_3 = None
            
             # File: /data-1/anonymous/infercheck/scratch/repro_old_8017_internlm2_buggy_vllm.py:27 in buggy_split_qkv, code: v = v.reshape(-1, self.kv_size)
            reshape_2: "f32[s72, 32]" = getitem_4.reshape(-1, 32);  getitem_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "f32[s72, 16]" = l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_attention_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "f32[s72, 8]" = chunk[0]
            getitem_6: "f32[s72, 8]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_2: "f32[s72, 2, 16]" = reshape.view(s72, -1, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "f32[s72, 2, 16]" = view_2[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "f32[s72, 2, 0]" = view_2[(Ellipsis, slice(16, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "f32[s72, 1, 8]" = getitem_5.unsqueeze(-2)
            to_6: "f32[s72, 1, 8]" = unsqueeze.to(torch.float32);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "f32[s72, 1, 8]" = getitem_6.unsqueeze(-2)
            to_7: "f32[s72, 1, 8]" = unsqueeze_1.to(torch.float32);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "f32[s72, 2, 8]" = chunk_1[0]
            getitem_10: "f32[s72, 2, 8]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "f32[s72, 2, 8]" = getitem_9 * to_6
            mul_6: "f32[s72, 2, 8]" = getitem_10 * to_7
            sub: "f32[s72, 2, 8]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "f32[s72, 2, 8]" = getitem_10 * to_6;  getitem_10 = to_6 = None
            mul_8: "f32[s72, 2, 8]" = getitem_9 * to_7;  getitem_9 = to_7 = None
            add_4: "f32[s72, 2, 8]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "f32[s72, 2, 16]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "f32[s72, 2, 16]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape_3: "f32[s72, 32]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = reshape_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_3: "f32[s72, 2, 16]" = reshape_1.view(s72, -1, 16);  reshape_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "f32[s72, 2, 16]" = view_3[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "f32[s72, 2, 0]" = view_3[(Ellipsis, slice(16, None, None))];  view_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "f32[s72, 1, 8]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_8: "f32[s72, 1, 8]" = unsqueeze_2.to(torch.float32);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "f32[s72, 1, 8]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_9: "f32[s72, 1, 8]" = unsqueeze_3.to(torch.float32);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "f32[s72, 2, 8]" = chunk_2[0]
            getitem_14: "f32[s72, 2, 8]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "f32[s72, 2, 8]" = getitem_13 * to_8
            mul_10: "f32[s72, 2, 8]" = getitem_14 * to_9
            sub_1: "f32[s72, 2, 8]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "f32[s72, 2, 8]" = getitem_14 * to_8;  getitem_14 = to_8 = None
            mul_12: "f32[s72, 2, 8]" = getitem_13 * to_9;  getitem_13 = to_9 = None
            add_5: "f32[s72, 2, 8]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "f32[s72, 2, 16]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "f32[s72, 2, 16]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_4: "f32[s72, 32]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "f32[s72, 32]" = torch.empty(size_2, dtype = torch.float32, device = device(type='cuda', index=1));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_4: "f32[s72, 2, 16]" = reshape_3.view(-1, 2, 16);  reshape_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_5: "f32[s72, 2, 16]" = empty.view(-1, 2, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_6: "f32[s72, 2, 16]" = reshape_4.view(-1, 2, 16);  reshape_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_7: "f32[s72, 2, 16]" = reshape_2.view(-1, 2, 16);  reshape_2 = None
            return (view_4, view_6, view_7, view_5, to_4)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "f32[s72, 2, 16]", s72: "Sym(s72)", key_5: "f32[s72, 2, 16]", value_1: "f32[s72, 2, 16]", output_10: "f32[s72, 2, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_10, 'model.layers.1.attention.attn');  query_5 = key_5 = value_1 = output_10 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_10: "f32[s72, 2, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_: "f32[64, 32]", l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_: "f32[64]", residual_1: "f32[s72, 64]", l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_: "f32[256, 64]", l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_: "f32[64, 128]", l_self_modules_norm_parameters_weight_: "f32[64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "f32[s72, 32]" = output_10.view(-1, 32);  output_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "f32[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_attention_modules_wo_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce: "f32[s72, 64]" = torch.ops.vllm.all_reduce(linear, group_name = 'tp:0');  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "f32[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_);  l_self_modules_layers_modules_1_modules_ffn_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[s72, 64]" = all_reduce.to(torch.float32);  all_reduce = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[s72, 64]" = to + residual_1;  to = residual_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "f32[s72, 64]" = add.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = add.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[s72, 1]" = mean + 1e-05;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[s72, 64]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "f32[s72, 64]" = mul.to(torch.float32);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "f32[s72, 64]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "f32[s72, 256]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_1_modules_feed_forward_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "f32[s72, 128]" = linear_1[(Ellipsis, slice(None, 128, None))]
            silu: "f32[s72, 128]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "f32[s72, 128]" = linear_1[(Ellipsis, slice(128, None, None))];  linear_1 = None
            mul_2: "f32[s72, 128]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "f32[s72, 64]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_1_modules_feed_forward_modules_w2_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/distributed/parallel_state.py:500 in all_reduce, code: return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)
            all_reduce_1: "f32[s72, 64]" = torch.ops.vllm.all_reduce(linear_2, group_name = 'tp:0');  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "f32[64]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[s72, 64]" = all_reduce_1.to(torch.float32);  all_reduce_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[s72, 64]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "f32[s72, 64]" = add_2.to(torch.float32);  to_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 64]" = add_2.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-05;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[s72, 64]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "f32[s72, 64]" = mul_3.to(torch.float32);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "f32[s72, 64]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            return mul_4
            