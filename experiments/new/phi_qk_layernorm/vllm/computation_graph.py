from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_embed_tokens_parameters_weight_: "bf16[64, 64]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[192]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[192, 64]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[64, 8]", s80: "Sym(s72)", L_positions_: "i64[s72]", L_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_: "bf16[64, 64]", L_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_: "bf16[128]", L_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_: "bf16[128, 64]", L_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_: "bf16[64, 128]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[192]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[192, 64]", L_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_: "bf16[64, 64]", L_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_: "bf16[128]", L_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_: "bf16[128, 64]", L_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_: "bf16[64]", L_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_: "bf16[64, 128]", L_self_modules_final_layernorm_parameters_weight_: "bf16[64]", L_self_modules_final_layernorm_parameters_bias_: "bf16[64]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = L_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_
        l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = L_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_
        l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_
        l_self_modules_final_layernorm_parameters_weight_ = L_self_modules_final_layernorm_parameters_weight_
        l_self_modules_final_layernorm_parameters_bias_ = L_self_modules_final_layernorm_parameters_bias_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_embed_tokens_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        getitem_5 = submod_0[5];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_, getitem_4, l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_, l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_, getitem_5, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_ = getitem_4 = l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = getitem_5 = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = l_positions_ = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = None
        getitem_6 = submod_2[0]
        getitem_7 = submod_2[1]
        getitem_8 = submod_2[2]
        getitem_9 = submod_2[3]
        getitem_10 = submod_2[4]
        getitem_11 = submod_2[5];  submod_2 = None
        submod_3 = self.submod_3(getitem_6, s72, getitem_7, getitem_8, getitem_9);  getitem_6 = getitem_7 = getitem_8 = submod_3 = None
        submod_4 = self.submod_4(getitem_9, s72, l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_, getitem_10, l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_, l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_, getitem_11, l_self_modules_final_layernorm_parameters_weight_, l_self_modules_final_layernorm_parameters_bias_);  getitem_9 = s72 = l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_ = getitem_10 = l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = getitem_11 = l_self_modules_final_layernorm_parameters_weight_ = l_self_modules_final_layernorm_parameters_bias_ = None
        return (submod_4,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_embed_tokens_parameters_weight_: "bf16[64, 64]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_: "bf16[64]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[192, 64]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[192]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[64, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s72, 64]" = torch.nn.functional.embedding(long, l_self_modules_embed_tokens_parameters_weight_);  long = l_self_modules_embed_tokens_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:196 in forward, code: hidden_states = self.input_layernorm(hidden_states)
            layer_norm: "bf16[s72, 64]" = torch.nn.functional.layer_norm(embedding, (64,), l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 192]" = torch._C._nn.linear(layer_norm, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_);  l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:133 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear.chunk(chunks = 3, dim = -1);  linear = None
            getitem: "bf16[s72, 64]" = chunk[0]
            getitem_1: "bf16[s72, 64]" = chunk[1]
            getitem_2: "bf16[s72, 64]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 4]" = chunk_1[0]
            getitem_4: "bf16[s72, 4]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view: "bf16[s72, 4, 16]" = getitem.view(s72, -1, 16);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 4, 8]" = view[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 4, 8]" = view[(Ellipsis, slice(8, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2)
            to: "bf16[s72, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s72, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "bf16[s72, 4, 4]" = chunk_2[0]
            getitem_8: "bf16[s72, 4, 4]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul: "bf16[s72, 4, 4]" = getitem_7 * to
            mul_1: "bf16[s72, 4, 4]" = getitem_8 * to_1
            sub: "bf16[s72, 4, 4]" = mul - mul_1;  mul = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_2: "bf16[s72, 4, 4]" = getitem_8 * to;  getitem_8 = to = None
            mul_3: "bf16[s72, 4, 4]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add: "bf16[s72, 4, 4]" = mul_2 + mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 4, 8]" = torch.cat((sub, add), dim = -1);  sub = add = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 4, 16]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape: "bf16[s72, 64]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 4, 16]" = getitem_1.view(s72, -1, 16);  getitem_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s72, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s72, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_3 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "bf16[s72, 4, 4]" = chunk_3[0]
            getitem_12: "bf16[s72, 4, 4]" = chunk_3[1];  chunk_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s72, 4, 4]" = getitem_11 * to_2
            mul_5: "bf16[s72, 4, 4]" = getitem_12 * to_3
            sub_1: "bf16[s72, 4, 4]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s72, 4, 4]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_7: "bf16[s72, 4, 4]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_1: "bf16[s72, 4, 4]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 4, 8]" = torch.cat((sub_1, add_1), dim = -1);  sub_1 = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 4, 16]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_1: "bf16[s72, 64]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 64]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s72, 4, 16]" = reshape.view(-1, 4, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 16]" = empty.view(-1, 4, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s72, 4, 16]" = reshape_1.view(-1, 4, 16);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 4, 16]" = getitem_2.view(-1, 4, 16);  getitem_2 = None
            return (view_2, view_4, view_5, view_3, layer_norm, embedding)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[s72, 4, 16]", s72: "Sym(s72)", key_2: "bf16[s72, 4, 16]", value: "bf16[s72, 4, 16]", output_3: "bf16[s72, 4, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'model.layers.0.self_attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s72, 4, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_: "bf16[64, 64]", l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_: "bf16[64]", hidden_states: "bf16[s72, 64]", l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_: "bf16[128, 64]", l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_: "bf16[128]", l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_: "bf16[64, 128]", l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_: "bf16[64]", output_parallel: "bf16[s72, 64]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_: "bf16[64]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[192, 64]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[192]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[64, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 64]" = output_3.view(-1, 64);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_dense_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 128]" = torch._C._nn.linear(hidden_states, l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_);  hidden_states = l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_fc1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s72, 128]" = 0.5 * linear_1
            pow_1: "bf16[s72, 128]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s72, 128]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s72, 128]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s72, 128]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s72, 128]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s72, 128]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s72, 128]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 64]" = torch._C._nn.linear(mul_3, l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_);  mul_3 = l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_fc2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:202 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
            add_2: "bf16[s72, 64]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s72, 64]" = add_2 + output_parallel;  add_2 = output_parallel = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:196 in forward, code: hidden_states = self.input_layernorm(hidden_states)
            layer_norm: "bf16[s72, 64]" = torch.nn.functional.layer_norm(add_3, (64,), l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_, 1e-05);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 192]" = torch._C._nn.linear(layer_norm, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_);  l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:133 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s72, 64]" = chunk[0]
            getitem_1: "bf16[s72, 64]" = chunk[1]
            getitem_2: "bf16[s72, 64]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk_1 = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 4]" = chunk_1[0]
            getitem_4: "bf16[s72, 4]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 4, 16]" = getitem.view(s72, -1, 16);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2)
            to: "bf16[s72, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2)
            to_1: "bf16[s72, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "bf16[s72, 4, 4]" = chunk_2[0]
            getitem_8: "bf16[s72, 4, 4]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_4: "bf16[s72, 4, 4]" = getitem_7 * to
            mul_5: "bf16[s72, 4, 4]" = getitem_8 * to_1
            sub: "bf16[s72, 4, 4]" = mul_4 - mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_6: "bf16[s72, 4, 4]" = getitem_8 * to;  getitem_8 = to = None
            mul_7: "bf16[s72, 4, 4]" = getitem_7 * to_1;  getitem_7 = to_1 = None
            add_4: "bf16[s72, 4, 4]" = mul_6 + mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 4, 8]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 4, 16]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape: "bf16[s72, 64]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 4, 16]" = getitem_1.view(s72, -1, 16);  getitem_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 4, 8]" = view_2[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 4, 8]" = view_2[(Ellipsis, slice(8, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_2: "bf16[s72, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_3: "bf16[s72, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_3 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "bf16[s72, 4, 4]" = chunk_3[0]
            getitem_12: "bf16[s72, 4, 4]" = chunk_3[1];  chunk_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_8: "bf16[s72, 4, 4]" = getitem_11 * to_2
            mul_9: "bf16[s72, 4, 4]" = getitem_12 * to_3
            sub_1: "bf16[s72, 4, 4]" = mul_8 - mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_10: "bf16[s72, 4, 4]" = getitem_12 * to_2;  getitem_12 = to_2 = None
            mul_11: "bf16[s72, 4, 4]" = getitem_11 * to_3;  getitem_11 = to_3 = None
            add_5: "bf16[s72, 4, 4]" = mul_10 + mul_11;  mul_10 = mul_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 4, 8]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 4, 16]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_1: "bf16[s72, 64]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 64]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 16]" = reshape.view(-1, 4, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 4, 16]" = empty.view(-1, 4, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 4, 16]" = reshape_1.view(-1, 4, 16);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 4, 16]" = getitem_2.view(-1, 4, 16);  getitem_2 = None
            return (view_3, view_5, view_6, view_4, layer_norm, add_3)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[s72, 4, 16]", s72: "Sym(s72)", key_5: "bf16[s72, 4, 16]", value_1: "bf16[s72, 4, 16]", output_7: "bf16[s72, 4, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'model.layers.1.self_attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s72, 4, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_: "bf16[64, 64]", l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_: "bf16[64]", hidden_states_3: "bf16[s72, 64]", l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_: "bf16[128, 64]", l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_: "bf16[128]", l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_: "bf16[64, 128]", l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_: "bf16[64]", hidden_states_2: "bf16[s72, 64]", l_self_modules_final_layernorm_parameters_weight_: "bf16[64]", l_self_modules_final_layernorm_parameters_bias_: "bf16[64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 64]" = output_7.view(-1, 64);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_dense_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 128]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_);  hidden_states_3 = l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_fc1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s72, 128]" = 0.5 * linear_1
            pow_1: "bf16[s72, 128]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s72, 128]" = 0.044715 * pow_1;  pow_1 = None
            add: "bf16[s72, 128]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s72, 128]" = 0.7978845608028654 * add;  add = None
            tanh: "bf16[s72, 128]" = torch.tanh(mul_2);  mul_2 = None
            add_1: "bf16[s72, 128]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s72, 128]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 64]" = torch._C._nn.linear(mul_3, l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_);  mul_3 = l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_fc2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:202 in forward, code: hidden_states = attn_outputs + feed_forward_hidden_states + residual
            add_2: "bf16[s72, 64]" = linear + linear_2;  linear = linear_2 = None
            add_3: "bf16[s72, 64]" = add_2 + hidden_states_2;  add_2 = hidden_states_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/phi.py:256 in forward, code: hidden_states = self.final_layernorm(hidden_states)
            layer_norm: "bf16[s72, 64]" = torch.nn.functional.layer_norm(add_3, (64,), l_self_modules_final_layernorm_parameters_weight_, l_self_modules_final_layernorm_parameters_bias_, 1e-05);  add_3 = l_self_modules_final_layernorm_parameters_weight_ = l_self_modules_final_layernorm_parameters_bias_ = None
            return layer_norm
            