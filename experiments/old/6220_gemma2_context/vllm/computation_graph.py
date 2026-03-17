from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_embed_tokens_parameters_weight_: "bf16[1024, 64]", L_self_buffers_normalizer_: "bf16[]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[128, 64]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32, 16]", s80: "Sym(s72)", L_positions_: "i64[s72]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[64, 64]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[256, 64]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[64, 128]", L_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[128, 64]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[64, 64]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_: "bf16[64]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[256, 64]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[64, 128]", L_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_: "bf16[64]", L_self_modules_norm_parameters_weight_: "bf16[64]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_self_buffers_normalizer_ = L_self_buffers_normalizer_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_embed_tokens_parameters_weight_, l_self_buffers_normalizer_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = l_self_buffers_normalizer_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_, getitem_4, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_ = getitem_4 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_positions_ = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8);  getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_, getitem_9, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_, l_self_modules_norm_parameters_weight_);  getitem_8 = s72 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_ = getitem_9 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_ = l_self_modules_norm_parameters_weight_ = None
        return (submod_4,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_embed_tokens_parameters_weight_: "bf16[1024, 64]", l_self_buffers_normalizer_: "bf16[]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[128, 64]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s72, 64]" = torch.nn.functional.embedding(long, l_self_modules_embed_tokens_parameters_weight_);  long = l_self_modules_embed_tokens_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gemma2.py:304 in forward, code: hidden_states *= self.normalizer
            embedding *= l_self_buffers_normalizer_;  imul: "bf16[s72, 64]" = embedding;  embedding = l_self_buffers_normalizer_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_1: "f32[s72, 64]" = imul.float()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = float_1.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[s72, 64]" = float_1 * rsqrt;  float_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_2: "f32[64]" = _get_data_attr.float();  _get_data_attr = None
            add_1: "f32[64]" = 1.0 + float_2;  float_2 = None
            mul_1: "f32[s72, 64]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to: "bf16[s72, 64]" = mul_1.to(torch.bfloat16);  mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 128]" = torch._C._nn.linear(to, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  to = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gemma2.py:182 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([64, 32, 32], dim = -1);  linear = None
            getitem: "bf16[s72, 64]" = split[0]
            getitem_1: "bf16[s72, 32]" = split[1]
            getitem_2: "bf16[s72, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 16]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 8]" = chunk[0]
            getitem_4: "bf16[s72, 8]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view: "bf16[s72, 4, 16]" = getitem.view(s72, -1, 16);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 4, 16]" = view[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 4, 0]" = view[(Ellipsis, slice(16, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 8]" = getitem_3.unsqueeze(-2)
            to_1: "bf16[s72, 1, 8]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 8]" = getitem_4.unsqueeze(-2)
            to_2: "bf16[s72, 1, 8]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_5, 2, dim = -1);  getitem_5 = None
            getitem_7: "bf16[s72, 4, 8]" = chunk_1[0]
            getitem_8: "bf16[s72, 4, 8]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_2: "bf16[s72, 4, 8]" = getitem_7 * to_1
            mul_3: "bf16[s72, 4, 8]" = getitem_8 * to_2
            sub: "bf16[s72, 4, 8]" = mul_2 - mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_4: "bf16[s72, 4, 8]" = getitem_8 * to_1;  getitem_8 = to_1 = None
            mul_5: "bf16[s72, 4, 8]" = getitem_7 * to_2;  getitem_7 = to_2 = None
            add_2: "bf16[s72, 4, 8]" = mul_4 + mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 4, 16]" = torch.cat((sub, add_2), dim = -1);  sub = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 4, 16]" = torch.cat((cat, getitem_6), dim = -1);  cat = getitem_6 = None
            reshape: "bf16[s72, 64]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 2, 16]" = getitem_1.view(s72, -1, 16);  getitem_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 2, 16]" = view_1[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 2, 0]" = view_1[(Ellipsis, slice(16, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 8]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_3: "bf16[s72, 1, 8]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 8]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_4: "bf16[s72, 1, 8]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_9, 2, dim = -1);  getitem_9 = None
            getitem_11: "bf16[s72, 2, 8]" = chunk_2[0]
            getitem_12: "bf16[s72, 2, 8]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_6: "bf16[s72, 2, 8]" = getitem_11 * to_3
            mul_7: "bf16[s72, 2, 8]" = getitem_12 * to_4
            sub_1: "bf16[s72, 2, 8]" = mul_6 - mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_8: "bf16[s72, 2, 8]" = getitem_12 * to_3;  getitem_12 = to_3 = None
            mul_9: "bf16[s72, 2, 8]" = getitem_11 * to_4;  getitem_11 = to_4 = None
            add_3: "bf16[s72, 2, 8]" = mul_8 + mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 16]" = torch.cat((sub_1, add_3), dim = -1);  sub_1 = add_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 16]" = torch.cat((cat_2, getitem_10), dim = -1);  cat_2 = getitem_10 = None
            reshape_1: "bf16[s72, 32]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 64]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s72, 4, 16]" = reshape.view(-1, 4, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 16]" = empty.view(-1, 4, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s72, 2, 16]" = reshape_1.view(-1, 2, 16);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 16]" = getitem_2.view(-1, 2, 16);  getitem_2 = None
            return (view_2, view_4, view_5, view_3, imul)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[s72, 4, 16]", s72: "Sym(s72)", key_2: "bf16[s72, 2, 16]", value: "bf16[s72, 2, 16]", output_3: "bf16[s72, 4, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'model.layers.0.self_attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s72, 4, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[64, 64]", l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_: "bf16[64]", hidden_states: "bf16[s72, 64]", l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[256, 64]", l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[64, 128]", l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[128, 64]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[32, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 64]" = output_3.view(-1, 64);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_1: "f32[s72, 64]" = linear.float();  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = float_1.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[s72, 64]" = float_1 * rsqrt;  float_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_2: "f32[64]" = _get_data_attr.float();  _get_data_attr = None
            add_1: "f32[64]" = 1.0 + float_2;  float_2 = None
            mul_1: "f32[s72, 64]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to: "bf16[s72, 64]" = mul_1.to(torch.bfloat16);  mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_1: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_pre_feedforward_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:287 in forward_static, code: else x + residual
            add_2: "bf16[s72, 64]" = to + hidden_states;  to = hidden_states = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_3: "f32[s72, 64]" = add_2.float()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 64]" = float_3.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_2: "f32[s72, 64]" = float_3 * rsqrt_1;  float_3 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_4: "f32[64]" = _get_data_attr_1.float();  _get_data_attr_1 = None
            add_4: "f32[64]" = 1.0 + float_4;  float_4 = None
            mul_3: "f32[s72, 64]" = mul_2 * add_4;  mul_2 = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_1: "bf16[s72, 64]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 256]" = torch._C._nn.linear(to_1, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  to_1 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:240 in forward_native, code: return F.gelu(x[..., :d], approximate=approximate) * x[..., d:]
            getitem: "bf16[s72, 128]" = linear_1[(Ellipsis, slice(None, 128, None))]
            gelu: "bf16[s72, 128]" = torch._C._nn.gelu(getitem, approximate = 'tanh');  getitem = None
            getitem_1: "bf16[s72, 128]" = linear_1[(Ellipsis, slice(128, None, None))];  linear_1 = None
            mul_4: "bf16[s72, 128]" = gelu * getitem_1;  gelu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 64]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_4 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_2: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_post_feedforward_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_5: "f32[s72, 64]" = linear_2.float();  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_3: "f32[s72, 64]" = float_5.pow(2)
            mean_2: "f32[s72, 1]" = pow_3.mean(dim = -1, keepdim = True);  pow_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_5: "f32[s72, 1]" = mean_2 + 1e-06;  mean_2 = None
            rsqrt_2: "f32[s72, 1]" = torch.rsqrt(add_5);  add_5 = None
            mul_5: "f32[s72, 64]" = float_5 * rsqrt_2;  float_5 = rsqrt_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_6: "f32[64]" = _get_data_attr_2.float();  _get_data_attr_2 = None
            add_6: "f32[64]" = 1.0 + float_6;  float_6 = None
            mul_6: "f32[s72, 64]" = mul_5 * add_6;  mul_5 = add_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 64]" = mul_6.to(torch.bfloat16);  mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_3: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:287 in forward_static, code: else x + residual
            add_7: "bf16[s72, 64]" = to_2 + add_2;  to_2 = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_7: "f32[s72, 64]" = add_7.float()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_4: "f32[s72, 64]" = float_7.pow(2)
            mean_3: "f32[s72, 1]" = pow_4.mean(dim = -1, keepdim = True);  pow_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_8: "f32[s72, 1]" = mean_3 + 1e-06;  mean_3 = None
            rsqrt_3: "f32[s72, 1]" = torch.rsqrt(add_8);  add_8 = None
            mul_7: "f32[s72, 64]" = float_7 * rsqrt_3;  float_7 = rsqrt_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_8: "f32[64]" = _get_data_attr_3.float();  _get_data_attr_3 = None
            add_9: "f32[64]" = 1.0 + float_8;  float_8 = None
            mul_8: "f32[s72, 64]" = mul_7 * add_9;  mul_7 = add_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_3: "bf16[s72, 64]" = mul_8.to(torch.bfloat16);  mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 128]" = torch._C._nn.linear(to_3, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  to_3 = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gemma2.py:182 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([64, 32, 32], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 64]" = split[0]
            getitem_3: "bf16[s72, 32]" = split[1]
            getitem_4: "bf16[s72, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 16]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 8]" = chunk[0]
            getitem_6: "bf16[s72, 8]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 4, 16]" = getitem_2.view(s72, -1, 16);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 4, 16]" = view_1[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 4, 0]" = view_1[(Ellipsis, slice(16, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 8]" = getitem_5.unsqueeze(-2)
            to_4: "bf16[s72, 1, 8]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 8]" = getitem_6.unsqueeze(-2)
            to_5: "bf16[s72, 1, 8]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_7, 2, dim = -1);  getitem_7 = None
            getitem_9: "bf16[s72, 4, 8]" = chunk_1[0]
            getitem_10: "bf16[s72, 4, 8]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[s72, 4, 8]" = getitem_9 * to_4
            mul_10: "bf16[s72, 4, 8]" = getitem_10 * to_5
            sub: "bf16[s72, 4, 8]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[s72, 4, 8]" = getitem_10 * to_4;  getitem_10 = to_4 = None
            mul_12: "bf16[s72, 4, 8]" = getitem_9 * to_5;  getitem_9 = to_5 = None
            add_10: "bf16[s72, 4, 8]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat: "bf16[s72, 4, 16]" = torch.cat((sub, add_10), dim = -1);  sub = add_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_1: "bf16[s72, 4, 16]" = torch.cat((cat, getitem_8), dim = -1);  cat = getitem_8 = None
            reshape: "bf16[s72, 64]" = cat_1.reshape(size);  cat_1 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 2, 16]" = getitem_3.view(s72, -1, 16);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 2, 16]" = view_2[(Ellipsis, slice(None, 16, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 2, 0]" = view_2[(Ellipsis, slice(16, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 8]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_6: "bf16[s72, 1, 8]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 8]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_7: "bf16[s72, 1, 8]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_11, 2, dim = -1);  getitem_11 = None
            getitem_13: "bf16[s72, 2, 8]" = chunk_2[0]
            getitem_14: "bf16[s72, 2, 8]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_13: "bf16[s72, 2, 8]" = getitem_13 * to_6
            mul_14: "bf16[s72, 2, 8]" = getitem_14 * to_7
            sub_1: "bf16[s72, 2, 8]" = mul_13 - mul_14;  mul_13 = mul_14 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_15: "bf16[s72, 2, 8]" = getitem_14 * to_6;  getitem_14 = to_6 = None
            mul_16: "bf16[s72, 2, 8]" = getitem_13 * to_7;  getitem_13 = to_7 = None
            add_11: "bf16[s72, 2, 8]" = mul_15 + mul_16;  mul_15 = mul_16 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[s72, 2, 16]" = torch.cat((sub_1, add_11), dim = -1);  sub_1 = add_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_3: "bf16[s72, 2, 16]" = torch.cat((cat_2, getitem_12), dim = -1);  cat_2 = getitem_12 = None
            reshape_1: "bf16[s72, 32]" = cat_3.reshape(size_1);  cat_3 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 64]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 16]" = reshape.view(-1, 4, 16);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 4, 16]" = empty.view(-1, 4, 16);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 2, 16]" = reshape_1.view(-1, 2, 16);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 2, 16]" = getitem_4.view(-1, 2, 16);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, add_7)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[s72, 4, 16]", s72: "Sym(s72)", key_5: "bf16[s72, 2, 16]", value_1: "bf16[s72, 2, 16]", output_7: "bf16[s72, 4, 16]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'model.layers.1.self_attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s72, 4, 16]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[64, 64]", l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[64]", l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_: "bf16[64]", x_18: "bf16[s72, 64]", l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[256, 64]", l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[64, 128]", l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_: "bf16[64]", l_self_modules_norm_parameters_weight_: "bf16[64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 64]" = output_7.view(-1, 64);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 64]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_1: "f32[s72, 64]" = linear.float();  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[s72, 64]" = float_1.pow(2)
            mean: "f32[s72, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add: "f32[s72, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[s72, 64]" = float_1 * rsqrt;  float_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_2: "f32[64]" = _get_data_attr.float();  _get_data_attr = None
            add_1: "f32[64]" = 1.0 + float_2;  float_2 = None
            mul_1: "f32[s72, 64]" = mul * add_1;  mul = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to: "bf16[s72, 64]" = mul_1.to(torch.bfloat16);  mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_1: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_pre_feedforward_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:287 in forward_static, code: else x + residual
            add_2: "bf16[s72, 64]" = to + x_18;  to = x_18 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_3: "f32[s72, 64]" = add_2.float()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[s72, 64]" = float_3.pow(2)
            mean_1: "f32[s72, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[s72, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[s72, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_2: "f32[s72, 64]" = float_3 * rsqrt_1;  float_3 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_4: "f32[64]" = _get_data_attr_1.float();  _get_data_attr_1 = None
            add_4: "f32[64]" = 1.0 + float_4;  float_4 = None
            mul_3: "f32[s72, 64]" = mul_2 * add_4;  mul_2 = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_1: "bf16[s72, 64]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 256]" = torch._C._nn.linear(to_1, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  to_1 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:240 in forward_native, code: return F.gelu(x[..., :d], approximate=approximate) * x[..., d:]
            getitem: "bf16[s72, 128]" = linear_1[(Ellipsis, slice(None, 128, None))]
            gelu: "bf16[s72, 128]" = torch._C._nn.gelu(getitem, approximate = 'tanh');  getitem = None
            getitem_1: "bf16[s72, 128]" = linear_1[(Ellipsis, slice(128, None, None))];  linear_1 = None
            mul_4: "bf16[s72, 128]" = gelu * getitem_1;  gelu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 64]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_4 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_2: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_post_feedforward_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_5: "f32[s72, 64]" = linear_2.float();  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_3: "f32[s72, 64]" = float_5.pow(2)
            mean_2: "f32[s72, 1]" = pow_3.mean(dim = -1, keepdim = True);  pow_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_5: "f32[s72, 1]" = mean_2 + 1e-06;  mean_2 = None
            rsqrt_2: "f32[s72, 1]" = torch.rsqrt(add_5);  add_5 = None
            mul_5: "f32[s72, 64]" = float_5 * rsqrt_2;  float_5 = rsqrt_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_6: "f32[64]" = _get_data_attr_2.float();  _get_data_attr_2 = None
            add_6: "f32[64]" = 1.0 + float_6;  float_6 = None
            mul_6: "f32[s72, 64]" = mul_5 * add_6;  mul_5 = add_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[s72, 64]" = mul_6.to(torch.bfloat16);  mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:306 in forward_native, code: return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)
            _get_data_attr_3: "bf16[64]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:287 in forward_static, code: else x + residual
            add_7: "bf16[s72, 64]" = to_2 + add_2;  to_2 = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:291 in forward_static, code: x = x.float()
            float_7: "f32[s72, 64]" = add_7.float();  add_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:292 in forward_static, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
            pow_4: "f32[s72, 64]" = float_7.pow(2)
            mean_3: "f32[s72, 1]" = pow_4.mean(dim = -1, keepdim = True);  pow_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:293 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_8: "f32[s72, 1]" = mean_3 + 1e-06;  mean_3 = None
            rsqrt_3: "f32[s72, 1]" = torch.rsqrt(add_8);  add_8 = None
            mul_7: "f32[s72, 64]" = float_7 * rsqrt_3;  float_7 = rsqrt_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:296 in forward_static, code: x = x * (1.0 + weight.float())
            float_8: "f32[64]" = _get_data_attr_3.float();  _get_data_attr_3 = None
            add_9: "f32[64]" = 1.0 + float_8;  float_8 = None
            mul_8: "f32[s72, 64]" = mul_7 * add_9;  mul_7 = add_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:297 in forward_static, code: x = x.to(orig_dtype)
            to_3: "bf16[s72, 64]" = mul_8.to(torch.bfloat16);  mul_8 = None
            return to_3
            