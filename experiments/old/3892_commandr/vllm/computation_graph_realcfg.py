from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s72)", L_input_ids_: "i32[s72]", L_self_modules_embed_tokens_parameters_weight_: "bf16[50304, 32]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[8192, 8]", s80: "Sym(s72)", L_positions_: "i64[s72]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", L_self_modules_norm_parameters_weight_: "bf16[32]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_embed_tokens_parameters_weight_ = L_self_modules_embed_tokens_parameters_weight_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_embed_tokens_parameters_weight_, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  l_input_ids_ = l_self_modules_embed_tokens_parameters_weight_ = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4]
        getitem_5 = submod_0[5];  submod_0 = None
        submod_1 = self.submod_1(getitem, s72, getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, getitem_4, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, getitem_5, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_positions_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = getitem_4 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = getitem_5 = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_positions_ = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = None
        getitem_6 = submod_2[0]
        getitem_7 = submod_2[1]
        getitem_8 = submod_2[2]
        getitem_9 = submod_2[3]
        getitem_10 = submod_2[4]
        getitem_11 = submod_2[5];  submod_2 = None
        submod_3 = self.submod_3(getitem_6, s72, getitem_7, getitem_8, getitem_9);  getitem_6 = getitem_7 = getitem_8 = submod_3 = None
        submod_4 = self.submod_4(getitem_9, s72, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, getitem_10, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, getitem_11, l_self_modules_norm_parameters_weight_);  getitem_9 = s72 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = getitem_10 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = getitem_11 = l_self_modules_norm_parameters_weight_ = None
        return (submod_4,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s72]", s72: "Sym(s72)", l_self_modules_embed_tokens_parameters_weight_: "bf16[50304, 32]", l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[32]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[8192, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s72]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s72, 32]" = torch.nn.functional.embedding(long, l_self_modules_embed_tokens_parameters_weight_);  long = l_self_modules_embed_tokens_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:70 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 32]" = embedding.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:71 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim = True)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:72 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 32]" = to - mean
            pow_1: "f32[s72, 32]" = sub.pow(2);  sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:73 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + variance_epsilon)
            sub_1: "f32[s72, 32]" = to - mean;  to = mean = None
            add: "f32[s72, 1]" = mean_1 + 1e-05;  mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[s72, 32]" = sub_1 * rsqrt;  sub_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:74 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[32]" = l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_.to(torch.float32);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
            mul_1: "f32[s72, 32]" = to_1 * mul;  to_1 = mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:75 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "bf16[s72, 32]" = mul_1.to(torch.bfloat16);  mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 96]" = torch._C._nn.linear(to_2, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:226 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([32, 32, 32], dim = -1);  linear = None
            getitem: "bf16[s72, 32]" = split[0]
            getitem_1: "bf16[s72, 32]" = split[1]
            getitem_2: "bf16[s72, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_3: "bf16[s72, 4]" = chunk[0]
            getitem_4: "bf16[s72, 4]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view: "bf16[s72, 4, 8]" = getitem.view(s72, -1, 8);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_5: "bf16[s72, 4, 8]" = view[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_6: "bf16[s72, 4, 0]" = view[(Ellipsis, slice(8, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2)
            to_3: "bf16[s72, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2)
            to_4: "bf16[s72, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_7: "bf16[s72, 4, 4]" = getitem_5[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_8: "bf16[s72, 4, 4]" = getitem_5[(Ellipsis, slice(1, None, 2))];  getitem_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_2: "bf16[s72, 4, 4]" = getitem_7 * to_3
            mul_3: "bf16[s72, 4, 4]" = getitem_8 * to_4
            sub_2: "bf16[s72, 4, 4]" = mul_2 - mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_4: "bf16[s72, 4, 4]" = getitem_8 * to_3;  getitem_8 = to_3 = None
            mul_5: "bf16[s72, 4, 4]" = getitem_7 * to_4;  getitem_7 = to_4 = None
            add_1: "bf16[s72, 4, 4]" = mul_4 + mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s72, 4, 4, 2]" = torch.stack((sub_2, add_1), dim = -1);  sub_2 = add_1 = None
            flatten_1: "bf16[s72, 4, 8]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s72, 4, 8]" = torch.cat((flatten_1, getitem_6), dim = -1);  flatten_1 = getitem_6 = None
            reshape: "bf16[s72, 32]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 4, 8]" = getitem_1.view(s72, -1, 8);  getitem_1 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_9: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_10: "bf16[s72, 4, 0]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 4]" = getitem_3.unsqueeze(-2);  getitem_3 = None
            to_5: "bf16[s72, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 4]" = getitem_4.unsqueeze(-2);  getitem_4 = None
            to_6: "bf16[s72, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_11: "bf16[s72, 4, 4]" = getitem_9[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_12: "bf16[s72, 4, 4]" = getitem_9[(Ellipsis, slice(1, None, 2))];  getitem_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_6: "bf16[s72, 4, 4]" = getitem_11 * to_5
            mul_7: "bf16[s72, 4, 4]" = getitem_12 * to_6
            sub_3: "bf16[s72, 4, 4]" = mul_6 - mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_8: "bf16[s72, 4, 4]" = getitem_12 * to_5;  getitem_12 = to_5 = None
            mul_9: "bf16[s72, 4, 4]" = getitem_11 * to_6;  getitem_11 = to_6 = None
            add_2: "bf16[s72, 4, 4]" = mul_8 + mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s72, 4, 4, 2]" = torch.stack((sub_3, add_2), dim = -1);  sub_3 = add_2 = None
            flatten_2: "bf16[s72, 4, 8]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s72, 4, 8]" = torch.cat((flatten_2, getitem_10), dim = -1);  flatten_2 = getitem_10 = None
            reshape_1: "bf16[s72, 32]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 32]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s72, 4, 8]" = reshape.view(-1, 4, 8);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 8]" = empty.view(-1, 4, 8);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s72, 4, 8]" = reshape_1.view(-1, 4, 8);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 4, 8]" = getitem_2.view(-1, 4, 8);  getitem_2 = None
            return (view_2, view_4, view_5, view_3, to_2, embedding)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[s72, 4, 8]", s72: "Sym(s72)", key_2: "bf16[s72, 4, 8]", value: "bf16[s72, 4, 8]", output_3: "bf16[s72, 4, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'model.layers.0.self_attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[s72, 4, 8]", s72: "Sym(s72)", l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", hidden_states_3: "bf16[s72, 32]", l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", output_parallel: "bf16[s72, 32]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[32]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", l_positions_: "i64[s72]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[8192, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 32]" = output_3.view(-1, 32);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 32]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 128]" = torch._C._nn.linear(hidden_states_3, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  hidden_states_3 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 64]" = linear_1[(Ellipsis, slice(None, 64, None))]
            silu: "bf16[s72, 64]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 64]" = linear_1[(Ellipsis, slice(64, None, None))];  linear_1 = None
            mul: "bf16[s72, 64]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 32]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:274 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "bf16[s72, 32]" = output_parallel + linear;  output_parallel = linear = None
            add_1: "bf16[s72, 32]" = add + linear_2;  add = linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:70 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 32]" = add_1.to(torch.float32)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:71 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim = True)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:72 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 32]" = to - mean
            pow_1: "f32[s72, 32]" = sub.pow(2);  sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:73 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + variance_epsilon)
            sub_1: "f32[s72, 32]" = to - mean;  to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05;  mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2);  add_2 = None
            mul_1: "f32[s72, 32]" = sub_1 * rsqrt;  sub_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:74 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[32]" = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_.to(torch.float32);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
            mul_2: "f32[s72, 32]" = to_1 * mul_1;  to_1 = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:75 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "bf16[s72, 32]" = mul_2.to(torch.bfloat16);  mul_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s72, 96]" = torch._C._nn.linear(to_2, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, None);  l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:226 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([32, 32, 32], dim = -1);  linear_3 = None
            getitem_2: "bf16[s72, 32]" = split[0]
            getitem_3: "bf16[s72, 32]" = split[1]
            getitem_4: "bf16[s72, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:121 in forward_static, code: positions = positions.flatten()
            flatten: "i64[s72]" = l_positions_.flatten();  l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
            index_select: "bf16[s72, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(0, flatten);  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = flatten = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:124 in forward_static, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = index_select.chunk(2, dim = -1);  index_select = None
            getitem_5: "bf16[s72, 4]" = chunk[0]
            getitem_6: "bf16[s72, 4]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:126 in forward_static, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:127 in forward_static, code: query = query.view(num_tokens, -1, head_size)
            view_1: "bf16[s72, 4, 8]" = getitem_2.view(s72, -1, 8);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:128 in forward_static, code: query_rot = query[..., :rotary_dim]
            getitem_7: "bf16[s72, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:129 in forward_static, code: query_pass = query[..., rotary_dim:]
            getitem_8: "bf16[s72, 4, 0]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[s72, 1, 4]" = getitem_5.unsqueeze(-2)
            to_3: "bf16[s72, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[s72, 1, 4]" = getitem_6.unsqueeze(-2)
            to_4: "bf16[s72, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_9: "bf16[s72, 4, 4]" = getitem_7[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_10: "bf16[s72, 4, 4]" = getitem_7[(Ellipsis, slice(1, None, 2))];  getitem_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_3: "bf16[s72, 4, 4]" = getitem_9 * to_3
            mul_4: "bf16[s72, 4, 4]" = getitem_10 * to_4
            sub_2: "bf16[s72, 4, 4]" = mul_3 - mul_4;  mul_3 = mul_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_5: "bf16[s72, 4, 4]" = getitem_10 * to_3;  getitem_10 = to_3 = None
            mul_6: "bf16[s72, 4, 4]" = getitem_9 * to_4;  getitem_9 = to_4 = None
            add_3: "bf16[s72, 4, 4]" = mul_5 + mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack: "bf16[s72, 4, 4, 2]" = torch.stack((sub_2, add_3), dim = -1);  sub_2 = add_3 = None
            flatten_1: "bf16[s72, 4, 8]" = stack.flatten(-2);  stack = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat: "bf16[s72, 4, 8]" = torch.cat((flatten_1, getitem_8), dim = -1);  flatten_1 = getitem_8 = None
            reshape: "bf16[s72, 32]" = cat.reshape(size);  cat = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:140 in forward_static, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:141 in forward_static, code: key = key.view(num_tokens, -1, head_size)
            view_2: "bf16[s72, 4, 8]" = getitem_3.view(s72, -1, 8);  getitem_3 = s72 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:142 in forward_static, code: key_rot = key[..., :rotary_dim]
            getitem_11: "bf16[s72, 4, 8]" = view_2[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:143 in forward_static, code: key_pass = key[..., rotary_dim:]
            getitem_12: "bf16[s72, 4, 0]" = view_2[(Ellipsis, slice(8, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[s72, 1, 4]" = getitem_5.unsqueeze(-2);  getitem_5 = None
            to_5: "bf16[s72, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[s72, 1, 4]" = getitem_6.unsqueeze(-2);  getitem_6 = None
            to_6: "bf16[s72, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:166 in forward_static, code: x1 = x[..., ::2]
            getitem_13: "bf16[s72, 4, 4]" = getitem_11[(Ellipsis, slice(None, None, 2))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:167 in forward_static, code: x2 = x[..., 1::2]
            getitem_14: "bf16[s72, 4, 4]" = getitem_11[(Ellipsis, slice(1, None, 2))];  getitem_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_7: "bf16[s72, 4, 4]" = getitem_13 * to_5
            mul_8: "bf16[s72, 4, 4]" = getitem_14 * to_6
            sub_3: "bf16[s72, 4, 4]" = mul_7 - mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_9: "bf16[s72, 4, 4]" = getitem_14 * to_5;  getitem_14 = to_5 = None
            mul_10: "bf16[s72, 4, 4]" = getitem_13 * to_6;  getitem_13 = to_6 = None
            add_4: "bf16[s72, 4, 4]" = mul_9 + mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:175 in forward_static, code: output = torch.stack((o1, o2), dim=-1).flatten(-2)
            stack_1: "bf16[s72, 4, 4, 2]" = torch.stack((sub_3, add_4), dim = -1);  sub_3 = add_4 = None
            flatten_2: "bf16[s72, 4, 8]" = stack_1.flatten(-2);  stack_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/base.py:150 in forward_static, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_1: "bf16[s72, 4, 8]" = torch.cat((flatten_2, getitem_12), dim = -1);  flatten_2 = getitem_12 = None
            reshape_1: "bf16[s72, 32]" = cat_1.reshape(size_1);  cat_1 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s72, 32]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[s72, 4, 8]" = reshape.view(-1, 4, 8);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[s72, 4, 8]" = empty.view(-1, 4, 8);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[s72, 4, 8]" = reshape_1.view(-1, 4, 8);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[s72, 4, 8]" = getitem_4.view(-1, 4, 8);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_2, add_1)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[s72, 4, 8]", s72: "Sym(s72)", key_5: "bf16[s72, 4, 8]", value_1: "bf16[s72, 4, 8]", output_7: "bf16[s72, 4, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'model.layers.1.self_attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[s72, 4, 8]", s72: "Sym(s72)", l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", hidden_states_8: "bf16[s72, 32]", l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", hidden_states_4: "bf16[s72, 32]", l_self_modules_norm_parameters_weight_: "bf16[32]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s72, 32]" = output_7.view(-1, 32);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s72, 32]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s72, 128]" = torch._C._nn.linear(hidden_states_8, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  hidden_states_8 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[s72, 64]" = linear_1[(Ellipsis, slice(None, 64, None))]
            silu: "bf16[s72, 64]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[s72, 64]" = linear_1[(Ellipsis, slice(64, None, None))];  linear_1 = None
            mul: "bf16[s72, 64]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s72, 32]" = torch._C._nn.linear(mul, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:274 in forward, code: hidden_states = residual + hidden_states_attention + hidden_states_mlp
            add: "bf16[s72, 32]" = hidden_states_4 + linear;  hidden_states_4 = linear = None
            add_1: "bf16[s72, 32]" = add + linear_2;  add = linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:70 in layer_norm_func, code: hidden_states = hidden_states.to(torch.float32)
            to: "f32[s72, 32]" = add_1.to(torch.float32);  add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:71 in layer_norm_func, code: mean = hidden_states.mean(-1, keepdim=True)
            mean: "f32[s72, 1]" = to.mean(-1, keepdim = True)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:72 in layer_norm_func, code: variance = (hidden_states - mean).pow(2).mean(-1, keepdim=True)
            sub: "f32[s72, 32]" = to - mean
            pow_1: "f32[s72, 32]" = sub.pow(2);  sub = None
            mean_1: "f32[s72, 1]" = pow_1.mean(-1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:73 in layer_norm_func, code: hidden_states = (hidden_states - mean) * torch.rsqrt(variance + variance_epsilon)
            sub_1: "f32[s72, 32]" = to - mean;  to = mean = None
            add_2: "f32[s72, 1]" = mean_1 + 1e-05;  mean_1 = None
            rsqrt: "f32[s72, 1]" = torch.rsqrt(add_2);  add_2 = None
            mul_1: "f32[s72, 32]" = sub_1 * rsqrt;  sub_1 = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:74 in layer_norm_func, code: hidden_states = weight.to(torch.float32) * hidden_states
            to_1: "f32[32]" = l_self_modules_norm_parameters_weight_.to(torch.float32);  l_self_modules_norm_parameters_weight_ = None
            mul_2: "f32[s72, 32]" = to_1 * mul_1;  to_1 = mul_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/commandr.py:75 in layer_norm_func, code: return hidden_states.to(input_dtype)
            to_2: "bf16[s72, 32]" = mul_2.to(torch.bfloat16);  mul_2 = None
            return to_2
            