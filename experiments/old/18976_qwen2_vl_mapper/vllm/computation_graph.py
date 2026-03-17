from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, L_inputs_embeds_: "bf16[5, 32]", L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[96]", L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", L_positions_: "i64[3, 5]", L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[256, 8]", L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[96]", L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[32]", L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", L_self_modules_norm_parameters_weight_: "bf16[32]"):
        l_inputs_embeds_ = L_inputs_embeds_
        l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_positions_ = L_positions_
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = L_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_
        l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_
        l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = L_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_
        l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = L_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_
        l_self_modules_norm_parameters_weight_ = L_self_modules_norm_parameters_weight_
        
        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_, l_inputs_embeds_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_, l_positions_);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
        getitem = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3];  submod_0 = None
        submod_1 = self.submod_1(getitem,  getitem_1, getitem_2, getitem_3);  getitem = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_, l_inputs_embeds_, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_, l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_, l_positions_);  getitem_3 = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = l_inputs_embeds_ = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = l_positions_ = None
        getitem_4 = submod_2[0]
        getitem_5 = submod_2[1]
        getitem_6 = submod_2[2]
        getitem_7 = submod_2[3]
        getitem_8 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_4,  getitem_5, getitem_6, getitem_7);  getitem_4 = getitem_5 = getitem_6 = submod_3 = None
        submod_4 = self.submod_4(getitem_7, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_, getitem_8, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, l_self_modules_norm_parameters_weight_);  getitem_7 = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = getitem_8 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = l_self_modules_norm_parameters_weight_ = None
        return (submod_4,)
        
    class submod_0(torch.nn.Module):
        def forward(self, l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_: "bf16[32]", l_inputs_embeds_: "bf16[5, 32]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[96]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[256, 8]", l_positions_: "i64[3, 5]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[32]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[5, 32]" = l_inputs_embeds_.to(torch.float32);  l_inputs_embeds_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[5, 32]" = to.pow(2)
            mean: "f32[5, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add: "f32[5, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[5, 1]" = torch.rsqrt(add);  add = None
            mul: "f32[5, 32]" = to * rsqrt;  to = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_1: "bf16[5, 32]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[5, 32]" = to_1 * _get_data_attr;  to_1 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[5, 96]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_1 = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_0_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear.split([32, 32, 32], dim = -1);  linear = None
            getitem: "bf16[5, 32]" = split[0]
            getitem_1: "bf16[5, 32]" = split[1]
            getitem_2: "bf16[5, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:282 in forward_native, code: cos_sin = self.cos_sin_cache[positions]
            getitem_3: "bf16[3, 5, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_[l_positions_];  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:283 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = getitem_3.chunk(2, dim = -1);  getitem_3 = None
            getitem_4: "bf16[3, 5, 4]" = chunk[0]
            getitem_5: "bf16[3, 5, 4]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:291 in forward_native, code: [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
            split_1 = getitem_4.split([2, 1, 1], dim = -1);  getitem_4 = None
            getitem_6: "bf16[3, 5, 2]" = split_1[0]
            getitem_7: "bf16[3, 5, 1]" = split_1[1]
            getitem_8: "bf16[3, 5, 1]" = split_1[2];  split_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:291 in <listcomp>, code: [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
            getitem_9: "bf16[5, 2]" = getitem_6[0];  getitem_6 = None
            getitem_10: "bf16[5, 1]" = getitem_7[1];  getitem_7 = None
            getitem_11: "bf16[5, 1]" = getitem_8[2];  getitem_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:290 in forward_native, code: cos = torch.cat(
            cat: "bf16[5, 4]" = torch.cat([getitem_9, getitem_10, getitem_11], dim = -1);  getitem_9 = getitem_10 = getitem_11 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:295 in forward_native, code: [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
            split_2 = getitem_5.split([2, 1, 1], dim = -1);  getitem_5 = None
            getitem_12: "bf16[3, 5, 2]" = split_2[0]
            getitem_13: "bf16[3, 5, 1]" = split_2[1]
            getitem_14: "bf16[3, 5, 1]" = split_2[2];  split_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:295 in <listcomp>, code: [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
            getitem_15: "bf16[5, 2]" = getitem_12[0];  getitem_12 = None
            getitem_16: "bf16[5, 1]" = getitem_13[1];  getitem_13 = None
            getitem_17: "bf16[5, 1]" = getitem_14[2];  getitem_14 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:294 in forward_native, code: sin = torch.cat(
            cat_1: "bf16[5, 4]" = torch.cat([getitem_15, getitem_16, getitem_17], dim = -1);  getitem_15 = getitem_16 = getitem_17 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:299 in forward_native, code: query_shape = query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:300 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view: "bf16[5, 4, 8]" = getitem.view(5, -1, 8);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:301 in forward_native, code: query_rot = query[..., : self.rotary_dim]
            getitem_18: "bf16[5, 4, 8]" = view[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:302 in forward_native, code: query_pass = query[..., self.rotary_dim :]
            getitem_19: "bf16[5, 4, 0]" = view[(Ellipsis, slice(8, None, None))];  view = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[5, 1, 4]" = cat.unsqueeze(-2)
            to_2: "bf16[5, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[5, 1, 4]" = cat_1.unsqueeze(-2)
            to_3: "bf16[5, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_18, 2, dim = -1);  getitem_18 = None
            getitem_20: "bf16[5, 4, 4]" = chunk_1[0]
            getitem_21: "bf16[5, 4, 4]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_2: "bf16[5, 4, 4]" = getitem_20 * to_2
            mul_3: "bf16[5, 4, 4]" = getitem_21 * to_3
            sub: "bf16[5, 4, 4]" = mul_2 - mul_3;  mul_2 = mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_4: "bf16[5, 4, 4]" = getitem_21 * to_2;  getitem_21 = to_2 = None
            mul_5: "bf16[5, 4, 4]" = getitem_20 * to_3;  getitem_20 = to_3 = None
            add_1: "bf16[5, 4, 4]" = mul_4 + mul_5;  mul_4 = mul_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[5, 4, 8]" = torch.cat((sub, add_1), dim = -1);  sub = add_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:308 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_3: "bf16[5, 4, 8]" = torch.cat((cat_2, getitem_19), dim = -1);  cat_2 = getitem_19 = None
            reshape: "bf16[5, 32]" = cat_3.reshape(size);  cat_3 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:310 in forward_native, code: key_shape = key.shape
            size_1 = getitem_1.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:311 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_1: "bf16[5, 4, 8]" = getitem_1.view(5, -1, 8);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:312 in forward_native, code: key_rot = key[..., : self.rotary_dim]
            getitem_22: "bf16[5, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:313 in forward_native, code: key_pass = key[..., self.rotary_dim :]
            getitem_23: "bf16[5, 4, 0]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[5, 1, 4]" = cat.unsqueeze(-2);  cat = None
            to_4: "bf16[5, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[5, 1, 4]" = cat_1.unsqueeze(-2);  cat_1 = None
            to_5: "bf16[5, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_22, 2, dim = -1);  getitem_22 = None
            getitem_24: "bf16[5, 4, 4]" = chunk_2[0]
            getitem_25: "bf16[5, 4, 4]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_6: "bf16[5, 4, 4]" = getitem_24 * to_4
            mul_7: "bf16[5, 4, 4]" = getitem_25 * to_5
            sub_1: "bf16[5, 4, 4]" = mul_6 - mul_7;  mul_6 = mul_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_8: "bf16[5, 4, 4]" = getitem_25 * to_4;  getitem_25 = to_4 = None
            mul_9: "bf16[5, 4, 4]" = getitem_24 * to_5;  getitem_24 = to_5 = None
            add_2: "bf16[5, 4, 4]" = mul_8 + mul_9;  mul_8 = mul_9 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_4: "bf16[5, 4, 8]" = torch.cat((sub_1, add_2), dim = -1);  sub_1 = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:319 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_5: "bf16[5, 4, 8]" = torch.cat((cat_4, getitem_23), dim = -1);  cat_4 = getitem_23 = None
            reshape_1: "bf16[5, 32]" = cat_5.reshape(size_1);  cat_5 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[5, 32]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[5, 4, 8]" = reshape.view(-1, 4, 8);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[5, 4, 8]" = empty.view(-1, 4, 8);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[5, 4, 8]" = reshape_1.view(-1, 4, 8);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[5, 4, 8]" = getitem_2.view(-1, 4, 8);  getitem_2 = None
            return (view_2, view_4, view_5, view_3)
            
    class submod_1(torch.nn.Module):
        def forward(self, query_2: "bf16[5, 4, 8]", key_2: "bf16[5, 4, 8]", value: "bf16[5, 4, 8]", output_3: "bf16[5, 4, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_2, key_2, value, output_3, 'language_model.model.layers.0.self_attn.attn');  query_2 = key_2 = value = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_3: "bf16[5, 4, 8]", l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_: "bf16[32]", l_inputs_embeds_: "bf16[5, 32]", l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_: "bf16[32]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_: "bf16[96, 32]", l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_: "bf16[96]", l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[256, 8]", l_positions_: "i64[3, 5]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[5, 32]" = output_3.view(-1, 32);  output_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[5, 32]" = torch._C._nn.linear(view, l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_0_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[32]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_0_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[5, 32]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[5, 32]" = to + l_inputs_embeds_;  to = l_inputs_embeds_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[5, 32]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[5, 32]" = add.pow(2)
            mean: "f32[5, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[5, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[5, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[5, 32]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[5, 32]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[5, 32]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[5, 128]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_0_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[5, 64]" = linear_1[(Ellipsis, slice(None, 64, None))]
            silu: "bf16[5, 64]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[5, 64]" = linear_1[(Ellipsis, slice(64, None, None))];  linear_1 = None
            mul_2: "bf16[5, 64]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[5, 32]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_0_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[32]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_input_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[5, 32]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[5, 32]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[5, 32]" = add_2.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[5, 32]" = add_2.pow(2)
            mean_1: "f32[5, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[5, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[5, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[5, 32]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[5, 32]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[5, 32]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[5, 96]" = torch._C._nn.linear(mul_4, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_, l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_);  mul_4 = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_weight_ = l_self_modules_layers_modules_1_modules_self_attn_modules_qkv_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/qwen2.py:207 in forward, code: q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            split = linear_3.split([32, 32, 32], dim = -1);  linear_3 = None
            getitem_2: "bf16[5, 32]" = split[0]
            getitem_3: "bf16[5, 32]" = split[1]
            getitem_4: "bf16[5, 32]" = split[2];  split = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:282 in forward_native, code: cos_sin = self.cos_sin_cache[positions]
            getitem_5: "bf16[3, 5, 8]" = l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_[l_positions_];  l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = l_positions_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:283 in forward_native, code: cos, sin = cos_sin.chunk(2, dim=-1)
            chunk = getitem_5.chunk(2, dim = -1);  getitem_5 = None
            getitem_6: "bf16[3, 5, 4]" = chunk[0]
            getitem_7: "bf16[3, 5, 4]" = chunk[1];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:291 in forward_native, code: [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
            split_1 = getitem_6.split([2, 1, 1], dim = -1);  getitem_6 = None
            getitem_8: "bf16[3, 5, 2]" = split_1[0]
            getitem_9: "bf16[3, 5, 1]" = split_1[1]
            getitem_10: "bf16[3, 5, 1]" = split_1[2];  split_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:291 in <listcomp>, code: [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
            getitem_11: "bf16[5, 2]" = getitem_8[0];  getitem_8 = None
            getitem_12: "bf16[5, 1]" = getitem_9[1];  getitem_9 = None
            getitem_13: "bf16[5, 1]" = getitem_10[2];  getitem_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:290 in forward_native, code: cos = torch.cat(
            cat: "bf16[5, 4]" = torch.cat([getitem_11, getitem_12, getitem_13], dim = -1);  getitem_11 = getitem_12 = getitem_13 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:295 in forward_native, code: [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
            split_2 = getitem_7.split([2, 1, 1], dim = -1);  getitem_7 = None
            getitem_14: "bf16[3, 5, 2]" = split_2[0]
            getitem_15: "bf16[3, 5, 1]" = split_2[1]
            getitem_16: "bf16[3, 5, 1]" = split_2[2];  split_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:295 in <listcomp>, code: [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
            getitem_17: "bf16[5, 2]" = getitem_14[0];  getitem_14 = None
            getitem_18: "bf16[5, 1]" = getitem_15[1];  getitem_15 = None
            getitem_19: "bf16[5, 1]" = getitem_16[2];  getitem_16 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:294 in forward_native, code: sin = torch.cat(
            cat_1: "bf16[5, 4]" = torch.cat([getitem_17, getitem_18, getitem_19], dim = -1);  getitem_17 = getitem_18 = getitem_19 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:299 in forward_native, code: query_shape = query.shape
            size = getitem_2.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:300 in forward_native, code: query = query.view(num_tokens, -1, self.head_size)
            view_1: "bf16[5, 4, 8]" = getitem_2.view(5, -1, 8);  getitem_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:301 in forward_native, code: query_rot = query[..., : self.rotary_dim]
            getitem_20: "bf16[5, 4, 8]" = view_1[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:302 in forward_native, code: query_pass = query[..., self.rotary_dim :]
            getitem_21: "bf16[5, 4, 0]" = view_1[(Ellipsis, slice(8, None, None))];  view_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze: "bf16[5, 1, 4]" = cat.unsqueeze(-2)
            to_6: "bf16[5, 1, 4]" = unsqueeze.to(torch.bfloat16);  unsqueeze = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_1: "bf16[5, 1, 4]" = cat_1.unsqueeze(-2)
            to_7: "bf16[5, 1, 4]" = unsqueeze_1.to(torch.bfloat16);  unsqueeze_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_1 = torch.chunk(getitem_20, 2, dim = -1);  getitem_20 = None
            getitem_22: "bf16[5, 4, 4]" = chunk_1[0]
            getitem_23: "bf16[5, 4, 4]" = chunk_1[1];  chunk_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_5: "bf16[5, 4, 4]" = getitem_22 * to_6
            mul_6: "bf16[5, 4, 4]" = getitem_23 * to_7
            sub: "bf16[5, 4, 4]" = mul_5 - mul_6;  mul_5 = mul_6 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_7: "bf16[5, 4, 4]" = getitem_23 * to_6;  getitem_23 = to_6 = None
            mul_8: "bf16[5, 4, 4]" = getitem_22 * to_7;  getitem_22 = to_7 = None
            add_4: "bf16[5, 4, 4]" = mul_7 + mul_8;  mul_7 = mul_8 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_2: "bf16[5, 4, 8]" = torch.cat((sub, add_4), dim = -1);  sub = add_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:308 in forward_native, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
            cat_3: "bf16[5, 4, 8]" = torch.cat((cat_2, getitem_21), dim = -1);  cat_2 = getitem_21 = None
            reshape: "bf16[5, 32]" = cat_3.reshape(size);  cat_3 = size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:310 in forward_native, code: key_shape = key.shape
            size_1 = getitem_3.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:311 in forward_native, code: key = key.view(num_tokens, -1, self.head_size)
            view_2: "bf16[5, 4, 8]" = getitem_3.view(5, -1, 8);  getitem_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:312 in forward_native, code: key_rot = key[..., : self.rotary_dim]
            getitem_24: "bf16[5, 4, 8]" = view_2[(Ellipsis, slice(None, 8, None))]
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:313 in forward_native, code: key_pass = key[..., self.rotary_dim :]
            getitem_25: "bf16[5, 4, 0]" = view_2[(Ellipsis, slice(8, None, None))];  view_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:160 in forward_static, code: cos = cos.unsqueeze(-2).to(x.dtype)
            unsqueeze_2: "bf16[5, 1, 4]" = cat.unsqueeze(-2);  cat = None
            to_8: "bf16[5, 1, 4]" = unsqueeze_2.to(torch.bfloat16);  unsqueeze_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:161 in forward_static, code: sin = sin.unsqueeze(-2).to(x.dtype)
            unsqueeze_3: "bf16[5, 1, 4]" = cat_1.unsqueeze(-2);  cat_1 = None
            to_9: "bf16[5, 1, 4]" = unsqueeze_3.to(torch.bfloat16);  unsqueeze_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:164 in forward_static, code: x1, x2 = torch.chunk(x, 2, dim=-1)
            chunk_2 = torch.chunk(getitem_24, 2, dim = -1);  getitem_24 = None
            getitem_26: "bf16[5, 4, 4]" = chunk_2[0]
            getitem_27: "bf16[5, 4, 4]" = chunk_2[1];  chunk_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:169 in forward_static, code: o1 = x1 * cos - x2 * sin
            mul_9: "bf16[5, 4, 4]" = getitem_26 * to_8
            mul_10: "bf16[5, 4, 4]" = getitem_27 * to_9
            sub_1: "bf16[5, 4, 4]" = mul_9 - mul_10;  mul_9 = mul_10 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:170 in forward_static, code: o2 = x2 * cos + x1 * sin
            mul_11: "bf16[5, 4, 4]" = getitem_27 * to_8;  getitem_27 = to_8 = None
            mul_12: "bf16[5, 4, 4]" = getitem_26 * to_9;  getitem_26 = to_9 = None
            add_5: "bf16[5, 4, 4]" = mul_11 + mul_12;  mul_11 = mul_12 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
            cat_4: "bf16[5, 4, 8]" = torch.cat((sub_1, add_5), dim = -1);  sub_1 = add_5 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/rotary_embedding/mrope.py:319 in forward_native, code: key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
            cat_5: "bf16[5, 4, 8]" = torch.cat((cat_4, getitem_25), dim = -1);  cat_4 = getitem_25 = None
            reshape_1: "bf16[5, 32]" = cat_5.reshape(size_1);  cat_5 = size_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size_2 = reshape.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[5, 32]" = torch.empty(size_2, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_3: "bf16[5, 4, 8]" = reshape.view(-1, 4, 8);  reshape = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_4: "bf16[5, 4, 8]" = empty.view(-1, 4, 8);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_5: "bf16[5, 4, 8]" = reshape_1.view(-1, 4, 8);  reshape_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_6: "bf16[5, 4, 8]" = getitem_4.view(-1, 4, 8);  getitem_4 = None
            return (view_3, view_5, view_6, view_4, to_4)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_5: "bf16[5, 4, 8]", key_5: "bf16[5, 4, 8]", value_1: "bf16[5, 4, 8]", output_7: "bf16[5, 4, 8]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_5, key_5, value_1, output_7, 'language_model.model.layers.1.self_attn.attn');  query_5 = key_5 = value_1 = output_7 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_7: "bf16[5, 4, 8]", l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_: "bf16[32, 32]", l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_: "bf16[32]", residual_1: "bf16[5, 32]", l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_: "bf16[128, 32]", l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_: "bf16[32, 64]", l_self_modules_norm_parameters_weight_: "bf16[32]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[5, 32]" = output_7.view(-1, 32);  output_7 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[5, 32]" = torch._C._nn.linear(view, l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_, None);  view = l_self_modules_layers_modules_1_modules_self_attn_modules_o_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr: "bf16[32]" = torch._C._autograd._get_data_attr(l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_);  l_self_modules_layers_modules_1_modules_post_attention_layernorm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to: "f32[5, 32]" = linear.to(torch.float32);  linear = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add: "f32[5, 32]" = to + residual_1;  to = residual_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_1: "bf16[5, 32]" = add.to(torch.bfloat16)
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_1: "f32[5, 32]" = add.pow(2)
            mean: "f32[5, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_1: "f32[5, 1]" = mean + 1e-06;  mean = None
            rsqrt: "f32[5, 1]" = torch.rsqrt(add_1);  add_1 = None
            mul: "f32[5, 32]" = add * rsqrt;  add = rsqrt = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_2: "bf16[5, 32]" = mul.to(torch.bfloat16);  mul = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_1: "bf16[5, 32]" = to_2 * _get_data_attr;  to_2 = _get_data_attr = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[5, 128]" = torch._C._nn.linear(mul_1, l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_, None);  mul_1 = l_self_modules_layers_modules_1_modules_mlp_modules_gate_up_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:87 in forward_native, code: return F.silu(x[..., :d]) * x[..., d:]
            getitem: "bf16[5, 64]" = linear_1[(Ellipsis, slice(None, 64, None))]
            silu: "bf16[5, 64]" = torch.nn.functional.silu(getitem);  getitem = None
            getitem_1: "bf16[5, 64]" = linear_1[(Ellipsis, slice(64, None, None))];  linear_1 = None
            mul_2: "bf16[5, 64]" = silu * getitem_1;  silu = getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[5, 32]" = torch._C._nn.linear(mul_2, l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_, None);  mul_2 = l_self_modules_layers_modules_1_modules_mlp_modules_down_proj_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:189 in forward_native, code: self.weight.data if self.has_weight else None,
            _get_data_attr_1: "bf16[32]" = torch._C._autograd._get_data_attr(l_self_modules_norm_parameters_weight_);  l_self_modules_norm_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:142 in forward_static, code: x = x.to(torch.float32)
            to_3: "f32[5, 32]" = linear_2.to(torch.float32);  linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:147 in forward_static, code: x = x + residual
            add_2: "f32[5, 32]" = to_3 + to_1;  to_3 = to_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:148 in forward_static, code: residual = x.to(orig_dtype)
            to_4: "bf16[5, 32]" = add_2.to(torch.bfloat16);  to_4 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:166 in forward_static, code: variance = x_var.pow(2).mean(dim=-1, keepdim=True)
            pow_2: "f32[5, 32]" = add_2.pow(2)
            mean_1: "f32[5, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:168 in forward_static, code: x = x * torch.rsqrt(variance + variance_epsilon)
            add_3: "f32[5, 1]" = mean_1 + 1e-06;  mean_1 = None
            rsqrt_1: "f32[5, 1]" = torch.rsqrt(add_3);  add_3 = None
            mul_3: "f32[5, 32]" = add_2 * rsqrt_1;  add_2 = rsqrt_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:169 in forward_static, code: x = x.to(orig_dtype)
            to_5: "bf16[5, 32]" = mul_3.to(torch.bfloat16);  mul_3 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/layernorm.py:171 in forward_static, code: x = x * weight
            mul_4: "bf16[5, 32]" = to_5 * _get_data_attr_1;  to_5 = _get_data_attr_1 = None
            return mul_4
            
