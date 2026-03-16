from __future__ import annotations
import torch
class GraphModule(torch.nn.Module):
    def forward(self, s72: "Sym(s44)", L_input_ids_: "i32[s44]", L_self_modules_wte_parameters_weight_: "bf16[50304, 512]", L_self_modules_wpe_parameters_weight_: "bf16[1024, 512]", L_position_ids_: "i64[s44]", L_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]", L_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]", L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", L_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]", L_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]", L_self_modules_ln_f_parameters_weight_: "bf16[512]", L_self_modules_ln_f_parameters_bias_: "bf16[512]"):
        l_input_ids_ = L_input_ids_
        l_self_modules_wte_parameters_weight_ = L_self_modules_wte_parameters_weight_
        l_self_modules_wpe_parameters_weight_ = L_self_modules_wpe_parameters_weight_
        l_position_ids_ = L_position_ids_
        l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_0_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_0_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_1_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_1_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = L_self_modules_h_modules_1_modules_ln_2_parameters_weight_
        l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = L_self_modules_h_modules_1_modules_ln_2_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_
        l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = L_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_
        l_self_modules_ln_f_parameters_weight_ = L_self_modules_ln_f_parameters_weight_
        l_self_modules_ln_f_parameters_bias_ = L_self_modules_ln_f_parameters_bias_

        # No stacktrace found for following nodes
        submod_0 = self.submod_0(l_input_ids_, s72, l_self_modules_wte_parameters_weight_, l_position_ids_, l_self_modules_wpe_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_);  l_input_ids_ = l_self_modules_wte_parameters_weight_ = l_position_ids_ = l_self_modules_wpe_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_0 = submod_0[0]
        getitem_1 = submod_0[1]
        getitem_2 = submod_0[2]
        getitem_3 = submod_0[3]
        getitem_4 = submod_0[4];  submod_0 = None
        submod_1 = self.submod_1(getitem_0, s72, getitem_1, getitem_2, getitem_3);  getitem_0 = getitem_1 = getitem_2 = submod_1 = None
        submod_2 = self.submod_2(getitem_3, s72, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_, getitem_4, l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_, l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_);  getitem_3 = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = getitem_4 = l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = None
        getitem_5 = submod_2[0]
        getitem_6 = submod_2[1]
        getitem_7 = submod_2[2]
        getitem_8 = submod_2[3]
        getitem_9 = submod_2[4];  submod_2 = None
        submod_3 = self.submod_3(getitem_5, s72, getitem_6, getitem_7, getitem_8);  getitem_5 = getitem_6 = getitem_7 = submod_3 = None
        submod_4 = self.submod_4(getitem_8, s72, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_, getitem_9, l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_, l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_);  getitem_8 = s72 = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = getitem_9 = l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
        return (submod_4,)

    class submod_0(torch.nn.Module):
        def forward(self, l_input_ids_: "i32[s44]", s72: "Sym(s44)", l_self_modules_wte_parameters_weight_: "bf16[50304, 512]", l_position_ids_: "i64[s44]", l_self_modules_wpe_parameters_weight_: "bf16[1024, 512]", l_self_modules_h_modules_0_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_0_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]", l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:475 in forward_native, code: output_parallel = self.quant_method.embedding(self, masked_input.long())
            long: "i64[s44]" = l_input_ids_.long();  l_input_ids_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/vocab_parallel_embedding.py:72 in embedding, code: return F.embedding(input_, layer.weight)
            embedding: "bf16[s44, 512]" = torch.nn.functional.embedding(long, l_self_modules_wte_parameters_weight_);  long = l_self_modules_wte_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:229 in forward, code: position_embeds = self.wpe(position_ids)
            embedding_1: "bf16[s44, 512]" = torch.nn.functional.embedding(l_position_ids_, l_self_modules_wpe_parameters_weight_, None, None, 2.0, False, False);  l_position_ids_ = l_self_modules_wpe_parameters_weight_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:230 in forward, code: hidden_states = inputs_embeds + position_embeds
            add: "bf16[s44, 512]" = embedding + embedding_1;  embedding = embedding_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_0_modules_ln_1_parameters_weight_, l_self_modules_h_modules_0_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_);  layer_norm = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear.chunk(chunks = 3, dim = -1);  linear = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = empty.view(-1, 8, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64);  getitem_2 = None
            return (view, view_2, view_3, view_1, add)
            
    class submod_1(torch.nn.Module):
        def forward(self, query: "bf16[s44, 8, 64]", s72: "Sym(s44)", key: "bf16[s44, 8, 64]", value: "bf16[s44, 8, 64]", output_1: "bf16[s44, 8, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query, key, value, output_1, 'transformer.h.0.attn.attn');  query = key = value = output_1 = unified_attention_with_output = None
            return ()
            
    class submod_2(torch.nn.Module):
        def forward(self, output_1: "bf16[s44, 8, 64]", s72: "Sym(s44)", l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", hidden_states: "bf16[s44, 512]", l_self_modules_h_modules_0_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_0_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_1_parameters_weight_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_1_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_: "bf16[1536, 512]", l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_: "bf16[1536]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_1.view(-1, 512);  output_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_, l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_);  view = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_0_modules_attn_modules_c_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states;  linear = hidden_states = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_0_modules_ln_2_parameters_weight_, l_self_modules_h_modules_0_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_0_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_0_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_);  mul_3 = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_0_modules_mlp_modules_c_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2;  add = linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:172 in forward, code: hidden_states = self.ln_1(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_h_modules_1_modules_ln_1_parameters_weight_, l_self_modules_h_modules_1_modules_ln_1_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_1_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_1_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_3: "bf16[s44, 1536]" = torch._C._nn.linear(layer_norm_1, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_);  layer_norm_1 = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_attn_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:109 in forward, code: q, k, v = qkv.chunk(chunks=3, dim=-1)
            chunk = linear_3.chunk(chunks = 3, dim = -1);  linear_3 = None
            getitem: "bf16[s44, 512]" = chunk[0]
            getitem_1: "bf16[s44, 512]" = chunk[1]
            getitem_2: "bf16[s44, 512]" = chunk[2];  chunk = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:325 in forward, code: output_shape = output_shape if output_shape is not None else query.shape
            size = getitem.size()
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:326 in forward, code: output = torch.empty(output_shape, dtype=output_dtype, device=query.device)
            empty: "bf16[s44, 512]" = torch.empty(size, dtype = torch.bfloat16, device = device(type='cuda', index=0));  size = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:331 in forward, code: query = query.view(-1, self.num_heads, self.head_size)
            view_1: "bf16[s44, 8, 64]" = getitem.view(-1, 8, 64);  getitem = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:332 in forward, code: output = output.view(-1, self.num_heads, self.head_size)
            view_2: "bf16[s44, 8, 64]" = empty.view(-1, 8, 64);  empty = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:334 in forward, code: key = key.view(-1, self.num_kv_heads, self.head_size)
            view_3: "bf16[s44, 8, 64]" = getitem_1.view(-1, 8, 64);  getitem_1 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:336 in forward, code: value = value.view(-1, self.num_kv_heads, self.head_size)
            view_4: "bf16[s44, 8, 64]" = getitem_2.view(-1, 8, 64);  getitem_2 = None
            return (view_1, view_3, view_4, view_2, add_3)
            
    class submod_3(torch.nn.Module):
        def forward(self, query_1: "bf16[s44, 8, 64]", s72: "Sym(s44)", key_1: "bf16[s44, 8, 64]", value_1: "bf16[s44, 8, 64]", output_3: "bf16[s44, 8, 64]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:347 in forward, code: torch.ops.vllm.unified_attention_with_output(
            unified_attention_with_output = torch.ops.vllm.unified_attention_with_output(query_1, key_1, value_1, output_3, 'transformer.h.1.attn.attn');  query_1 = key_1 = value_1 = output_3 = unified_attention_with_output = None
            return ()
            
    class submod_4(torch.nn.Module):
        def forward(self, output_23: "bf16[s44, 8, 64]", s72: "Sym(s44)", l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_: "bf16[512, 512]", l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_: "bf16[512]", hidden_states_55: "bf16[s44, 512]", l_self_modules_h_modules_1_modules_ln_2_parameters_weight_: "bf16[512]", l_self_modules_h_modules_1_modules_ln_2_parameters_bias_: "bf16[512]", l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_: "bf16[2048, 512]", l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_: "bf16[2048]", l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_: "bf16[512, 2048]", l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_: "bf16[512]", l_self_modules_ln_f_parameters_weight_: "bf16[512]", l_self_modules_ln_f_parameters_bias_: "bf16[512]"):
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/attention/layer.py:350 in forward, code: return output.view(-1, hidden_size)
            view: "bf16[s44, 512]" = output_23.view(-1, 512);  output_23 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear: "bf16[s44, 512]" = torch._C._nn.linear(view, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_, l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_);  view = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_1_modules_attn_modules_c_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:175 in forward, code: hidden_states = attn_output + residual
            add: "bf16[s44, 512]" = linear + hidden_states_55;  linear = hidden_states_55 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:178 in forward, code: hidden_states = self.ln_2(hidden_states)
            layer_norm: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add, (512,), l_self_modules_h_modules_1_modules_ln_2_parameters_weight_, l_self_modules_h_modules_1_modules_ln_2_parameters_bias_, 1e-05);  l_self_modules_h_modules_1_modules_ln_2_parameters_weight_ = l_self_modules_h_modules_1_modules_ln_2_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_1: "bf16[s44, 2048]" = torch._C._nn.linear(layer_norm, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_);  layer_norm = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_fc_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/activation.py:303 in forward_native, code: return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * torch.pow(x, 3.0))))
            mul: "bf16[s44, 2048]" = 0.5 * linear_1
            pow_1: "bf16[s44, 2048]" = torch.pow(linear_1, 3.0)
            mul_1: "bf16[s44, 2048]" = 0.044715 * pow_1;  pow_1 = None
            add_1: "bf16[s44, 2048]" = linear_1 + mul_1;  linear_1 = mul_1 = None
            mul_2: "bf16[s44, 2048]" = 0.7978845608028654 * add_1;  add_1 = None
            tanh: "bf16[s44, 2048]" = torch.tanh(mul_2);  mul_2 = None
            add_2: "bf16[s44, 2048]" = 1.0 + tanh;  tanh = None
            mul_3: "bf16[s44, 2048]" = mul * add_2;  mul = add_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/layers/utils.py:105 in default_unquantized_gemm, code: return torch.nn.functional.linear(x, weight, bias)
            linear_2: "bf16[s44, 512]" = torch._C._nn.linear(mul_3, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_, l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_);  mul_3 = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_weight_ = l_self_modules_h_modules_1_modules_mlp_modules_c_proj_parameters_bias_ = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:181 in forward, code: hidden_states = residual + feed_forward_hidden_states
            add_3: "bf16[s44, 512]" = add + linear_2;  add = linear_2 = None
            
             # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/vllm/model_executor/models/gpt2.py:241 in forward, code: hidden_states = self.ln_f(hidden_states)
            layer_norm_1: "bf16[s44, 512]" = torch.nn.functional.layer_norm(add_3, (512,), l_self_modules_ln_f_parameters_weight_, l_self_modules_ln_f_parameters_bias_, 1e-05);  add_3 = l_self_modules_ln_f_parameters_weight_ = l_self_modules_ln_f_parameters_bias_ = None
            return layer_norm_1
            