class GraphModule(torch.nn.Module):
    def forward(self, L_self_parameters_hidden_states_: "f32[1, 2, 4]", L_self_parameters_q_proj_weight_: "f32[4, 4]", L_self_parameters_k_proj_weight_: "f32[4, 4]", L_self_parameters_v_proj_weight_: "f32[4, 4]", L_self_parameters_q_norm_weight_: "f32[4]", L_self_parameters_k_norm_weight_: "f32[4]"):
        l_self_parameters_hidden_states_ = L_self_parameters_hidden_states_
        l_self_parameters_q_proj_weight_ = L_self_parameters_q_proj_weight_
        l_self_parameters_k_proj_weight_ = L_self_parameters_k_proj_weight_
        l_self_parameters_v_proj_weight_ = L_self_parameters_v_proj_weight_
        l_self_parameters_q_norm_weight_ = L_self_parameters_q_norm_weight_
        l_self_parameters_k_norm_weight_ = L_self_parameters_k_norm_weight_
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:48 in forward, code: q = torch.nn.functional.linear(self.hidden_states, self.q_proj_weight, None)
        q: "f32[1, 2, 4]" = torch._C._nn.linear(l_self_parameters_hidden_states_, l_self_parameters_q_proj_weight_, None);  l_self_parameters_q_proj_weight_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:49 in forward, code: k = torch.nn.functional.linear(self.hidden_states, self.k_proj_weight, None)
        k: "f32[1, 2, 4]" = torch._C._nn.linear(l_self_parameters_hidden_states_, l_self_parameters_k_proj_weight_, None);  l_self_parameters_k_proj_weight_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:50 in forward, code: v = torch.nn.functional.linear(self.hidden_states, self.v_proj_weight, None)
        v: "f32[1, 2, 4]" = torch._C._nn.linear(l_self_parameters_hidden_states_, l_self_parameters_v_proj_weight_, None);  l_self_parameters_hidden_states_ = l_self_parameters_v_proj_weight_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:43 in _rms_norm, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
        pow_1: "f32[1, 2, 4]" = q.pow(2)
        variance: "f32[1, 2, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:44 in _rms_norm, code: x = x * torch.rsqrt(variance + eps)
        add: "f32[1, 2, 1]" = variance + 1e-05;  variance = None
        rsqrt: "f32[1, 2, 1]" = torch.rsqrt(add);  add = None
        x: "f32[1, 2, 4]" = q * rsqrt;  q = rsqrt = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:45 in _rms_norm, code: return weight * x
        q_1: "f32[1, 2, 4]" = l_self_parameters_q_norm_weight_ * x;  l_self_parameters_q_norm_weight_ = x = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:43 in _rms_norm, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
        pow_2: "f32[1, 2, 4]" = k.pow(2)
        variance_1: "f32[1, 2, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:44 in _rms_norm, code: x = x * torch.rsqrt(variance + eps)
        add_1: "f32[1, 2, 1]" = variance_1 + 1e-05;  variance_1 = None
        rsqrt_1: "f32[1, 2, 1]" = torch.rsqrt(add_1);  add_1 = None
        x_1: "f32[1, 2, 4]" = k * rsqrt_1;  k = rsqrt_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:45 in _rms_norm, code: return weight * x
        k_1: "f32[1, 2, 4]" = l_self_parameters_k_norm_weight_ * x_1;  l_self_parameters_k_norm_weight_ = x_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:53 in forward, code: q = q.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        q_2: "f32[1, 2, 4]" = q_1.clamp(min = -0.1, max = 0.1);  q_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:54 in forward, code: k = k.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        k_2: "f32[1, 2, 4]" = k_1.clamp(min = -0.1, max = 0.1);  k_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:55 in forward, code: v = v.clamp(min=-CLIP_QKV, max=CLIP_QKV)
        v_1: "f32[1, 2, 4]" = v.clamp(min = -0.1, max = 0.1);  v = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_transformers.py:56 in forward, code: return torch.cat((q, k, v), dim=-1)
        cat: "f32[1, 2, 12]" = torch.cat((q_2, k_2, v_1), dim = -1);  q_2 = k_2 = v_1 = None
        return (cat,)
        
