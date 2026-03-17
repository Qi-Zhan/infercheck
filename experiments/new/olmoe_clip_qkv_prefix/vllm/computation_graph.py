class GraphModule(torch.nn.Module):
    def forward(self, L_self_parameters_hidden_states_: "f32[1, 2, 4]", L_self_parameters_qkv_proj_weight_: "f32[12, 4]", L_self_parameters_q_norm_weight_: "f32[4]", L_self_parameters_k_norm_weight_: "f32[4]"):
        l_self_parameters_hidden_states_ = L_self_parameters_hidden_states_
        l_self_parameters_qkv_proj_weight_ = L_self_parameters_qkv_proj_weight_
        l_self_parameters_q_norm_weight_ = L_self_parameters_q_norm_weight_
        l_self_parameters_k_norm_weight_ = L_self_parameters_k_norm_weight_
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:46 in forward, code: qkv = torch.nn.functional.linear(self.hidden_states, self.qkv_proj_weight, None)
        qkv: "f32[1, 2, 12]" = torch._C._nn.linear(l_self_parameters_hidden_states_, l_self_parameters_qkv_proj_weight_, None);  l_self_parameters_hidden_states_ = l_self_parameters_qkv_proj_weight_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:47 in forward, code: q, k, v = qkv.split([4, 4, 4], dim=-1)
        split = qkv.split([4, 4, 4], dim = -1);  qkv = None
        q: "f32[1, 2, 4]" = split[0]
        k: "f32[1, 2, 4]" = split[1]
        v: "f32[1, 2, 4]" = split[2];  split = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:41 in _rms_norm, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
        pow_1: "f32[1, 2, 4]" = q.pow(2)
        variance: "f32[1, 2, 1]" = pow_1.mean(dim = -1, keepdim = True);  pow_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:42 in _rms_norm, code: x = x * torch.rsqrt(variance + eps)
        add: "f32[1, 2, 1]" = variance + 1e-05;  variance = None
        rsqrt: "f32[1, 2, 1]" = torch.rsqrt(add);  add = None
        x: "f32[1, 2, 4]" = q * rsqrt;  q = rsqrt = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:43 in _rms_norm, code: return weight * x
        q_1: "f32[1, 2, 4]" = l_self_parameters_q_norm_weight_ * x;  l_self_parameters_q_norm_weight_ = x = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:41 in _rms_norm, code: variance = x.pow(2).mean(dim=-1, keepdim=True)
        pow_2: "f32[1, 2, 4]" = k.pow(2)
        variance_1: "f32[1, 2, 1]" = pow_2.mean(dim = -1, keepdim = True);  pow_2 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:42 in _rms_norm, code: x = x * torch.rsqrt(variance + eps)
        add_1: "f32[1, 2, 1]" = variance_1 + 1e-05;  variance_1 = None
        rsqrt_1: "f32[1, 2, 1]" = torch.rsqrt(add_1);  add_1 = None
        x_1: "f32[1, 2, 4]" = k * rsqrt_1;  k = rsqrt_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:43 in _rms_norm, code: return weight * x
        k_1: "f32[1, 2, 4]" = l_self_parameters_k_norm_weight_ * x_1;  l_self_parameters_k_norm_weight_ = x_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_clip_qkv_prefix/repro_buggy_vllm.py:50 in forward, code: return torch.cat((q, k, v), dim=-1)
        cat: "f32[1, 2, 12]" = torch.cat((q_1, k_1, v), dim = -1);  q_1 = k_1 = v = None
        return (cat,)
        
