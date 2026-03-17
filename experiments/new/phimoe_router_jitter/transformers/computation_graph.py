class GraphModule(torch.nn.Module):
    def forward(self, L_self_parameters_router_logits_: "f32[2, 4]"):
        l_self_parameters_router_logits_ = L_self_parameters_router_logits_
        
        # No stacktrace found for following nodes
        _set_grad_enabled = torch._C._set_grad_enabled(False);  _set_grad_enabled = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:630 in sparsemixer, code: mask_logits_threshold, max_ind = scores.max(dim=-1, keepdim=True)
        max_1 = l_self_parameters_router_logits_.max(dim = -1, keepdim = True)
        mask_logits_threshold: "f32[2, 1]" = max_1[0]
        max_ind: "i64[2, 1]" = max_1[1];  max_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:631 in sparsemixer, code: factor = scores.abs().clamp(min=mask_logits_threshold)
        abs_1: "f32[2, 4]" = l_self_parameters_router_logits_.abs()
        factor: "f32[2, 4]" = abs_1.clamp(min = mask_logits_threshold);  abs_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:632 in sparsemixer, code: mask_logits_threshold = ((mask_logits_threshold - scores) / factor) > (2 * jitter_eps)
        sub: "f32[2, 4]" = mask_logits_threshold - l_self_parameters_router_logits_;  mask_logits_threshold = None
        truediv: "f32[2, 4]" = sub / factor;  sub = factor = None
        mask_logits_threshold_1: "b8[2, 4]" = truediv > 0.4;  truediv = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_1 = torch._C._set_grad_enabled(True);  _set_grad_enabled_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:635 in sparsemixer, code: masked_gates = scores.masked_fill(mask_logits_threshold, float("-1000000000.0"))
        masked_gates: "f32[2, 4]" = l_self_parameters_router_logits_.masked_fill(mask_logits_threshold_1, -1000000000.0);  mask_logits_threshold_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:649 in sparsemixer, code: masked_gates = torch.softmax(masked_gates, dim=-1)
        masked_gates_1: "f32[2, 4]" = torch.softmax(masked_gates, dim = -1);  masked_gates = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:650 in sparsemixer, code: multiplier_o = masked_gates.gather(dim=-1, index=selected_experts)
        multiplier_o: "f32[2, 1]" = masked_gates_1.gather(dim = -1, index = max_ind);  masked_gates_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:673 in sparsemixer, code: masked_scores = torch.scatter(
        masked_scores: "f32[2, 4]" = torch.scatter(l_self_parameters_router_logits_, -1, max_ind, -1000000000.0)
        
        # No stacktrace found for following nodes
        _set_grad_enabled_2 = torch._C._set_grad_enabled(False);  _set_grad_enabled_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:681 in sparsemixer, code: mask_logits_threshold, max_ind = masked_scores.max(dim=-1, keepdim=True)
        max_2 = masked_scores.max(dim = -1, keepdim = True)
        mask_logits_threshold_2: "f32[2, 1]" = max_2[0]
        max_ind_1: "i64[2, 1]" = max_2[1];  max_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:682 in sparsemixer, code: factor = scores.abs().clamp(min=mask_logits_threshold)
        abs_2: "f32[2, 4]" = l_self_parameters_router_logits_.abs()
        factor_1: "f32[2, 4]" = abs_2.clamp(min = mask_logits_threshold_2);  abs_2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:683 in sparsemixer, code: mask_logits_threshold = ((mask_logits_threshold - scores) / factor) > (2 * jitter_eps)
        sub_1: "f32[2, 4]" = mask_logits_threshold_2 - l_self_parameters_router_logits_;  mask_logits_threshold_2 = l_self_parameters_router_logits_ = None
        truediv_1: "f32[2, 4]" = sub_1 / factor_1;  sub_1 = factor_1 = None
        mask_logits_threshold_3: "b8[2, 4]" = truediv_1 > 0.4;  truediv_1 = None
        
        # No stacktrace found for following nodes
        _set_grad_enabled_3 = torch._C._set_grad_enabled(True);  _set_grad_enabled_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:686 in sparsemixer, code: masked_gates_top2 = masked_scores.masked_fill(mask_logits_threshold, float("-1000000000.0"))
        masked_gates_top2: "f32[2, 4]" = masked_scores.masked_fill(mask_logits_threshold_3, -1000000000.0);  masked_scores = mask_logits_threshold_3 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:701 in sparsemixer, code: masked_gates_top2 = torch.softmax(masked_gates_top2, dim=-1)
        masked_gates_top2_1: "f32[2, 4]" = torch.softmax(masked_gates_top2, dim = -1);  masked_gates_top2 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:702 in sparsemixer, code: multiplier_top2_o = masked_gates_top2.gather(dim=-1, index=selected_experts_top2)
        multiplier_top2_o: "f32[2, 1]" = masked_gates_top2_1.gather(dim = -1, index = max_ind_1);  masked_gates_top2_1 = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:724 in sparsemixer, code: multiplier = torch.concat((multiplier, multiplier_top2), dim=-1)
        multiplier: "f32[2, 2]" = torch.concat((multiplier_o, multiplier_top2_o), dim = -1);  multiplier_o = multiplier_top2_o = None
        
         # File: /home/anonymous/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/phimoe/modeling_phimoe.py:725 in sparsemixer, code: selected_experts = torch.concat((selected_experts, selected_experts_top2), dim=-1)
        selected_experts: "i64[2, 2]" = torch.concat((max_ind, max_ind_1), dim = -1);  max_ind = max_ind_1 = None
        return (multiplier, selected_experts)
        
