class GraphModule(torch.nn.Module):
    def forward(self, L_self_parameters_hidden_states_: "f32[1, 2, 4]", L_self_parameters_gate_weight_: "f32[4, 4]"):
        l_self_parameters_hidden_states_ = L_self_parameters_hidden_states_
        l_self_parameters_gate_weight_ = L_self_parameters_gate_weight_
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:41 in forward, code: hidden_states = self.hidden_states.view(-1, self.hidden_states.shape[-1])
        hidden_states: "f32[2, 4]" = l_self_parameters_hidden_states_.view(-1, 4);  l_self_parameters_hidden_states_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:42 in forward, code: router_logits = torch.nn.functional.linear(hidden_states, self.gate_weight, None)
        router_logits: "f32[2, 4]" = torch._C._nn.linear(hidden_states, l_self_parameters_gate_weight_, None);  hidden_states = l_self_parameters_gate_weight_ = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:43 in forward, code: routing_weights = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights: "f32[2, 4]" = torch.softmax(router_logits, dim = -1, dtype = torch.float32);  router_logits = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:44 in forward, code: top_weights, top_experts = torch.topk(routing_weights, 2, dim=-1)
        topk = torch.topk(routing_weights, 2, dim = -1)
        top_weights: "f32[2, 2]" = topk[0]
        top_experts: "i64[2, 2]" = topk[1];  topk = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:45 in forward, code: top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        sum_1: "f32[2, 1]" = top_weights.sum(dim = -1, keepdim = True)
        top_weights_1: "f32[2, 2]" = top_weights / sum_1;  top_weights = sum_1 = None
        
         # File: /data-1/anonymous/infercheck/experiments/new/olmoe_norm_topk_prob/repro_transformers.py:46 in forward, code: return routing_weights.to(hidden_states.dtype), top_weights.to(hidden_states.dtype), top_experts
        to: "f32[2, 4]" = routing_weights.to(torch.float32);  routing_weights = None
        to_1: "f32[2, 2]" = top_weights_1.to(torch.float32);  top_weights_1 = None
        return (to, to_1, top_experts)
        
