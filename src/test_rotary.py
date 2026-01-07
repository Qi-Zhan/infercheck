import torch
from utils import make_rotary_inv_cache, make_rotary_cos_sin_cache
from config import DEVICE


def test_rotary_transformers(
    l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_: "bf16[16]",
    l_kwargs_position_ids_,
    query_states_1: "bf16[1, s70, 64, 64]",
):
    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:82 in forward, code: inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
    print(
        f"l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_ shape {l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_.shape}"
    )
    getitem_19: "bf16[1, 16, 1]" = (
        l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_[
            (None, slice(None, None, None), None)
        ]
    )
    print(f"getitem_19 shape {getitem_19.shape}")
    float_1: "f32[1, 16, 1]" = getitem_19.float()
    expand_1: "f32[1, 16, 1]" = float_1.expand(1, -1, 1)
    inv_freq_expanded: "f32[1, 16, 1]" = expand_1.to(torch.device(type="cuda"))

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:83 in forward, code: position_ids_expanded = position_ids[:, None, :].float()
    getitem_22: "i64[1, 1, s70]" = l_kwargs_position_ids_[
        (slice(None, None, None), None, slice(None, None, None))
    ]
    l_kwargs_position_ids_ = None
    position_ids_expanded: "f32[1, 1, s70]" = getitem_22.float()
    getitem_22 = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:87 in forward, code: freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
    float_3: "f32[1, 16, 1]" = inv_freq_expanded.float()
    print(f"float_3 shape {float_3.shape}")
    inv_freq_expanded = None
    float_4: "f32[1, 1, s70]" = position_ids_expanded.float()
    position_ids_expanded = None
    matmul: "f32[1, 16, s70]" = float_3 @ float_4
    float_3 = float_4 = None
    freqs: "f32[1, s70, 16]" = matmul.transpose(1, 2)
    matmul = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:88 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
    emb: "f32[1, s70, 32]" = torch.cat((freqs, freqs), dim=-1)
    print(f"emb shape {emb.shape}")
    freqs = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:89 in forward, code: cos = emb.cos() * self.attention_scaling
    cos: "f32[1, s70, 32]" = emb.cos()
    cos_1: "f32[1, s70, 32]" = cos * 1.0
    cos = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:90 in forward, code: sin = emb.sin() * self.attention_scaling
    sin: "f32[1, s70, 32]" = emb.sin()
    emb = None
    sin_1: "f32[1, s70, 32]" = sin * 1.0
    sin = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:92 in forward, code: return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
    cos_2: "bf16[1, s70, 32]" = cos_1.to(dtype=torch.bfloat16)
    cos_1 = None
    sin_2: "bf16[1, s70, 32]" = sin_1.to(dtype=torch.bfloat16)
    sin_1 = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:252 in forward, code: query_states = query_states.transpose(1, 2)
    query_states_2: "bf16[1, 64, s70, 64]" = query_states_1.transpose(1, 2)
    query_states_1 = None
    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:260 in forward, code: query_states[..., : self.rotary_ndims],
    query_rot: "bf16[1, 64, s70, 32]" = query_states_2[
        (Ellipsis, slice(None, 32, None))
    ]

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:261 in forward, code: query_states[..., self.rotary_ndims :],
    query_pass: "bf16[1, 64, s70, 32]" = query_states_2[
        (Ellipsis, slice(32, None, None))
    ]
    query_states_2 = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:124 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
    cos_3: "bf16[1, 1, s70, 32]" = cos_2.unsqueeze(1)

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:125 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
    sin_3: "bf16[1, 1, s70, 32]" = sin_2.unsqueeze(1)

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:126 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
    print(query_rot.shape, cos_3.shape)
    mul_2: "bf16[1, 64, s70, 32]" = query_rot * cos_3

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:98 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
    x1: "bf16[1, 64, s70, 16]" = query_rot[(Ellipsis, slice(None, 16, None))]

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:99 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
    x2: "bf16[1, 64, s70, 16]" = query_rot[(Ellipsis, slice(16, None, None))]
    query_rot = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:100 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
    neg: "bf16[1, 64, s70, 16]" = -x2
    x2 = None
    cat_1: "bf16[1, 64, s70, 32]" = torch.cat((neg, x1), dim=-1)
    neg = x1 = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:126 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
    mul_3: "bf16[1, 64, s70, 32]" = cat_1 * sin_3
    cat_1 = None
    q_embed: "bf16[1, 64, s70, 32]" = mul_2 + mul_3
    mul_2 = mul_3 = None

    # File: /home/qizhan/anaconda3/envs/vllm/lib/python3.10/site-packages/transformers/models/persimmon/modeling_persimmon.py:271 in forward, code: query_states = torch.cat((query_rot, query_pass), dim=-1)
    query_states_3: "bf16[1, 64, s70, 64]" = torch.cat((q_embed, query_pass), dim=-1)
    return query_states_3


def test_rotary_vllm(
    l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_: "bf16[16384, 32]",
    l_positions_: "i64[s59]",
    view_4: "bf16[s59, 64, 64]",
):

    # /base.py:121 in forward_static, code: positions = positions.flatten()
    flatten: "i64[s59]" = l_positions_.flatten()
    l_positions_ = None

    # /base.py:123 in forward_static, code: cos_sin = cos_sin_cache.index_select(0, positions)
    index_select: "bf16[s59, 32]" = (
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_.index_select(
            0, flatten
        )
    )
    l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = (
        flatten
    ) = None

    # cos, sin = cos_sin.chunk(2, dim=-1)
    chunk_1 = index_select.chunk(2, dim=-1)
    index_select = None
    getitem_3: "bf16[s59, 16]" = chunk_1[0]
    getitem_4: "bf16[s59, 16]" = chunk_1[1]
    chunk_1 = None

    # query_rot = query[..., :rotary_dim]
    getitem_5: "bf16[s59, 64, 32]" = view_4[(Ellipsis, slice(None, 32, None))]

    # query_pass = query[..., rotary_dim:]
    getitem_6: "bf16[s59, 64, 32]" = view_4[(Ellipsis, slice(32, None, None))]
    view_4 = None

    # cos = cos.unsqueeze(-2).to(x.dtype)
    unsqueeze: "bf16[s59, 1, 16]" = getitem_3.unsqueeze(-2)
    to: "bf16[s59, 1, 16]" = unsqueeze.to(torch.bfloat16)
    unsqueeze = None

    # sin = sin.unsqueeze(-2).to(x.dtype)
    unsqueeze_1: "bf16[s59, 1, 16]" = getitem_4.unsqueeze(-2)
    to_1: "bf16[s59, 1, 16]" = unsqueeze_1.to(torch.bfloat16)
    unsqueeze_1 = None

    # x1, x2 = torch.chunk(x, 2, dim=-1)
    chunk_2 = torch.chunk(getitem_5, 2, dim=-1)
    getitem_5 = None
    getitem_7: "bf16[s59, 64, 16]" = chunk_2[0]
    getitem_8: "bf16[s59, 64, 16]" = chunk_2[1]
    chunk_2 = None

    # o1 = x1 * cos - x2 * sin
    mul: "bf16[s59, 64, 16]" = getitem_7 * to
    mul_1: "bf16[s59, 64, 16]" = getitem_8 * to_1
    sub: "bf16[s59, 64, 16]" = mul - mul_1
    mul = mul_1 = None

    # o2 = x2 * cos + x1 * sin
    mul_2: "bf16[s59, 64, 16]" = getitem_8 * to
    getitem_8 = to = None
    mul_3: "bf16[s59, 64, 16]" = getitem_7 * to_1
    getitem_7 = to_1 = None
    add: "bf16[s59, 64, 16]" = mul_2 + mul_3
    mul_2 = mul_3 = None

    # /common.py:173 in forward_static, code: output = torch.cat((o1, o2), dim=-1)
    cat: "bf16[s59, 64, 32]" = torch.cat((sub, add), dim=-1)
    sub = add = None

    # /base.py:136 in forward_static, code: query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)
    cat_1: "bf16[s59, 64, 64]" = torch.cat((cat, getitem_6), dim=-1)
    return cat_1


if __name__ == "__main__":
    TOKENS = 10
    l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_ = (
        make_rotary_inv_cache(torch.Size([16 * 2]), torch.bfloat16)
    )
    query_states_1: "bf16[1, s70, 64, 64]" = torch.randn(
        1, TOKENS, 64, 64, dtype=torch.bfloat16, device=DEVICE
    )
    l_kwargs_position_ids_ = torch.randint(
        0, 16384, (1, TOKENS), device=DEVICE, dtype=torch.int64
    )
    l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_ = make_rotary_cos_sin_cache(
        torch.Size([16384, 32]), torch.bfloat16, device=DEVICE
    )
    a: "bf16[1, 64, s70, 64]" = test_rotary_transformers(
        l_self_modules_model_modules_language_model_modules_rotary_emb_buffers_inv_freq_,
        l_kwargs_position_ids_,
        query_states_1,
    )
    b: "bf16[s59, 64, 64]" = test_rotary_vllm(
        l_self_modules_layers_modules_0_modules_self_attn_modules_rotary_emb_buffers_cos_sin_cache_,
        l_kwargs_position_ids_.reshape(-1),
        query_states_1.reshape(TOKENS, 64, 64),
    )
    print(a.reshape(64, TOKENS, 64).transpose(0, 1))
    print(b)
    torch.testing.assert_close(a.reshape(64, TOKENS, 64).transpose(0, 1), b)
