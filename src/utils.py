import torch
from config import DEVICE


def naive_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    name: str,
):
    """
    query/key/value: [seq, n_heads, head_dim]
    """
    assert (
        query.shape == key.shape == value.shape
    ), f"Query, key, and value must have the same shape, got {query.shape}, {key.shape}, {value.shape}"
    sdpa_query = query.transpose(1, 0).contiguous()
    sdpa_key = key.transpose(1, 0).contiguous()
    sdpa_value = value.transpose(1, 0).contiguous()

    sdpa_attn_output = torch._C._nn.scaled_dot_product_attention(
        sdpa_query,
        sdpa_key,
        sdpa_value,
        attn_mask=None,
        dropout_p=0.0,
        scale=None,
        is_causal=False,
    )
    attn_output = sdpa_attn_output.transpose(1, 0).contiguous()
    return attn_output


def make_rotary_inv_cache(shape, dtype, device=DEVICE):
    if len(shape) != 1:
        return torch.zeros(shape, device=device, dtype=dtype)
    dim = shape[0]
    if dim <= 0:
        return torch.zeros(shape, device=device, dtype=dtype)
    base = 10000.0
    idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    inv = base ** (idx / dim)
    inv_freq = 1.0 / inv
    if dim % 2 == 0:
        out = inv_freq
    else:
        out = torch.cat(
            [inv_freq, torch.zeros(1, device=device, dtype=torch.float32)], dim=0
        )
    return out.to(dtype=dtype)


def make_rotary_cos_sin_cache(shape, dtype, device=DEVICE):
    if len(shape) != 2:
        return torch.zeros(shape, device=device, dtype=dtype)
    seq_len, dim2 = shape
    if dim2 <= 0 or seq_len <= 0:
        return torch.zeros(shape, device=device, dtype=dtype)
    half = dim2 // 2
    inv = make_rotary_inv_cache((half,), torch.float32, device=device)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cache = torch.cat([cos, sin], dim=-1)
    if cache.shape[1] != dim2:
        if cache.shape[1] < dim2:
            pad = dim2 - cache.shape[1]
            cache = torch.nn.functional.pad(cache, (0, pad))
        else:
            cache = cache[:, :dim2]
    return cache.to(dtype=dtype)


def special_input_value(name: str, dtype_obj):
    shape = getattr(dtype_obj, "shape", None)
    dtype = getattr(dtype_obj, "dtype", torch.float32)
    if shape is None:
        return None
    lname = name.lower()
    if "inv_cache" in lname or ("inv" in lname and "cache" in lname):
        return make_rotary_inv_cache(shape, dtype)
    if (
        "sin_cos_cache" in lname
        or ("cos" in lname and "sin" in lname and "cache" in lname)
        or "rotary_cache" in lname
    ):
        return make_rotary_cos_sin_cache(shape, dtype)
    return None


# patch in place
torch.ops.vllm.unified_attention_with_output = naive_attention


def hf_to_vllm_qkv(weight: torch.Tensor, num_heads: int):
    hidden = weight.shape[1]
    head_dim = hidden // num_heads
    return (
        weight.view(num_heads, 3, head_dim, hidden)
        .permute(1, 0, 2, 3)
        .reshape(3 * hidden, hidden)
    )


def hf_to_vllm_qkv_bias(bias: torch.Tensor, num_heads: int):
    head_dim = bias.shape[0] // (3 * num_heads)
    return (
        bias.view(num_heads, 3, head_dim)
        .permute(1, 0, 2)
        .reshape(3 * num_heads * head_dim)
    )
