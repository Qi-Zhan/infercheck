import torch
import math
from config import DEVICE

_UNIFIED_ATTENTION_CONFIG: dict | None = None


def configure_unified_attention_from_config_dict(config: dict | None) -> None:
    global _UNIFIED_ATTENTION_CONFIG
    _UNIFIED_ATTENTION_CONFIG = dict(config) if config is not None else None


def reset_unified_attention_config() -> None:
    configure_unified_attention_from_config_dict(None)


def _resolve_unified_attention_scale(
    config: dict | None,
    name: str | None,
    head_dim: int,
) -> float | None:
    if config is None:
        return None
    if config.get("model_type") != "jais":
        return None
    scale_qk_dot_by_d = config.get("mup_scale_qk_dot_by_d")
    if scale_qk_dot_by_d is None:
        scale_qk_dot_by_d = config.get("scale_qk_dot_by_d")
    if scale_qk_dot_by_d:
        return 1.0 / float(head_dim)
    return None


def _should_force_jais_alibi(
    config: dict | None,
    name: str | None,
) -> bool:
    if config is None:
        return False
    if config.get("model_type") != "jais":
        return False
    if not config.get("infercheck_force_jais_alibi"):
        return False
    if name is None:
        return False
    return name.startswith("transformer.h.") and name.endswith(".attn.attn")


def _get_jais_alibi_slopes(num_heads: int) -> list[float]:
    def get_slopes_power_of_2(n: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio**i for i in range(n)]

    if math.log2(num_heads).is_integer():
        return get_slopes_power_of_2(num_heads)
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    return get_slopes_power_of_2(closest_power_of_2) + _get_jais_alibi_slopes(
        2 * closest_power_of_2
    )[0::2][: num_heads - closest_power_of_2]


def _make_jais_alibi_bias(
    config: dict,
    *,
    num_heads: int,
    query_length: int,
    key_length: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    slopes = torch.tensor(
        _get_jais_alibi_slopes(num_heads),
        device=device,
        dtype=torch.float32,
    ).unsqueeze(-1)
    context_position = torch.arange(
        query_length,
        device=device,
        dtype=torch.float32,
    )[:, None]
    memory_position = torch.arange(
        key_length,
        device=device,
        dtype=torch.float32,
    )[None, :]
    relative_position = (memory_position - context_position).abs()
    relative_position = relative_position.unsqueeze(0).expand(num_heads, -1, -1)

    alibi_scaling = config.get("alibi_scaling")
    if alibi_scaling is None:
        scale = 1.0
    elif alibi_scaling.get("factor") is not None:
        scale = alibi_scaling["factor"]
    elif relative_position.shape[-1] > alibi_scaling["train_seq_len"]:
        scale = relative_position.shape[-1] / alibi_scaling["train_seq_len"]
    else:
        scale = 1.0

    return ((slopes / -scale).unsqueeze(1) * relative_position).to(dtype=dtype)


def _manual_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None,
    additive_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    manual_query = query.transpose(1, 0).contiguous()
    manual_key = key.transpose(1, 0).contiguous()
    manual_value = value.transpose(1, 0).contiguous()
    logits = torch.matmul(manual_query, manual_key.transpose(-1, -2))
    if scale is None:
        logits = logits / (query.shape[-1] ** 0.5)
    else:
        logits = logits * scale

    query_length, key_length = manual_query.shape[-2], manual_key.shape[-2]
    causal_mask = torch.tril(
        torch.ones((query_length, key_length), device=logits.device, dtype=torch.bool)
    )
    mask_value = torch.full(
        [],
        torch.finfo(logits.dtype).min,
        device=logits.device,
        dtype=logits.dtype,
    )
    logits = torch.where(causal_mask.unsqueeze(0), logits, mask_value)
    if additive_bias is not None:
        logits = logits + additive_bias.to(device=logits.device, dtype=logits.dtype)

    probs = torch.softmax(logits, dim=-1)
    return torch.matmul(probs, manual_value).transpose(1, 0).contiguous()


def naive_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    name: str,
):
    """
    query/key/value: [seq, n_heads, head_dim]
    """
    enable_gqa = False
    if query.shape != key.shape or query.shape != value.shape:
        assert (
            query.ndim == key.ndim == value.ndim == 3
        ), f"Expected 3D q/k/v, got {query.shape}, {key.shape}, {value.shape}"
        assert (
            query.shape[0] == key.shape[0] == value.shape[0]
        ), f"Sequence dims must match, got {query.shape}, {key.shape}, {value.shape}"
        assert (
            query.shape[2] == key.shape[2] == value.shape[2]
        ), f"Head dims must match, got {query.shape}, {key.shape}, {value.shape}"
        q_heads = query.shape[1]
        kv_heads = key.shape[1]
        assert (
            key.shape[1] == value.shape[1]
        ), f"Key/value head counts must match, got {key.shape}, {value.shape}"
        assert q_heads >= kv_heads, f"Unsupported head layout: q={q_heads}, kv={kv_heads}"
        assert (
            q_heads % kv_heads == 0
        ), f"Unsupported GQA head layout: q={q_heads}, kv={kv_heads}"
        enable_gqa = True

    sdpa_query = query.transpose(1, 0).contiguous()
    sdpa_key = key.transpose(1, 0).contiguous()
    sdpa_value = value.transpose(1, 0).contiguous()
    scale = _resolve_unified_attention_scale(
        _UNIFIED_ATTENTION_CONFIG,
        name,
        query.shape[-1],
    )
    if _should_force_jais_alibi(_UNIFIED_ATTENTION_CONFIG, name):
        assert (
            not enable_gqa
        ), "JAIS ALiBi special-case does not support GQA layouts"
        assert _UNIFIED_ATTENTION_CONFIG is not None
        return _manual_causal_attention(
            query,
            key,
            value,
            scale=scale,
            additive_bias=_make_jais_alibi_bias(
                _UNIFIED_ATTENTION_CONFIG,
                num_heads=query.shape[1],
                query_length=query.shape[0],
                key_length=key.shape[0],
                device=query.device,
                dtype=query.dtype,
            ),
        )

    sdpa_attn_output = torch.nn.functional.scaled_dot_product_attention(
        sdpa_query,
        sdpa_key,
        sdpa_value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=True,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    attn_output = sdpa_attn_output.transpose(1, 0).contiguous()
    return attn_output

# we assume scale is None, is_causal is True, and attn_mask is None here
torch.ops.vllm.unified_attention_with_output = naive_attention


def all_reduce(a, b, **kwargs):
    return a + b


torch.ops.vllm.all_reduce = all_reduce


def make_rotary_inv_cache(shape, dtype, device=DEVICE):
    assert len(shape) >= 1, "Rotary inv cache must be at least 1D"
    dim = shape[0]
    assert dim > 0, "Rotary inv cache dimension must be positive"
    base = 10000.0
    idx = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    inv = base ** (idx / dim)
    inv_freq = 1.0 / inv
    assert dim % 2 == 0
    return inv_freq.to(dtype=dtype)


_inv_cache_dict = None


def make_rotary_cos_sin_cache(shape, dtype, device=DEVICE):
    assert len(shape) >= 2, "Rotary cos/sin cache must be at least 2D"
    seq_len, dim2 = shape[0], shape[-1]
    if _inv_cache_dict is not None:
        inv = _inv_cache_dict
    else:
        inv = make_rotary_inv_cache((dim2,), torch.float32, device=device)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cache = torch.cat([cos, sin], dim=-1)
    for _ in shape[1:-1]:
        cache = cache.unsqueeze(1)
    return cache.to(dtype=dtype)


def make_rotary_freqs_ci(shape, dtype, device=DEVICE):
    assert len(shape) >= 2, "Rotary freqs_ci must be at least 2D"
    seq_len = shape[0]
    complex_dim = shape[-1]
    real_dim = complex_dim * 2
    inv = make_rotary_inv_cache((real_dim,), torch.float32, device=device)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv)
    freqs = torch.polar(torch.ones_like(angles), angles)
    for _ in shape[1:-1]:
        freqs = freqs.unsqueeze(1)
    return freqs.to(dtype=dtype)


def rotary_cos_sin_cache_from_inv(
    inv_freq: torch.Tensor,
    seq_len: int,
    dtype: torch.dtype | str,
) -> torch.Tensor:
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    inv = inv_freq.to(dtype=torch.float32)
    positions = torch.arange(seq_len, device=inv.device, dtype=torch.float32)
    angles = torch.outer(positions, inv)
    cos = torch.cos(angles)
    sin = torch.sin(angles)
    cache = torch.cat([cos, sin], dim=-1)
    return cache.to(dtype=dtype)


def special_input_value(name: str, dtype_obj):
    shape = dtype_obj.shape
    dtype = getattr(dtype_obj, "dtype", torch.float32)
    if shape is None:
        return None
    lname = name.lower()
    if "inv_freqs" in lname or ("inv" in lname and "freq" in lname):
        shape = dtype_obj.shape
        shape = list(shape)
        shape[0] *= 2
        shape = tuple(shape)
        inv_cache = make_rotary_inv_cache(shape, dtype)
        global _inv_cache_dict
        _inv_cache_dict = inv_cache
        return inv_cache
    if (
        "cos_sin_cache" in lname
        or ("cos" in lname and "sin" in lname and "cache" in lname)
        or "rotary_cache" in lname
    ):
        return make_rotary_cos_sin_cache(shape, dtype)
    if "freqs_ci" in lname or ("rotary" in lname and "freq" in lname and "ci" in lname):
        return make_rotary_freqs_ci(shape, dtype)
    return None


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


# determine which graph each node belongs to
def graph_index_of(n, gs) -> int:
    for i, g in enumerate(gs):
        if n.id in g.id2node:
            return i
    return -1  # new_added nodes


from safetensors.torch import load_file
from safetensors import safe_open


def load_any(path):
    if path.endswith(".safetensors"):
        # Keep state dicts on CPU. Large models such as Llama-3-8B do not fit
        # if we eagerly materialize every tensor on a single GPU during
        # infer_input.
        state_dict = load_file(path, device="cpu")
        with safe_open(path, framework="pt", device="cpu") as f:
            if header := f.metadata():
                for key, value in header.items():
                    state_dict[key] = state_dict[value]
        return state_dict
    elif path.endswith(".pth") or path.endswith(".pt"):
        return torch.load(path, map_location="cpu", weights_only=True)
    else:
        raise ValueError("Unknown format")
