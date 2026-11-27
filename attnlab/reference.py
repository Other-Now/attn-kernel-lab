"""Baselines and the fp32 reference every kernel is checked against before it is timed."""
import math

import torch
import torch.nn.functional as F


def reference(q, k, v, causal=False):
    """fp32 attention, one (batch, head) at a time so S=8192 fits. Returns fp32."""
    B, H, S, D = q.shape
    out = torch.empty(B, H, S, D, dtype=torch.float32, device=q.device)
    mask = torch.ones(S, S, dtype=torch.bool, device=q.device).tril() if causal else None
    for b in range(B):
        for h in range(H):
            s = (q[b, h].float() @ k[b, h].float().T) / math.sqrt(D)
            if causal:
                s.masked_fill_(~mask, float("-inf"))
            out[b, h] = s.softmax(-1) @ v[b, h].float()
            del s
    return out


def naive(q, k, v, causal=False):
    """What a first PyTorch implementation looks like: materialises the S x S score matrix in fp16."""
    S, D = q.shape[-2], q.shape[-1]
    s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
    if causal:
        s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool, device=q.device).tril(), float("-inf"))
    return s.softmax(-1) @ v


def sdpa(q, k, v, causal=False):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def sdpa_backend(q, k, v, causal=False):
    """Which fused SDPA backend accepts these inputs on this GPU (flash needs sm_80+)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    for b in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(b):
                F.scaled_dot_product_attention(q[:1, :1], k[:1, :1], v[:1, :1], is_causal=causal)
            return b.name
        except RuntimeError:
            continue
    return "none"


def flops(B, H, S, D, causal):
    f = 4.0 * B * H * S * S * D  # QK^T and PV, 2 flops per multiply-add each
    return f / 2 if causal else f
