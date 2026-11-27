"""Fused residual add + RMSNorm, as in every pre-norm transformer block:

    h = x + residual          (kept: it is the next block's residual)
    y = h / sqrt(mean(h^2) + eps) * w

Eager PyTorch runs this as a chain of elementwise and reduction kernels, each a round trip to DRAM. Fused, it reads
x, residual and w once and writes h and y once: 4 * M * N * 2 bytes for fp16, plus w.
"""
import os

import torch
import triton
import triton.language as tl

from . import triton_driver

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _add_rmsnorm(X, R, W, H, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    tl.store(H + row * N + cols, h.to(tl.float16), mask=mask)
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, 0) / N + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * N + cols, (h * rstd * w).to(tl.float16), mask=mask)


def add_rmsnorm(x, residual, w, eps=1e-6):
    """x, residual: [M, N] fp16; w: [N] fp16. Returns (y, h)."""
    M, N = x.shape
    assert x.dtype == residual.dtype == w.dtype == torch.float16 and x.is_contiguous() and residual.is_contiguous()
    h, y = torch.empty_like(x), torch.empty_like(x)
    block = triton.next_power_of_2(N)
    triton_driver.launch(_add_rmsnorm, (M,), (x, residual, w, h, y, N, float(eps)), dict(BLOCK=block),
                         num_warps=min(16, max(4, block // 512)))
    return y, h


def add_rmsnorm_eager(x, residual, w, eps=1e-6):
    """The usual PyTorch module code (Llama-style RMSNorm, fp32 statistics)."""
    h = x + residual
    hf = h.float()
    var = hf.pow(2).mean(-1, keepdim=True)
    y = w * (hf * torch.rsqrt(var + eps)).to(torch.float16)
    return y, h


def bytes_moved(M, N):
    return 4 * M * N * 2 + N * 2
