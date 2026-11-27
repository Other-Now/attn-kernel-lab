"""Python side of csrc/attn.cu. Tile shapes here must match the entry points there."""
import math

import torch

from .cuda_loader import ROOT, Module, arch, build

# name -> (rows per block, threads per block); the kernel name gets _d64 / _d128 appended
KERNELS = {
    "naive": {64: (128, 128), 128: (128, 128)},
    "flash_v1": {64: (64, 256), 128: (32, 128)},
    "flash_v2": {64: (64, 256), 128: (32, 128)},
    "flash_v3": {64: (64, 128), 128: (32, 128)},
}
_mod = None


def module():
    global _mod
    if _mod is None:
        _mod = Module(build(ROOT / "csrc" / "attn.cu", arch()))
    return _mod


def attention(q, k, v, causal=False, kernel="flash_v2"):
    """q, k, v: [B, H, S, D] fp16 contiguous on the GPU. Returns O like q."""
    B, H, S, D = q.shape
    assert q.dtype == k.dtype == v.dtype == torch.float16 and q.is_cuda
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    rows, threads = KERNELS[kernel][D]
    assert S % 64 == 0, "S must be a multiple of 64"
    o = torch.empty_like(q)
    scale_log2 = 1.0 / math.sqrt(D) * math.log2(math.e)
    module().launch(f"{kernel}_d{D}", (math.ceil(S / rows), B * H), (threads,), q, k, v, o, S, scale_log2,
                    int(causal))
    return o
