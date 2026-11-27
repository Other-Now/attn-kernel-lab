"""Correctness before speed. Every kernel is compared with an fp32 reference.

On a CUDA machine all kernels run. With TRITON_INTERPRET=1 and no GPU (CI) only the Triton kernels run, on the CPU.
"""
import os, sys, pathlib

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from attnlab import triton_attn, triton_rmsnorm  # noqa: E402
from attnlab.reference import reference  # noqa: E402

GPU = torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1"
DEV = "cuda" if GPU else "cpu"
ATOL = 4e-3  # fp16 output rounding is ~1e-3 at |o| ~ 1


def qkv(B, H, S, D, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(B, H, S, D, generator=g) * scale).half().to(DEV) for _ in range(3)]


def check(o, ref, atol=ATOL):
    assert torch.isfinite(o).all()
    err = (o.float() - ref).abs().max().item()
    assert err < atol, err
    return err


SHAPES = [(1, 2, 128, 64), (2, 1, 192, 128)] if not GPU else [(1, 2, 128, 64), (2, 3, 256, 64), (1, 2, 320, 128),
                                                             (2, 2, 1024, 128)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_triton_attention(shape, causal):
    q, k, v = qkv(*shape)
    D = shape[-1]
    bm = 64 if D == 64 else 32
    check(triton_attn.attention(q, k, v, causal, BM=bm, BN=32), reference(q, k, v, causal))


def test_triton_attention_large_logits():
    # scores ~ +-100: a softmax without the running max would overflow exp()
    q, k, v = qkv(1, 1, 128, 64, seed=3, scale=4.0)
    check(triton_attn.attention(q, k, v, True, BM=64, BN=32), reference(q, k, v, True), atol=8e-3)


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU")
@pytest.mark.parametrize("kernel", ["naive", "flash_v1", "flash_v2", "flash_v3"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_attention(kernel, shape, causal):
    from attnlab import cuda_attn
    q, k, v = qkv(*shape)
    check(cuda_attn.attention(q, k, v, causal, kernel), reference(q, k, v, causal))


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU")
def test_cuda_attention_large_logits():
    from attnlab import cuda_attn
    q, k, v = qkv(1, 1, 256, 128, seed=3, scale=4.0)
    for kern in cuda_attn.KERNELS:
        check(cuda_attn.attention(q, k, v, True, kern), reference(q, k, v, True), atol=8e-3)


@pytest.mark.skipif(not GPU, reason="needs a CUDA GPU")
def test_cuda_rows_do_not_leak_across_heads():
    # each (batch, head) must only see its own K/V: perturb head 1, head 0's output must not move
    from attnlab import cuda_attn
    q, k, v = qkv(1, 2, 128, 64)
    o1 = cuda_attn.attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[0, 1] += 1
    v2[0, 1] -= 1
    o2 = cuda_attn.attention(q, k2, v2)
    assert torch.equal(o1[0, 0], o2[0, 0]) and not torch.equal(o1[0, 1], o2[0, 1])


@pytest.mark.parametrize("M,N", [(7, 64), (5, 1000), (3, 4096)])
def test_rmsnorm(M, N):
    g = torch.Generator().manual_seed(1)
    x, r = [torch.randn(M, N, generator=g).half().to(DEV) for _ in range(2)]
    w = (torch.rand(N, generator=g) + 0.5).half().to(DEV)
    y, h = triton_rmsnorm.add_rmsnorm(x, r, w)
    hf = x.float() + r.float()
    yf = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    assert (h.float() - hf).abs().max().item() < 4e-3
    assert (y.float() - yf).abs().max().item() < 1e-2
    if GPU:
        ye, he = triton_rmsnorm.add_rmsnorm_eager(x, r, w)
        assert torch.equal(he, h) and (ye.float() - yf).abs().max().item() < 1e-2
