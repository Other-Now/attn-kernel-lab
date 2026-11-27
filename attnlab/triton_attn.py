"""FlashAttention-style forward in Triton. fp16 in and out, fp32 math.

On sm_61 the operands are upcast to fp32 straight after the load and tl.dot runs with input_precision="ieee": Triton
3.2 cannot convert fp16 operands for a dot on Pascal (no mma), and fp32 FMA is the fast path on that card anyway. On
an sm_80+ GPU set ATTNLAB_TRITON_FP16_DOT=1 to keep fp16 operands and use tensor cores.
"""
import math, os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
FP16_DOT = os.environ.get("ATTNLAB_TRITON_FP16_DOT") == "1"


@triton.jit
def _tile(acc, m, l, q, K, V, kv_base, n0, offs_m, offs_n, offs_d, D: tl.constexpr, MASK: tl.constexpr,
          FP16: tl.constexpr):
    kt = tl.load(K + kv_base + (n0 + offs_n)[None, :] * D + offs_d[:, None])  # [D, BN]
    if FP16:
        s = tl.dot(q, kt)
    else:
        s = tl.dot(q, kt.to(tl.float32), input_precision="ieee")
    if MASK:
        s = tl.where(offs_m[:, None] >= (n0 + offs_n)[None, :], s, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    p = tl.exp2(s - m_new[:, None])
    a = tl.exp2(m - m_new)
    l = l * a + tl.sum(p, 1)
    v = tl.load(V + kv_base + (n0 + offs_n)[:, None] * D + offs_d[None, :])  # [BN, D]
    if FP16:
        acc = acc * a[:, None] + tl.dot(p.to(tl.float16), v)
    else:
        acc = acc * a[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee")
    return acc, m_new, l


@triton.jit
def _fwd(Q, K, V, O, S, scale_log2, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, CAUSAL: tl.constexpr,
         FP16: tl.constexpr):
    pid_m = tl.program_id(0)
    base = tl.program_id(1).to(tl.int64) * S * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    if FP16:
        q = (q.to(tl.float32) * scale_log2).to(tl.float16)
    else:
        q = q.to(tl.float32) * scale_log2
    m = tl.full([BM], float("-inf"), tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    if CAUSAL:
        # tiles left of the diagonal need no mask; only the last BM // BN tiles do
        for n0 in range(0, pid_m * BM, BN):
            acc, m, l = _tile(acc, m, l, q, K, V, base, n0, offs_m, offs_n, offs_d, D, False, FP16)
        for n0 in range(pid_m * BM, (pid_m + 1) * BM, BN):
            acc, m, l = _tile(acc, m, l, q, K, V, base, n0, offs_m, offs_n, offs_d, D, True, FP16)
    else:
        for n0 in range(0, S, BN):
            acc, m, l = _tile(acc, m, l, q, K, V, base, n0, offs_m, offs_n, offs_d, D, False, FP16)
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], (acc / l[:, None]).to(tl.float16))


# Tile sizes per head dim, chosen by bench/tune_triton.py on the GTX 1050 (results/triton_tune.csv).
CONFIGS = {64: dict(BM=64, BN=32, num_warps=4), 128: dict(BM=32, BN=32, num_warps=4)}


def attention(q, k, v, causal=False, BM=None, BN=None, num_warps=None):
    B, H, S, D = q.shape
    assert q.dtype == torch.float16 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    c = dict(CONFIGS[D])
    c.update({k_: v_ for k_, v_ in (("BM", BM), ("BN", BN), ("num_warps", num_warps)) if v_ is not None})
    assert S % c["BM"] == 0 and c["BM"] % c["BN"] == 0
    o = torch.empty_like(q)
    scale_log2 = 1.0 / math.sqrt(D) * math.log2(math.e)
    kw = {} if INTERPRET else {"num_warps": c["num_warps"], "num_stages": 1}
    _fwd[(S // c["BM"], B * H)](q, k, v, o, S, scale_log2, D=D, BM=c["BM"], BN=c["BN"], CAUSAL=causal,
                                FP16=FP16_DOT, **kw)
    return o
