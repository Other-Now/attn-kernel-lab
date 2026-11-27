"""Launch a Triton kernel's cubin through the CUDA driver API instead of Triton's generated C launcher.

Triton compiles each kernel to a cubin (GPU code) and, on first launch, also compiles a small native launcher module
(a .pyd/.so). On the Windows dev box, Smart App Control blocks those unsigned launcher DLLs. The cubin itself is not a
Windows binary, so here Triton only compiles (`warmup=True`) and attnlab.cuda_loader launches the cubin, exactly as it
does for csrc/attn.cu. On Linux Triton's own launcher is used.

Only plain kernels are supported: pointer, int32 and float32 arguments, no autotuning, no scratch memory.
"""
import os

import torch

from .cuda_loader import Module

USE_DRIVER = (os.environ.get("ATTNLAB_TRITON_LAUNCH", "driver" if os.name == "nt" else "triton") == "driver"
              and os.environ.get("TRITON_INTERPRET") != "1")
_cache = {}


def launch(fn, grid, args, constexprs, num_warps):
    """args: non-constexpr arguments in signature order (tensors, ints, floats)."""
    if not USE_DRIVER:
        kw = {} if os.environ.get("TRITON_INTERPRET") == "1" else {"num_warps": num_warps, "num_stages": 1}
        fn[grid](*args, **constexprs, **kw)
        return
    assert not any(isinstance(a, int) and a == 1 for a in args), "Triton turns int args equal to 1 into constants"
    key = (fn, tuple(sorted(constexprs.items())), num_warps,
           tuple((a.dtype, a.data_ptr() % 16 == 0) if isinstance(a, torch.Tensor)
                 else (type(a), isinstance(a, int) and (a == 1 or a % 16 == 0)) for a in args))
    entry = _cache.get(key)
    if entry is None:
        k = fn.warmup(*args, **constexprs, grid=grid, num_warps=num_warps, num_stages=1)
        assert k.metadata.num_warps == num_warps
        entry = _cache[key] = (Module(k.asm["cubin"]), k.name, k.metadata.shared)
    mod, name, shared = entry
    mod.launch(name, grid, (32 * num_warps,), *args, shared=shared)
