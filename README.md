# attn-kernel-lab

Fused attention forward (FlashAttention-style: K/V tiling, online softmax, causal mask) written twice, in **CUDA C++**
and in **Triton**, plus a fused **residual add + RMSNorm** in Triton. Every kernel is checked against an fp32 reference
before it is timed, and benchmarked against naive PyTorch attention and `torch.nn.functional.scaled_dot_product_attention`.

Results: in progress (benchmarks run on a GTX 1050, sm_61).

```
pip install torch==2.6.0 triton-windows<3.3 pytest     # Linux: triton==3.2.0
python -m pytest -q tests
python bench/bench_attn.py
python bench/bench_rmsnorm.py
```
