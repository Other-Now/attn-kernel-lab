| range | iterations | kernels | GPU busy us | GPU idle between kernels us | wall us (incl. sync) |
|---|---|---|---|---|---|
| eager M=16 | 30 | 9 | 54.6 | 274.1 | 407.9 |
| fused M=16 | 30 | 1 | 4.7 | 0.0 | 192.0 |
| eager M=4096 | 30 | 9 | 8741.1 | 27.5 | 8965.0 |
| fused M=4096 | 30 | 1 | 1371.7 | 0.0 | 1706.2 |

- eager M=16: elementwise_kernel, reduce_kernel, unrolled_elementwise_kernel, vectorized_elementwise_kernel
- fused M=16: _add_rmsnorm
- eager M=4096: elementwise_kernel, reduce_kernel, unrolled_elementwise_kernel, vectorized_elementwise_kernel
- fused M=4096: _add_rmsnorm
