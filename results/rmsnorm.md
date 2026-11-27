GPU at start: NVIDIA GeForce GTX 1050, 607 MHz, 405 MHz, 69, [N/A]; at end: NVIDIA GeForce GTX 1050, 1657 MHz, 3504 MHz, 90, [N/A]. Device copy: 97.8 GB/s; theoretical 112.1 GB/s.

| M | N | MB | fused_us | eager_us | speedup | fused_gbps | eager_gbps | fused_pct_copy | fused_pct_theoretical | max_err_fused | max_err_eager |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 4096 | 0.5 | 104.8 | 346.5 | 3.31 | 5.1 | 1.5 | 5 | 5 | 1.9e-03 | 4.1e-03 |
| 4096 | 1024 | 33.6 | 349.1 | 2078.1 | 5.95 | 96.1 | 16.1 | 98 | 86 | 2.0e-03 | 5.8e-03 |
| 4096 | 2048 | 67.1 | 701.1 | 4032.2 | 5.75 | 95.7 | 16.6 | 98 | 85 | 2.0e-03 | 6.2e-03 |
| 4096 | 4096 | 134.2 | 1383.8 | 8806.9 | 6.36 | 97.0 | 15.2 | 99 | 87 | 2.0e-03 | 6.5e-03 |
| 2048 | 8192 | 134.2 | 1385.2 | 8291.3 | 5.99 | 96.9 | 16.2 | 99 | 86 | 2.0e-03 | 5.5e-03 |
