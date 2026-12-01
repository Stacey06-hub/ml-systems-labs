# Lab 8 - Combined Optimization Results

Quantization backend: fbgemm

| Variant | Accuracy (%) | Latency (ms) | Size (MB) |
|---|---:|---:|---:|
| baseline | 92.44 | 2.008 | 3.74 |
| pruned | 91.85 | 1.364 | 2.75 |
| distilled | 89.44 | 0.398 | 0.31 |
| dynamic_quant | 92.47 | 2.628 | 1.15 |
| static_quant | 92.46 | 0.977 | 0.95 |
| pruned_dynamic_quant | 91.87 | 1.663 | 0.81 |
| distilled_dynamic_quant | 89.46 | 0.705 | 0.10 |

Note: Static quantization metrics are reused from Task 3. Other variants were measured in Task 5. Dynamic quantization applies to Linear layers only.
