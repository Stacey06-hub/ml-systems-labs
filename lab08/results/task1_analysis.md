\# Lab 8 – Task 1: Manual Quantization



\## Objective

To manually quantize a weight tensor using 8-bit, 4-bit and 2-bit representations, reconstruct the floating-point values and measure reconstruction error using Mean Squared Error (MSE).



\## Method

The experiment used the actual `features.2.weight` tensor from the Lab 7 baseline CNN checkpoint. The tensor shape was (64, 32, 3, 3).



Symmetric quantization was performed with zero-point 0. The scale was calculated using the maximum absolute weight divided by the maximum positive integer value for each bit width. Quantized values were reconstructed into floating-point values.



Both per-tensor and per-channel scaling were evaluated.



\## Results



| Method | Bit width | MSE |

|---|---:|---:|

| Per-tensor | 8 | 0.0000014055 |

| Per-tensor | 4 | 0.0004599729 |

| Per-tensor | 2 | 0.0043668537 |

| Per-channel | 8 | 0.0000003031 |

| Per-channel | 4 | 0.0000999127 |

| Per-channel | 2 | 0.0031469250 |



\## Conclusions



1\. Increasing quantization precision reduced reconstruction error. The 8-bit representation produced the lowest MSE, while 2-bit quantization produced the highest.

2\. Per-channel quantization achieved lower MSE than per-tensor quantization at all tested bit widths.

3\. Per-channel scaling is a more accurate approach for this weight tensor, while lower bit widths offer greater compression at the cost of increased reconstruction error.



\## Evidence

\- `manual\_quantization\_results.json`

\- `manual\_quantization\_mse.png`

\- `manual\_quantization.py`

