\# LAB 9: BENCHMARKING AND ACCELERATION CONCEPTS



\## 1. Introduction



The purpose of this lab was to benchmark the performance of a Fashion-MNIST Convolutional Neural Network (CNN) using different performance measurements and acceleration techniques.



The experiments evaluated inference latency, throughput, CPU thread scaling, matrix multiplication performance, memory bandwidth, energy consumption, carbon emissions and runtime performance using PyTorch and ONNX Runtime.



\## 2. Experimental Environment



\- Processor: 13th Gen Intel Core i7-1355U

\- CPU cores: 10 (2 Performance cores and 8 Efficient cores)

\- Logical threads: 12

\- Operating system: Windows

\- Python: 3.12

\- Framework: PyTorch 2.3.1

\- ONNX Runtime: 1.18.0

\- Benchmark device: CPU

\- Random seed: 42



\## 3. Task 1: Benchmark Protocol



A benchmark protocol was prepared before collecting measurements.



The workload was single-sample inference using the Fashion-MNIST CNN.



The benchmark configuration included:



\- Warm-up iterations: 10

\- Timed repetitions: 100

\- Random seed: 42

\- Device: CPU



Controlled conditions included closing unnecessary applications, keeping the laptop connected to power and using consistent model inputs and software settings.



\## 4. Task 2: Single-Sample Latency



The model was evaluated using 10 warm-up iterations followed by 100 timed inference repetitions.



Results:



\- p50 latency: 2.2920 ms

\- p95 latency: 4.0336 ms

\- p99 latency: 4.9309 ms

\- Mean latency: 2.4764 ms

\- Throughput: 403.80 samples per second



The p50 represents typical inference latency, while p95 and p99 show slower inference cases.



The histogram was saved as latency\_histogram.png.



Note: A randomly generated input tensor was used rather than an actual Fashion-MNIST image. Therefore, this experiment measures model inference performance, not classification accuracy.



\## 5. Task 3: Throughput Against Batch Size



The model was evaluated using batch sizes of 1, 2, 4, 8, 16, 32, 64 and 128.



Results:



| Batch size | Throughput (samples/sec) |

|---|---:|

| 1 | 195.57 |

| 2 | 195.56 |

| 4 | 240.03 |

| 8 | 256.92 |

| 16 | 231.08 |

| 32 | 353.50 |

| 64 | 370.99 |

| 128 | 330.67 |



The highest measured throughput was 370.99 samples per second at batch size 64.



Throughput decreased at batch size 128, suggesting that larger batches do not always improve CPU performance.



The throughput graph was saved as throughput\_vs\_batch\_size.png.



\## 6. Task 4: CPU Thread Scaling



The model was benchmarked using 1, 2, 4, 8 and 10 CPU threads.



Results:



| Threads | Batch latency (ms) | Throughput (samples/sec) |

|---|---:|---:|

| 1 | 54.6006 | 586.07 |

| 2 | 32.4384 | 986.48 |

| 4 | 30.1383 | 1061.77 |

| 8 | 20.5295 | 1558.73 |

| 10 | 20.7254 | 1544.00 |



Performance improved up to 8 threads. At 10 threads, a small performance reduction occurred.



The measured speedup was below ideal linear scaling because parallel execution introduces overhead and CPU resource contention.



The speedup graph was saved as thread\_scaling.png.



\## 7. Task 5: Roofline-Style Experiment



\### 7.1 Matrix Multiplication



Matrix multiplication was benchmarked using sizes 128, 256, 512, 1024 and 2048.



Results:



| Matrix size | Achieved performance |

|---|---:|

| 128 × 128 | 48.6183 GFLOP/s |

| 256 × 256 | 63.7093 GFLOP/s |

| 512 × 512 | 50.5286 GFLOP/s |

| 1024 × 1024 | 61.4065 GFLOP/s |

| 2048 × 2048 | 63.8050 GFLOP/s |



The highest measured performance was approximately 63.81 GFLOP/s.



\### 7.2 Element-Wise Addition



An element-wise addition experiment was conducted using 10 million float32 elements.



Measured memory bandwidth: 11.0477 GB/s.



The bandwidth calculation considered reading two input arrays and writing one output array.



\### 7.3 Workload Classification



Matrix multiplication is considered compute-intensive because it performs many arithmetic operations.



Element-wise addition is considered memory-intensive because it transfers large amounts of data while performing relatively few arithmetic operations.



The CPU used was an Intel Core i7-1355U.



The measured performance values are experimental results, not the theoretical peak specifications of the processor.



\## 8. Task 6: Energy and Carbon Estimation



CodeCarbon was used to estimate energy-related carbon emissions for one training run and one inference run.



Results:



| Workload | Estimated emissions |

|---|---:|

| Training | 4.6295558e-06 kg CO2eq |

| Inference | 9.1075321e-07 kg CO2eq |



The training experiment used one epoch and 256 synthetic training samples.



The inference experiment performed 100 model inference runs.



These results are estimates rather than direct electricity-meter measurements. Short experiments, hardware monitoring resolution, electricity carbon intensity and background processes can affect the estimates.



The energy and carbon results were saved in energy\_carbon\_results.json.



\## 9. Task 7: PyTorch Versus ONNX Runtime



PyTorch and ONNX Runtime were compared using the same baseline CNN, CPU device and input sample.



Both runtimes used 10 warm-up iterations and 100 timed repetitions.



Results:



| Metric | PyTorch | ONNX Runtime |

|---|---:|---:|

| Mean latency | 2.5366 ms | 0.8937 ms |

| p50 latency | 2.4247 ms | 0.8546 ms |

| Throughput | 394.22 | 1118.94 samples/sec |



ONNX Runtime achieved a measured speedup of approximately 2.838 times compared with PyTorch.



The maximum numerical output difference was 0.00000143, indicating very close numerical agreement.



The comparison used one benchmark session. Additional independent trials would be needed to determine whether the speed difference exceeds run-to-run variation.



\## 10. Overall Discussion



The experiments demonstrated that model performance depends on batch size, CPU thread configuration and runtime implementation.



The highest measured throughput in the batch-size experiment occurred at batch size 64.



The highest throughput in the CPU thread experiment occurred at 8 threads.



Matrix multiplication demonstrated compute-intensive behaviour, while element-wise addition demonstrated memory-intensive behaviour.



CodeCarbon provided estimated emissions for training and inference, demonstrating how environmental impact can be considered when evaluating machine learning systems.



ONNX Runtime achieved lower measured latency than PyTorch in the final comparison while maintaining close numerical agreement.



\## 11. Limitations



\- Some benchmarks used randomly generated input tensors rather than real Fashion-MNIST samples.

\- CPU timings may vary because of background processes and system conditions.

\- The thread and throughput experiments were measured in individual runs.

\- CodeCarbon measurements were short estimates and not direct power measurements.

\- The roofline experiment did not directly measure the processor's theoretical peak performance.

\- The PyTorch and ONNX comparison requires additional independent trials to establish statistical significance.



\## 12. Conclusion



Lab 9 demonstrated practical benchmarking and acceleration concepts for machine learning systems.



The experiments measured latency, throughput, CPU scaling, compute performance, memory bandwidth, estimated carbon emissions and runtime performance.



The results showed that careful benchmarking and hardware-aware optimisation are important for building efficient machine learning systems.



All experiment results and plots were saved in the lab09/results directory.

