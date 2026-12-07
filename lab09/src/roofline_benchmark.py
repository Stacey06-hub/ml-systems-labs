
import os
import json
import time
import platform

import numpy as np
import torch
import matplotlib.pyplot as plt

# Reproducibility and CPU settings
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(1)

# Locate repository
ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

# Matrix multiplication benchmark
sizes = [128, 256, 512, 1024, 2048]
matmul_results = []

print("\nLAB 9 - TASK 5: ROOFLINE-STYLE BENCHMARK")
print("----------------------------------------")

for n in sizes:
    a = torch.randn(n, n)
    b = torch.randn(n, n)

    # Warm-up
    for _ in range(3):
        torch.matmul(a, b)

    repetitions = 10 if n <= 1024 else 3
    timings = []

    for _ in range(repetitions):
        start = time.perf_counter()
        torch.matmul(a, b)
        end = time.perf_counter()
        timings.append(end - start)

    average_time = float(np.mean(timings))

    # 2*n^3 floating point operations
    flops = 2 * (n ** 3)
    gflops = (flops / average_time) / 1e9

    matmul_results.append({
        "matrix_size": n,
        "average_time_seconds": average_time,
        "achieved_gflops": gflops
    })

    print(
        f"Matrix {n:4d} x {n:4d} | "
        f"Time: {average_time:.6f} sec | "
        f"Performance: {gflops:.4f} GFLOP/s"
    )

# Element-wise addition benchmark
print("\nELEMENT-WISE ADDITION BANDWIDTH")
print("--------------------------------")

N = 10_000_000

a = torch.randn(N, dtype=torch.float32)
b = torch.randn(N, dtype=torch.float32)

# Warm-up
for _ in range(3):
    c = a + b

repetitions = 10
timings = []

for _ in range(repetitions):
    start = time.perf_counter()
    c = a + b
    end = time.perf_counter()
    timings.append(end - start)

average_add_time = float(np.mean(timings))

# Read A and B, write C: 3 * 4 bytes per element
bytes_transferred = 3 * 4 * N
bandwidth_gbs = (
    bytes_transferred / average_add_time
) / 1e9

print(f"Elements: {N:,}")
print(f"Average time: {average_add_time:.6f} sec")
print(f"Estimated bandwidth: {bandwidth_gbs:.4f} GB/s")

# Save results
results = {
    "cpu": platform.processor(),
    "thread_count": torch.get_num_threads(),
    "matrix_multiplication": matmul_results,
    "elementwise_addition": {
        "elements": N,
        "average_time_seconds": average_add_time,
        "estimated_bandwidth_gbs": bandwidth_gbs
    },
    "method_notes": {
        "matmul_flops": "2*n^3",
        "addition_bytes": "3*4*N",
        "timing": "CPU wall-clock time using time.perf_counter"
    }
}

json_path = os.path.join(
    results_dir, "roofline_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# Plot matrix multiplication performance
plt.figure(figsize=(8, 5))
plt.plot(
    [r["matrix_size"] for r in matmul_results],
    [r["achieved_gflops"] for r in matmul_results],
    marker="o"
)
plt.xlabel("Matrix size (N)")
plt.ylabel("Achieved performance (GFLOP/s)")
plt.title("Matrix Multiplication Performance")
plt.grid(True)
plt.tight_layout()

plot_path = os.path.join(
    results_dir, "matmul_performance.png"
)
plt.savefig(plot_path, dpi=150)
plt.close()

print("\nResults saved:")
print(json_path)
print(plot_path)
