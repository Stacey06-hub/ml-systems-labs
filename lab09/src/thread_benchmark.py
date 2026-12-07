
import os
import sys
import json
import random
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

# Locate repository and Lab 7 model
ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, os.path.join(ROOT, "lab07", "src"))

from models import OversizedCNN

# Load model
model = OversizedCNN().to(device)

checkpoint_path = os.path.join(
    ROOT, "lab07", "checkpoints", "baseline_cnn.pt"
)
state_dict = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)
model.load_state_dict(state_dict)
model.eval()

# Fixed input batch
inputs = torch.randn(32, 1, 28, 28, device=device)

# Thread configurations
max_threads = torch.get_num_threads()
thread_counts = sorted(set(
    [1, 2, 4, 8, max_threads]
))

results = []

print("\nLAB 9 - TASK 4: CPU THREAD SCALING")
print("----------------------------------")
print(f"Maximum available PyTorch threads: {max_threads}")

for threads in thread_counts:

    torch.set_num_threads(threads)

    # Warm-up
    with torch.inference_mode():
        for _ in range(10):
            model(inputs)

    # Benchmark
    repetitions = 100
    start = time.perf_counter()

    with torch.inference_mode():
        for _ in range(repetitions):
            model(inputs)

    end = time.perf_counter()

    average_time = (end - start) / repetitions
    latency_ms = average_time * 1000
    throughput = 32 / average_time

    results.append({
        "threads": threads,
        "average_batch_latency_ms": latency_ms,
        "throughput_samples_per_second": throughput
    })

    print(
        f"Threads: {threads:2d} | "
        f"Batch latency: {latency_ms:.4f} ms | "
        f"Throughput: {throughput:.2f} samples/sec"
    )

# Calculate speedup relative to one thread
baseline_time = next(
    r["average_batch_latency_ms"]
    for r in results if r["threads"] == 1
)

for result in results:
    result["speedup"] = (
        baseline_time / result["average_batch_latency_ms"]
    )

# Save results
results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

json_path = os.path.join(
    results_dir, "thread_scaling_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# Plot measured speedup and ideal linear speedup
thread_values = [r["threads"] for r in results]
measured_speedup = [r["speedup"] for r in results]

plt.figure(figsize=(8, 5))
plt.plot(
    thread_values,
    measured_speedup,
    marker="o",
    label="Measured speedup"
)
plt.plot(
    thread_values,
    thread_values,
    linestyle="--",
    label="Ideal linear speedup"
)

plt.xlabel("CPU thread count")
plt.ylabel("Speedup")
plt.title("CPU Thread Scaling")
plt.xticks(thread_values)
plt.legend()
plt.grid(True)
plt.tight_layout()

plot_path = os.path.join(
    results_dir, "thread_scaling.png"
)
plt.savefig(plot_path, dpi=150)
plt.close()

print("\nResults saved:")
print(json_path)
print(plot_path)
