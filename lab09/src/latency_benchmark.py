
import os
import sys
import time
import json
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU benchmark settings
torch.set_num_threads(1)
device = torch.device("cpu")

# Find repository root and Lab 7 model
ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, os.path.join(ROOT, "lab07", "src"))

from models import OversizedCNN

# Load the trained baseline model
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

# Prepare one input sample
# Random input is used for a controlled inference benchmark.
sample = torch.randn(1, 1, 28, 28, device=device)

# Warm-up: 10 iterations
with torch.inference_mode():
    for _ in range(10):
        model(sample)

# Measure 100 inference repetitions
latencies = []

with torch.inference_mode():
    for _ in range(100):
        start = time.perf_counter()
        model(sample)
        end = time.perf_counter()

        latency_ms = (end - start) * 1000
        latencies.append(latency_ms)

# Calculate metrics
p50 = float(np.percentile(latencies, 50))
p95 = float(np.percentile(latencies, 95))
p99 = float(np.percentile(latencies, 99))
mean_latency = float(np.mean(latencies))
throughput = 1000 / mean_latency

# Display results
print("\nLAB 9 - TASK 2: SINGLE-SAMPLE LATENCY")
print("-------------------------------------")
print("Warm-up iterations: 10")
print("Timed repetitions: 100")
print(f"p50 latency: {p50:.4f} ms")
print(f"p95 latency: {p95:.4f} ms")
print(f"p99 latency: {p99:.4f} ms")
print(f"Mean latency: {mean_latency:.4f} ms")
print(f"Throughput: {throughput:.2f} samples/second")

# Create results directory
results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

# Save results as JSON
results = {
    "warmup_iterations": 10,
    "repetitions": 100,
    "seed": SEED,
    "device": "CPU",
    "cpu_threads": torch.get_num_threads(),
    "p50_ms": p50,
    "p95_ms": p95,
    "p99_ms": p99,
    "mean_latency_ms": mean_latency,
    "throughput_samples_per_second": throughput
}

json_path = os.path.join(results_dir, "latency_results.json")

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# Plot latency histogram
plt.figure(figsize=(8, 5))
plt.hist(latencies, bins=15, edgecolor="black")
plt.xlabel("Inference latency (ms)")
plt.ylabel("Frequency")
plt.title("Fashion-MNIST Single-Sample Latency")
plt.tight_layout()

plot_path = os.path.join(
    results_dir, "latency_histogram.png"
)

plt.savefig(plot_path, dpi=150)
plt.close()

print("\nResults saved:")
print(json_path)
print(plot_path)
