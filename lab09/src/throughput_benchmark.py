
import os
import sys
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

torch.set_num_threads(1)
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

# Batch sizes required by Lab 9
batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]

warmup_iterations = 10
timed_repetitions = 100

results = []

print("\nLAB 9 - TASK 3: THROUGHPUT BENCHMARK")
print("------------------------------------")

with torch.inference_mode():
    for batch_size in batch_sizes:

        # Generate reproducible synthetic input
        inputs = torch.randn(
            batch_size, 1, 28, 28, device=device
        )

        # Warm-up
        for _ in range(warmup_iterations):
            model(inputs)

        # Measure total inference time
        start = torch.cuda.Event(enable_timing=True) if False else None
        import time
        start_time = time.perf_counter()

        for _ in range(timed_repetitions):
            model(inputs)

        end_time = time.perf_counter()

        total_time = end_time - start_time
        average_batch_time = total_time / timed_repetitions
        throughput = batch_size / average_batch_time
        latency_per_sample_ms = (
            average_batch_time / batch_size
        ) * 1000

        results.append({
            "batch_size": batch_size,
            "average_batch_latency_ms": average_batch_time * 1000,
            "latency_per_sample_ms": latency_per_sample_ms,
            "throughput_samples_per_second": throughput
        })

        print(
            f"Batch {batch_size:3d} | "
            f"Latency/sample: {latency_per_sample_ms:.4f} ms | "
            f"Throughput: {throughput:.2f} samples/sec"
        )

# Save results
results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

json_path = os.path.join(
    results_dir, "throughput_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# Plot throughput against batch size
plt.figure(figsize=(8, 5))

plt.plot(
    [r["batch_size"] for r in results],
    [r["throughput_samples_per_second"] for r in results],
    marker="o"
)

plt.xlabel("Batch size")
plt.ylabel("Throughput (samples/second)")
plt.title("Fashion-MNIST CNN Throughput vs Batch Size")
plt.xticks(batch_sizes)
plt.grid(True)
plt.tight_layout()

plot_path = os.path.join(
    results_dir, "throughput_vs_batch_size.png"
)
plt.savefig(plot_path, dpi=150)
plt.close()

print("\nResults saved:")
print(json_path)
print(plot_path)
