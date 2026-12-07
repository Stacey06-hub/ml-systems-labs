
import os
import sys
import json
import random
import time

import numpy as np
import torch
import onnxruntime as ort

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

# Load PyTorch model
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

# Load ONNX model
onnx_path = os.path.join(
    ROOT, "lab08", "models", "baseline_cnn.onnx"
)

session_options = ort.SessionOptions()
session_options.intra_op_num_threads = 1
session_options.inter_op_num_threads = 1

session = ort.InferenceSession(
    onnx_path,
    sess_options=session_options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# Same input for both runtimes
sample = torch.randn(1, 1, 28, 28)
sample_numpy = sample.numpy()

warmup = 10
repetitions = 100

# PyTorch warm-up and measurement
pytorch_times = []

with torch.inference_mode():
    for _ in range(warmup):
        model(sample)

    for _ in range(repetitions):
        start = time.perf_counter()
        model(sample)
        end = time.perf_counter()
        pytorch_times.append((end - start) * 1000)

# ONNX Runtime warm-up and measurement
onnx_times = []

for _ in range(warmup):
    session.run(None, {input_name: sample_numpy})

for _ in range(repetitions):
    start = time.perf_counter()
    session.run(None, {input_name: sample_numpy})
    end = time.perf_counter()
    onnx_times.append((end - start) * 1000)

# Calculate metrics
pytorch_mean = float(np.mean(pytorch_times))
onnx_mean = float(np.mean(onnx_times))

pytorch_p50 = float(np.percentile(pytorch_times, 50))
onnx_p50 = float(np.percentile(onnx_times, 50))

pytorch_throughput = 1000 / pytorch_mean
onnx_throughput = 1000 / onnx_mean

speedup = pytorch_mean / onnx_mean

# Compare numerical outputs
with torch.inference_mode():
    pytorch_output = model(sample).numpy()

onnx_output = session.run(
    None, {input_name: sample_numpy}
)[0]

max_difference = float(
    np.max(np.abs(pytorch_output - onnx_output))
)

# Display results
print("\nLAB 9 - TASK 7: PYTORCH VS ONNX RUNTIME")
print("---------------------------------------")
print(f"PyTorch mean latency: {pytorch_mean:.4f} ms")
print(f"ONNX mean latency: {onnx_mean:.4f} ms")
print(f"PyTorch p50 latency: {pytorch_p50:.4f} ms")
print(f"ONNX p50 latency: {onnx_p50:.4f} ms")
print(f"PyTorch throughput: {pytorch_throughput:.2f} samples/sec")
print(f"ONNX throughput: {onnx_throughput:.2f} samples/sec")
print(f"ONNX speedup: {speedup:.3f}x")
print(f"Maximum output difference: {max_difference:.8f}")

# Save results
results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

results = {
    "warmup_iterations": warmup,
    "timed_repetitions": repetitions,
    "cpu_threads": 1,
    "pytorch": {
        "mean_latency_ms": pytorch_mean,
        "p50_latency_ms": pytorch_p50,
        "throughput_samples_per_second": pytorch_throughput
    },
    "onnx_runtime": {
        "mean_latency_ms": onnx_mean,
        "p50_latency_ms": onnx_p50,
        "throughput_samples_per_second": onnx_throughput
    },
    "onnx_speedup": speedup,
    "max_output_difference": max_difference
}

json_path = os.path.join(
    results_dir, "runtime_comparison_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved:")
print(json_path)
