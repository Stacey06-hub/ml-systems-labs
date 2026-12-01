
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt


# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "lab07" / "checkpoints" / "baseline_cnn.pt"
RESULTS = ROOT / "lab08" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Load the actual baseline CNN weights
state_dict = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

# Select the second convolution layer
weight = state_dict["features.2.weight"].cpu().numpy().astype(np.float32)


def quantize_dequantize(values, bits, scale):
    """Symmetric signed quantization followed by reconstruction."""
    qmax = (2 ** (bits - 1)) - 1
    qmin = -(2 ** (bits - 1))

    quantized = np.clip(
        np.round(values / scale),
        qmin,
        qmax
    ).astype(np.int32)

    reconstructed = quantized.astype(np.float32) * scale
    mse = float(np.mean((values - reconstructed) ** 2))

    return reconstructed, mse


results = []

# Per-tensor quantization
for bits in [8, 4, 2]:
    qmax = (2 ** (bits - 1)) - 1
    scale = np.max(np.abs(weight)) / qmax

    reconstructed, mse = quantize_dequantize(
        weight, bits, scale
    )

    results.append({
        "method": "per_tensor",
        "bits": bits,
        "scale": float(scale),
        "mse": mse
    })

# Per-channel quantization
# Conv2d weight shape: [out_channels, in_channels, height, width]
for bits in [8, 4, 2]:
    qmax = (2 ** (bits - 1)) - 1

    channel_max = np.max(
        np.abs(weight),
        axis=(1, 2, 3),
        keepdims=True
    )

    scales = np.maximum(channel_max / qmax, 1e-12)

    qmin = -(2 ** (bits - 1))
    quantized = np.clip(
        np.round(weight / scales),
        qmin,
        qmax
    ).astype(np.int32)

    reconstructed = quantized.astype(np.float32) * scales
    mse = float(np.mean((weight - reconstructed) ** 2))

    results.append({
        "method": "per_channel",
        "bits": bits,
        "scale": "individual scale per output channel",
        "mse": mse
    })

# Save numerical results
output_file = RESULTS / "manual_quantization_results.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

# Print results
print("\nLAB 8 - TASK 1: MANUAL QUANTIZATION")
print("Checkpoint:", CHECKPOINT.name)
print("Selected tensor: features.2.weight")
print("Tensor shape:", weight.shape)
print("\n{:<15} {:<8} {:<15}".format(
    "Method", "Bits", "MSE"
))

for item in results:
    print("{:<15} {:<8} {:.10f}".format(
        item["method"],
        item["bits"],
        item["mse"]
    ))

# Plot MSE comparison
plt.figure(figsize=(8, 5))

for method in ["per_tensor", "per_channel"]:
    subset = [
        item for item in results
        if item["method"] == method
    ]

    plt.plot(
        [item["bits"] for item in subset],
        [item["mse"] for item in subset],
        marker="o",
        label=method.replace("_", " ").title()
    )

plt.xlabel("Quantization bit width")
plt.ylabel("Mean Squared Error")
plt.title("Manual Quantization Error Comparison")
plt.xticks([2, 4, 8])
plt.grid(True)
plt.legend()
plt.tight_layout()

plot_file = RESULTS / "manual_quantization_mse.png"
plt.savefig(plot_file, dpi=150)
plt.close()

print("\nResults saved to:", output_file)
print("Plot saved to:", plot_file)
print("\nTask 1 experiment completed.")
