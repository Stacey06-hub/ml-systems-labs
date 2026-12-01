
import sys
import time
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
LAB03_SRC = ROOT / "lab03" / "src"
LAB07_SRC = ROOT / "lab07" / "src"

sys.path.insert(0, str(LAB03_SRC))
sys.path.insert(0, str(LAB07_SRC))

from data import load_data
from models import OversizedCNN


def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def measure_latency(model):
    model.eval()
    sample = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        for _ in range(20):
            model(sample)

        start = time.perf_counter()
        for _ in range(200):
            model(sample)
        end = time.perf_counter()

    return (end - start) / 200 * 1000


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    backend = "fbgemm"
    if backend not in torch.backends.quantized.supported_engines:
        raise RuntimeError("FBGEMM is not available in this PyTorch installation.")

    torch.backends.quantized.engine = backend
    print("Quantization backend:", backend)

    _, _, test_loader = load_data()

    model = OversizedCNN()
    checkpoint = ROOT / "lab07" / "checkpoints" / "baseline_cnn.pt"
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    baseline_accuracy = evaluate(model, test_loader)
    baseline_latency = measure_latency(model)

    output_dir = ROOT / "lab08" / "models"
    results_dir = ROOT / "lab08" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = output_dir / "baseline_fp32.pt"
    torch.save(model.state_dict(), baseline_path)

    # Dynamic quantization applies to Linear layers.
    quantized_model = torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model),
        {nn.Linear},
        dtype=torch.qint8
    )
    quantized_model.eval()

    quantized_accuracy = evaluate(quantized_model, test_loader)
    quantized_latency = measure_latency(quantized_model)

    quantized_path = output_dir / "dynamic_quantized.pt"
    torch.save(quantized_model.state_dict(), quantized_path)

    results = {
        "backend": backend,
        "quantized_layers": "nn.Linear only",
        "baseline": {
            "accuracy_percent": baseline_accuracy,
            "latency_ms": baseline_latency,
            "size_mb": baseline_path.stat().st_size / (1024 * 1024)
        },
        "dynamic_quantized": {
            "accuracy_percent": quantized_accuracy,
            "latency_ms": quantized_latency,
            "size_mb": quantized_path.stat().st_size / (1024 * 1024)
        }
    }

    results_path = results_dir / "dynamic_quantization_results.json"
    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nDYNAMIC QUANTIZATION RESULTS")
    print("----------------------------")
    print(f"Backend: {backend}")
    print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
    print(f"Quantized accuracy: {quantized_accuracy:.2f}%")
    print(f"Baseline latency: {baseline_latency:.3f} ms")
    print(f"Quantized latency: {quantized_latency:.3f} ms")
    print(f"Baseline size: {results['baseline']['size_mb']:.2f} MB")
    print(f"Quantized size: {results['dynamic_quantized']['size_mb']:.2f} MB")
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
