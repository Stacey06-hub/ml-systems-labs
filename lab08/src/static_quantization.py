
import sys
import time
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.quantization as tq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from data import load_data
from models import OversizedCNN


class StaticQuantCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 7 * 7, 192),
            nn.ReLU(),
            nn.Linear(192, 10)
        )

        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        return self.dequant(x)


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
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
        raise RuntimeError("FBGEMM is not available.")

    torch.backends.quantized.engine = backend
    print("Quantization backend:", backend)

    train_loader, _, test_loader = load_data()

    # Load the trained baseline checkpoint.
    original = OversizedCNN()
    checkpoint = ROOT / "lab07" / "checkpoints" / "baseline_cnn.pt"
    original.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    original.eval()

    baseline_accuracy = evaluate(original, test_loader)
    baseline_latency = measure_latency(original)

    # Copy weights into the model prepared for quantization.
    model = StaticQuantCNN()
    model.features.load_state_dict(original.features.state_dict())
    model.classifier.load_state_dict(original.classifier.state_dict())
    model.eval()

    # Fuse convolution/linear layers with their ReLU activations.
    tq.fuse_modules(
        model.features,
        [["0", "1"], ["2", "3"], ["5", "6"]],
        inplace=True
    )
    tq.fuse_modules(
        model.classifier,
        [["1", "2"]],
        inplace=True
    )

    model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(model, inplace=True)

    # Calibrate with exactly 500 training images.
    calibrated = 0
    with torch.no_grad():
        for images, _ in train_loader:
            remaining = 500 - calibrated
            if remaining <= 0:
                break

            images = images[:remaining]
            model(images)
            calibrated += images.size(0)

    print("Calibration images:", calibrated)

    if calibrated != 500:
        raise RuntimeError("Calibration did not use exactly 500 images.")

    # Convert the calibrated model to quantized operations.
    tq.convert(model, inplace=True)
    model.eval()

    quantized_accuracy = evaluate(model, test_loader)
    quantized_latency = measure_latency(model)

    output_dir = ROOT / "lab08" / "models"
    results_dir = ROOT / "lab08" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save the quantized model.
    model_path = output_dir / "static_quantized.pt"
    torch.save(model.state_dict(), model_path)

    # Save a comparable FP32 state dictionary.
    baseline_path = output_dir / "static_baseline_fp32.pt"
    torch.save(original.state_dict(), baseline_path)

    results = {
        "backend": backend,
        "calibration_images": calibrated,
        "baseline": {
            "accuracy_percent": baseline_accuracy,
            "latency_ms": baseline_latency,
            "size_mb": baseline_path.stat().st_size / (1024 * 1024)
        },
        "static_quantized": {
            "accuracy_percent": quantized_accuracy,
            "latency_ms": quantized_latency,
            "size_mb": model_path.stat().st_size / (1024 * 1024)
        }
    }

    results_path = results_dir / "static_quantization_results.json"
    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nSTATIC QUANTIZATION RESULTS")
    print("---------------------------")
    print(f"Calibration images: {calibrated}")
    print(f"Baseline accuracy: {baseline_accuracy:.2f}%")
    print(f"Quantized accuracy: {quantized_accuracy:.2f}%")
    print(f"Baseline latency: {baseline_latency:.3f} ms")
    print(f"Quantized latency: {quantized_latency:.3f} ms")
    print(f"Baseline size: {results['baseline']['size_mb']:.2f} MB")
    print(f"Quantized size: {results['static_quantized']['size_mb']:.2f} MB")
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
