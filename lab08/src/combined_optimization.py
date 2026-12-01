
import sys
import time
import json
import copy
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "lab03" / "src"))
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from data import load_data
from models import OversizedCNN
from distillation import StudentCNN
from physical_structured_pruning import (
    CompactCNN,
    build_compact_model
)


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


def save_and_measure(name, model, loader, output_dir):
    model.eval()

    accuracy = evaluate(model, loader)
    latency = measure_latency(model)

    path = output_dir / f"{name}.pt"
    torch.save(model.state_dict(), path)

    size_mb = path.stat().st_size / (1024 * 1024)

    return {
        "name": name,
        "accuracy_percent": accuracy,
        "latency_ms": latency,
        "size_mb": size_mb
    }


def quantize_dynamic(model):
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).eval(),
        {nn.Linear},
        dtype=torch.qint8
    )


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    backend = "fbgemm"
    if backend not in torch.backends.quantized.supported_engines:
        raise RuntimeError("FBGEMM is not available.")

    torch.backends.quantized.engine = backend
    print("Backend:", backend)

    _, _, test_loader = load_data()

    output_dir = ROOT / "lab08" / "models"
    results_dir = ROOT / "lab08" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline model
    baseline = OversizedCNN()
    baseline.load_state_dict(torch.load(
        ROOT / "lab07" / "checkpoints" / "baseline_cnn.pt",
        map_location="cpu",
        weights_only=True
    ))
    baseline.eval()

    # 2. Physically structured-pruned model (25%)
    pruned, channels = build_compact_model(baseline, 0.25)
    pruned.load_state_dict(torch.load(
        ROOT / "lab07" / "checkpoints" / "physical_structured_25.pt",
        map_location="cpu",
        weights_only=True
    ))
    pruned.eval()

    # 3. Distilled student
    distilled = StudentCNN()
    distilled.load_state_dict(torch.load(
        ROOT / "lab07" / "checkpoints" / "student_distilled.pt",
        map_location="cpu",
        weights_only=True
    ))
    distilled.eval()

    variants = [
        ("baseline", baseline),
        ("pruned", pruned),
        ("distilled", distilled),
        ("dynamic_quant", quantize_dynamic(baseline)),
        ("static_quant", None),
        ("pruned_dynamic_quant", quantize_dynamic(pruned)),
        ("distilled_dynamic_quant", quantize_dynamic(distilled))
    ]

    # Static quantized model was already evaluated in Task 3.
    static_results_path = results_dir / "static_quantization_results.json"
    with open(static_results_path, "r") as file:
        static_results = json.load(file)

    static_metrics = static_results["static_quantized"]

    results = []

    for name, model in variants:
        if name == "static_quant":
            results.append({
                "name": name,
                "accuracy_percent": static_metrics["accuracy_percent"],
                "latency_ms": static_metrics["latency_ms"],
                "size_mb": static_metrics["size_mb"],
                "measurement_source": "Task 3"
            })
            continue

        print(f"\nEvaluating {name}...")
        result = save_and_measure(name, model, test_loader, output_dir)
        result["measurement_source"] = "Task 5"
        results.append(result)

        print(
            f"Accuracy: {result['accuracy_percent']:.2f}% | "
            f"Latency: {result['latency_ms']:.3f} ms | "
            f"Size: {result['size_mb']:.2f} MB"
        )

    # Save comparison results.
    results_path = results_dir / "combined_optimization_results.json"
    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    # Save a readable comparison table.
    report_path = results_dir / "combined_optimization_report.md"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# Lab 8 - Combined Optimization Results\n\n")
        file.write(f"Quantization backend: {backend}\n\n")
        file.write("| Variant | Accuracy (%) | Latency (ms) | Size (MB) |\n")
        file.write("|---|---:|---:|---:|\n")

        for item in results:
            file.write(
                f"| {item['name']} | "
                f"{item['accuracy_percent']:.2f} | "
                f"{item['latency_ms']:.3f} | "
                f"{item['size_mb']:.2f} |\n"
            )

        file.write(
            "\nNote: Static quantization metrics are reused from Task 3. "
            "Other variants were measured in Task 5. "
            "Dynamic quantization applies to Linear layers only.\n"
        )

    # Accuracy versus latency plot.
    plt.figure(figsize=(9, 6))

    for item in results:
        plt.scatter(
            item["latency_ms"],
            item["accuracy_percent"]
        )
        plt.annotate(
            item["name"],
            (item["latency_ms"], item["accuracy_percent"]),
            fontsize=8
        )

    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Test accuracy (%)")
    plt.title("Accuracy vs Latency - Model Optimization")
    plt.grid(True)
    plt.tight_layout()

    plot_path = results_dir / "accuracy_vs_latency.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print("\nCOMBINED OPTIMIZATION RESULTS")
    print("----------------------------")

    for item in results:
        print(
            f"{item['name']:25} "
            f"Accuracy: {item['accuracy_percent']:.2f}% | "
            f"Latency: {item['latency_ms']:.3f} ms | "
            f"Size: {item['size_mb']:.2f} MB"
        )

    print("\nSaved:")
    print(results_path)
    print(report_path)
    print(plot_path)


if __name__ == "__main__":
    main()
