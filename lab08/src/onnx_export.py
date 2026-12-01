
import sys
import time
import json
from pathlib import Path

import torch
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from models import OversizedCNN


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    model = OversizedCNN()
    checkpoint = ROOT / "lab07" / "checkpoints" / "baseline_cnn.pt"

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    output_dir = ROOT / "lab08" / "models"
    results_dir = ROOT / "lab08" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir / "baseline_cnn.onnx"

    sample = torch.randn(1, 1, 28, 28)

    # Export PyTorch model to ONNX.
    torch.onnx.export(
        model,
        sample,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )

    # Validate ONNX model structure.
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Create ONNX Runtime CPU session.
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"]
    )

    # Compare PyTorch and ONNX Runtime outputs.
    test_input = torch.randn(1, 1, 28, 28)

    with torch.no_grad():
        pytorch_output = model(test_input).numpy()

    onnx_output = session.run(
        ["output"],
        {"input": test_input.numpy()}
    )[0]

    max_difference = abs(
        pytorch_output - onnx_output
    ).max().item()

    mean_difference = abs(
        pytorch_output - onnx_output
    ).mean().item()

    tolerance = 1e-4
    agreement = max_difference < tolerance

    # Measure PyTorch latency.
    with torch.no_grad():
        for _ in range(20):
            model(sample)

        start = time.perf_counter()
        for _ in range(200):
            model(sample)
        pytorch_latency = (
            time.perf_counter() - start
        ) / 200 * 1000

    # Measure ONNX Runtime latency.
    input_array = sample.numpy()

    for _ in range(20):
        session.run(["output"], {"input": input_array})

    start = time.perf_counter()
    for _ in range(200):
        session.run(["output"], {"input": input_array})
    onnx_latency = (
        time.perf_counter() - start
    ) / 200 * 1000

    results = {
        "onnx_version": onnx.__version__,
        "onnx_runtime_version": ort.__version__,
        "execution_provider": "CPUExecutionProvider",
        "opset_version": 17,
        "max_absolute_difference": float(max_difference),
        "mean_absolute_difference": float(mean_difference),
        "tolerance": tolerance,
        "outputs_match": bool(agreement),
        "pytorch_latency_ms": pytorch_latency,
        "onnx_runtime_latency_ms": onnx_latency,
        "onnx_model_size_mb": onnx_path.stat().st_size / (1024 * 1024)
    }

    results_path = results_dir / "onnx_export_results.json"

    with open(results_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nONNX EXPORT RESULTS")
    print("-------------------")
    print("ONNX validation: PASSED")
    print(f"Maximum absolute difference: {max_difference:.8f}")
    print(f"Mean absolute difference: {mean_difference:.8f}")
    print(f"Tolerance: {tolerance}")
    print(f"Outputs match: {agreement}")
    print(f"PyTorch latency: {pytorch_latency:.3f} ms")
    print(f"ONNX Runtime latency: {onnx_latency:.3f} ms")
    print(f"ONNX model size: {results['onnx_model_size_mb']:.2f} MB")
    print(f"\nONNX model saved to: {onnx_path}")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
