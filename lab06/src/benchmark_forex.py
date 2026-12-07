
import time
import torch
from pathlib import Path
from forex_model import ForexAutoencoder

MODEL_PATH = Path("lab06/models/forex_autoencoder.pt")
RESULT_FOLDER = Path("lab06/results")

RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load the trained model
model = ForexAutoencoder()
model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)
model.eval()

# Create one sample containing 24 hours and 3 features
sample = torch.randn(1, 24, 3)

# Warm up the model
with torch.no_grad():
    for _ in range(10):
        model(sample)

# Measure inference time
runs = 100
start_time = time.perf_counter()

with torch.no_grad():
    for _ in range(runs):
        model(sample)

end_time = time.perf_counter()

average_time = (end_time - start_time) / runs
milliseconds = average_time * 1000

# Measure model size
model_size = MODEL_PATH.stat().st_size / (1024 * 1024)

# Save benchmark results
report = RESULT_FOLDER / "forex_benchmark.txt"

with open(report, "w") as file:
    file.write("FOREX MODEL PERFORMANCE BENCHMARK\n")
    file.write("----------------------------------\n")
    file.write(f"Average inference time: {milliseconds:.4f} ms\n")
    file.write(f"Model size: {model_size:.4f} MB\n")
    file.write(f"Number of benchmark runs: {runs}\n")

print("\nForex model benchmark completed!")
print("Average inference time:", round(milliseconds, 4), "ms")
print("Model size:", round(model_size, 4), "MB")
print("Results saved:", report)

