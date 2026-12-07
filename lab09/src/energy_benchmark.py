
import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from codecarbon import EmissionsTracker

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(1)
device = torch.device("cpu")

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, os.path.join(ROOT, "lab07", "src"))

from models import OversizedCNN

results_dir = os.path.join(ROOT, "lab09", "results")
os.makedirs(results_dir, exist_ok=True)

# Small synthetic dataset for a controlled training run
# This measures training workload, not model accuracy.
x_train = torch.randn(256, 1, 28, 28)
y_train = torch.randint(0, 10, (256,))
dataset = TensorDataset(x_train, y_train)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# TRAINING RUN
model = OversizedCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

training_tracker = EmissionsTracker(
    project_name="lab09_training",
    output_dir=results_dir,
    output_file="training_emissions.csv",
    log_level="error"
)

print("\nStarting training energy measurement...")
training_tracker.start()

model.train()

for epoch in range(1):
    for inputs, labels in loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

training_emissions = training_tracker.stop()

print("Training measurement completed.")

# INFERENCE RUN
checkpoint_path = os.path.join(
    ROOT, "lab07", "checkpoints", "baseline_cnn.pt"
)

inference_model = OversizedCNN().to(device)
state_dict = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)
inference_model.load_state_dict(state_dict)
inference_model.eval()

sample = torch.randn(1, 1, 28, 28)

inference_tracker = EmissionsTracker(
    project_name="lab09_inference",
    output_dir=results_dir,
    output_file="inference_emissions.csv",
    log_level="error"
)

print("\nStarting inference energy measurement...")
inference_tracker.start()

with torch.inference_mode():
    for _ in range(100):
        inference_model(sample)

inference_emissions = inference_tracker.stop()

print("Inference measurement completed.")

# Save summary
results = {
    "training": {
        "epochs": 1,
        "training_samples": 256,
        "estimated_emissions_kg_co2": training_emissions
    },
    "inference": {
        "inference_runs": 100,
        "estimated_emissions_kg_co2": inference_emissions
    },
    "device": "CPU",
    "cpu_threads": torch.get_num_threads(),
    "seed": SEED,
    "limitations": [
        "Energy and carbon values are estimates.",
        "Short workloads may be affected by measurement resolution.",
        "Synthetic training data was used for this controlled experiment.",
        "Results depend on hardware, electricity carbon intensity and system conditions."
    ]
}

json_path = os.path.join(
    results_dir, "energy_carbon_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nLAB 9 - TASK 6 RESULTS")
print("----------------------")
print(f"Training emissions: {training_emissions} kg CO2eq")
print(f"Inference emissions: {inference_emissions} kg CO2eq")
print(f"Summary saved to: {json_path}")
