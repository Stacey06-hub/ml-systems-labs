
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score
from forex_model import ForexAutoencoder

DATA_FOLDER = Path("lab06/data/processed")
MODEL_FOLDER = Path("lab06/models")
RESULT_FOLDER = Path("lab06/results")

RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

model = ForexAutoencoder()
model.load_state_dict(
    torch.load(
        MODEL_FOLDER / "forex_autoencoder.pt",
        map_location="cpu"
    )
)
model.eval()

print("Improved Forex anomaly detection started!")


def reconstruction_errors(data):
    inputs = torch.tensor(data, dtype=torch.float32)

    with torch.no_grad():
        reconstructed = model(inputs)

    errors = torch.mean(
        (inputs - reconstructed) ** 2,
        dim=(1, 2)
    )

    return errors.numpy()


def add_artificial_anomalies(data, seed):
    modified = data.copy()
    labels = np.zeros(len(data), dtype=int)

    rng = np.random.default_rng(seed)
    anomaly_count = max(1, int(len(data) * 0.10))

    indices = rng.choice(
        len(data),
        size=anomaly_count,
        replace=False
    )

    modified[indices, :, 0] += 3.0
    labels[indices] = 1

    return modified, labels


for pair in ["eurusd", "gbpusd", "usdjpy"]:

    print(f"\nChecking {pair.upper()}...")

    validation_data = np.load(
        DATA_FOLDER / f"{pair}_validation.npy"
    )
    test_data = np.load(
        DATA_FOLDER / f"{pair}_test.npy"
    )

    # Create artificial anomalies in validation data
    validation_modified, validation_labels = (
        add_artificial_anomalies(validation_data, 42)
    )

    validation_errors = reconstruction_errors(
        validation_modified
    )

    # Select the threshold with the best validation F1 score
    candidate_thresholds = np.unique(validation_errors)

    best_threshold = candidate_thresholds[0]
    best_f1 = -1

    for threshold in candidate_thresholds:

        validation_predictions = (
            validation_errors > threshold
        ).astype(int)

        score = f1_score(
            validation_labels,
            validation_predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    # Evaluate separately on test data
    test_modified, test_labels = add_artificial_anomalies(
        test_data, 123
    )

    test_errors = reconstruction_errors(test_modified)

    test_predictions = (
        test_errors > best_threshold
    ).astype(int)

    precision = precision_score(
        test_labels, test_predictions, zero_division=0
    )
    recall = recall_score(
        test_labels, test_predictions, zero_division=0
    )
    f1 = f1_score(
        test_labels, test_predictions, zero_division=0
    )

    results = pd.DataFrame({
        "reconstruction_error": test_errors,
        "actual_anomaly": test_labels,
        "predicted_anomaly": test_predictions
    })

    output_file = RESULT_FOLDER / f"{pair}_anomalies.csv"
    results.to_csv(output_file, index=False)

    print("Test windows:", len(test_data))
    print("Artificial anomalies:", int(test_labels.sum()))
    print("Selected validation threshold:", round(float(best_threshold), 6))
    print("Validation F1:", round(best_f1, 4))
    print("Test precision:", round(precision, 4))
    print("Test recall:", round(recall, 4))
    print("Test F1:", round(f1, 4))
    print("Results saved:", output_file)

print("\nImproved anomaly detection evaluation completed!")
