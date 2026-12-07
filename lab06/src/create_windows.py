
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

DATA_FOLDER = Path("lab06/data/processed")
OUTPUT_FOLDER = Path("lab06/data/processed")

WINDOW_SIZE = 24
currency_pairs = ["eurusd", "gbpusd", "usdjpy"]

all_windows = []

def make_windows(data):
    windows = []

    for i in range(len(data) - WINDOW_SIZE + 1):
        windows.append(data[i:i + WINDOW_SIZE])

    return np.array(windows, dtype=np.float32)


for pair in currency_pairs:
    print(f"\nProcessing {pair.upper()}...")

    file_path = DATA_FOLDER / f"{pair}_processed.csv"
    df = pd.read_csv(file_path)

    features = df[["close", "returns", "volatility"]].values

    # Split the original data in chronological order
    total_rows = len(features)
    train_end = int(total_rows * 0.70)
    val_end = int(total_rows * 0.85)

    train_raw = features[:train_end]
    val_raw = features[train_end:val_end]
    test_raw = features[val_end:]

    # Fit the scaler using training data only
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    # Create separate windows for each split
    train = make_windows(train_scaled)
    validation = make_windows(val_scaled)
    test = make_windows(test_scaled)

    np.save(OUTPUT_FOLDER / f"{pair}_train.npy", train)
    np.save(OUTPUT_FOLDER / f"{pair}_validation.npy", validation)
    np.save(OUTPUT_FOLDER / f"{pair}_test.npy", test)

    print("Training windows:", len(train))
    print("Validation windows:", len(validation))
    print("Testing windows:", len(test))

    all_windows.extend([train, validation, test])


combined = np.concatenate(all_windows, axis=0)

np.save(OUTPUT_FOLDER / "all_forex_windows.npy", combined)

print("\nCorrected time-series windows created successfully!")
print("Total windows:", len(combined))
print("Window shape:", combined.shape)
