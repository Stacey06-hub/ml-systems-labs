import pandas as pd
import numpy as np
from pathlib import Path

# Project folders
RAW_FOLDER = Path("lab06/data/raw")
PROCESSED_FOLDER = Path("lab06/data/processed")

PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

# Currency pairs
currency_pairs = ["eurusd", "gbpusd", "usdjpy"]

all_data = []

for pair in currency_pairs:
    print(f"\nPreparing {pair.upper()} data...")

    file_path = RAW_FOLDER / f"{pair}.csv"

    # Read the CSV file
    df = pd.read_csv(file_path)

    # Convert timestamp into date and time
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Add currency pair name
    df["currency_pair"] = pair.upper()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Sort data by time
    df = df.sort_values("timestamp")

    # Calculate percentage price change
    df["returns"] = df["close"].pct_change()

    # Calculate rolling volatility
    df["volatility"] = df["returns"].rolling(window=12).std()

    # Remove rows with missing values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Save processed data
    output_file = PROCESSED_FOLDER / f"{pair}_processed.csv"
    df.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print(f"Rows: {len(df)}")

    all_data.append(df)

# Combine all currency pairs
combined = pd.concat(all_data, ignore_index=True)

combined.to_csv(
    PROCESSED_FOLDER / "all_forex_processed.csv",
    index=False
)

print("\nAll Forex data prepared successfully!")
print(f"Total rows: {len(combined)}")