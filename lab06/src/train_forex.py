
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from forex_model import ForexAutoencoder

# Settings
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001

DATA_FOLDER = Path("lab06/data/processed")
MODEL_FOLDER = Path("lab06/models")
CHECKPOINT_FOLDER = Path("lab06/checkpoints")

MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
CHECKPOINT_FOLDER.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")

# Load training and validation data
train_parts = []
val_parts = []

for pair in ["eurusd", "gbpusd", "usdjpy"]:
    train_parts.append(
        np.load(DATA_FOLDER / f"{pair}_train.npy")
    )
    val_parts.append(
        np.load(DATA_FOLDER / f"{pair}_validation.npy")
    )

train_data = np.concatenate(train_parts)
val_data = np.concatenate(val_parts)

train_tensor = torch.tensor(train_data, dtype=torch.float32)
val_tensor = torch.tensor(val_data, dtype=torch.float32)

train_loader = DataLoader(
    TensorDataset(train_tensor, train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(val_tensor, val_tensor),
    batch_size=BATCH_SIZE
)

# Create model
model = ForexAutoencoder().to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Reduce learning rate when validation loss stops improving
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5
)

best_val_loss = float("inf")

print("Starting improved Forex model training...")

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    scheduler.step(val_loss)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Training Loss: {train_loss:.6f} "
        f"- Validation Loss: {val_loss:.6f} "
        f"- Learning Rate: {optimizer.param_groups[0]['lr']:.6f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            MODEL_FOLDER / "forex_autoencoder.pt"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": val_loss
            },
            CHECKPOINT_FOLDER / "forex_best_checkpoint.pt"
        )

print("\nImproved training completed!")
print("Best validation loss:", best_val_loss)
print("Model saved successfully!")
