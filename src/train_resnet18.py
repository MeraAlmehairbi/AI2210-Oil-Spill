import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import OilSpillDataset
from models.resnet import build_resnet18

# Settings
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 0.001
SEED = 2210

torch.manual_seed(SEED)

# Dataset
root = Path(__file__).resolve().parent.parent
manifest = root / "dataset_manifest.csv"

train_data = OilSpillDataset(manifest, split="train")
val_data = OilSpillDataset(manifest, split="validation")

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

# Model
if not torch.cuda.is_available():
    raise RuntimeError("GPU required")

device = "cuda"
model = build_resnet18().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Separate output folder
output = root / "results" / "resnet18_retraining"
output.mkdir(parents=True, exist_ok=False)

history = []

for epoch in range(EPOCHS):

    # Training
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images = images.float().to(device)
        labels = labels.long().to(device)

        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(labels)

    train_loss /= len(train_data)

    # Validation
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.float().to(device)
            labels = labels.long().to(device)

            logits = model(images)
            loss = loss_fn(logits, labels)

            val_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

    val_loss /= total
    accuracy = correct / total

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_accuracy": accuracy
    }

    history.append(record)
    print(record, flush=True)

    with open(output / "history.json", "w") as f:
        json.dump(history, f, indent=4)

    torch.save(model.state_dict(), output / "latest.pth")

print("Training completed")
