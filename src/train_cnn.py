
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import OilSpillDataset
from models.cnn import OilSpillCNN

# Training settings
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 0.001
SEED = 42

torch.manual_seed(SEED)

# Project folders
ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "dataset_manifest.csv"
RESULTS = ROOT / "results" / "cnn"
RESULTS.mkdir(parents=True, exist_ok=True)

# Load training and validation images
train_data = OilSpillDataset(MANIFEST, split="train")
val_data = OilSpillDataset(MANIFEST, split="validation")

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Create CNN
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = OilSpillCNN().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Device:", device)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))

# Train CNN
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images = images.float().to(device)
        labels = labels.long().to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = loss_fn(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(labels)

    # Validate CNN
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.float().to(device)
            labels = labels.long().to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            val_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train loss: {train_loss / len(train_data):.4f} | "
        f"Val loss: {val_loss / len(val_data):.4f} | "
        f"Val accuracy: {correct / total:.2%}",
        flush=True
    )


    # Save progress after each epoch
    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        RESULTS / "cnn_checkpoint.pth"
    )
    print(f"Checkpoint saved after epoch {epoch + 1}", flush=True)

# Save trained CNN weights
torch.save(
    model.state_dict(),
    RESULTS / "cnn_baseline.pth"
)

print("CNN model saved!")
