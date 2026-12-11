from pathlib import Path

import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    classification_report,
    ConfusionMatrixDisplay,
)

from dataset import OilSpillDataset
from models.cnn import OilSpillCNN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "cnn"

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load validation data
dataset = OilSpillDataset(
    ROOT / "dataset_manifest.csv",
    split="validation"
)
loader = DataLoader(dataset, batch_size=8)

# Load trained CNN
model = OilSpillCNN().to(device)
model.load_state_dict(
    torch.load(
        RESULTS / "cnn_baseline.pth",
        map_location=device,
        weights_only=True
    )
)
model.eval()

actual = []
predicted = []
probabilities = []

# Evaluate without training
with torch.no_grad():
    for images, labels in loader:
        images = images.float().to(device)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        actual.extend(labels.tolist())
        predicted.extend(probs.argmax(1).cpu().tolist())
        probabilities.extend(probs.cpu().tolist())

# Calculate results
accuracy = accuracy_score(actual, predicted)
f1 = f1_score(actual, predicted, average="macro")
loss = log_loss(actual, probabilities, labels=[0, 1, 2])

print(f"Accuracy: {accuracy:.2%}")
print(f"Macro F1: {f1:.4f}")
print(f"Log loss: {loss:.4f}")

print("\nClassification report:")
print(classification_report(
    actual,
    predicted,
    labels=[0, 1, 2],
    target_names=["Oil", "No oil", "Look-alike"],
    zero_division=0
))

# Save confusion matrix
ConfusionMatrixDisplay.from_predictions(
    actual,
    predicted,
    labels=[0, 1, 2],
    display_labels=["Oil", "No oil", "Look-alike"]
)
plt.title("Custom CNN Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS / "cnn_confusion_matrix.png")
plt.close()

# Save results summary
with open(RESULTS / "cnn_results.txt", "w") as f:
    f.write(f"Accuracy: {accuracy:.2%}\n")
    f.write(f"Macro F1: {f1:.4f}\n")
    f.write(f"Log loss: {loss:.4f}\n")

print("\nEvaluation results saved!")
