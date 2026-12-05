"""Reproducible scratch-trained Small ViT baseline on the project manifest."""
import argparse
import hashlib
import json
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader

from dataset import OilSpillDataset
from models.vit import SmallViT
from vit_imbalance import make_training_strategy, select_oil_fraction

LABELS = ["Oil", "No_oil", "Lookalike"]
ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate(model, loader, device):
    model.eval()
    targets, probs = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.float().to(device))
            targets.extend(labels.numpy().tolist())
            probs.extend(logits.softmax(dim=1).cpu().numpy().tolist())
    # Softmax is computed in float32; normalize after conversion to float64 so
    # roundoff does not trip scikit-learn's stricter probability-sum check.
    probabilities = np.asarray(probs, dtype=np.float64)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    return {"n": len(targets), "correct": int((predictions == targets).sum()),
            "accuracy": float(accuracy_score(targets, predictions)),
            "macro_f1": float(f1_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
            "macro_precision": float(precision_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
            "macro_recall": float(recall_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)),
            "oil_precision": float(precision_score(targets, predictions, labels=[0], average="macro", zero_division=0)),
            "oil_recall": float(recall_score(targets, predictions, labels=[0], average="macro", zero_division=0)),
            "log_loss": float(log_loss(targets, probabilities, labels=[0, 1, 2])),
            "class_order": LABELS,
            "confusion_matrix_rows_actual_columns_predicted": confusion_matrix(targets, predictions, labels=[0, 1, 2]).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=0.0003)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=2210)
    p.add_argument("--imbalance", choices=["standard", "weighted", "balanced"], default="standard")
    p.add_argument("--oil-fraction", type=float, default=1.0,
                   help="Fraction of training oil examples retained; validation stays unchanged")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("This baseline must run on the allocated GPU")
    device = torch.device("cuda")
    manifest = ROOT / "dataset_manifest.csv"
    train = OilSpillDataset(manifest, split="train", size=256, channels="both", noise_filter="none", normalization="fixed")
    val = OilSpillDataset(manifest, split="validation", size=256, channels="both", noise_filter="none", normalization="fixed")
    assert (len(train), len(val)) == (2058, 512), (len(train), len(val))
    train_names = {r['image'] for r in train.rows}; val_names = {r['image'] for r in val.rows}
    assert len(train_names) == len(train) and len(val_names) == len(val) and not (train_names & val_names)
    train.rows = select_oil_fraction(train.rows, args.oil_fraction, args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    sampler, class_weights, counts = make_training_strategy(train.rows, args.imbalance, generator)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=0, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = SmallViT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    settings = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                "optimizer": "AdamW", "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                "loss": "cross_entropy", "architecture": {"image_size": 256, "patch_size": 32,
                "in_channels": 2, "num_classes": 3, "dim": 192, "depth": 6, "heads": 3,
                "mlp_dim": 768, "dropout": 0.1, "pretrained": False},
                "preprocessing": {"channels": "both", "normalization": "fixed", "noise_filter": "none", "resize": "project index sampling to 256"},
                "train_n": len(train), "validation_n": len(val), "manifest_sha256": digest(manifest),
                "imbalance_strategy": args.imbalance, "oil_fraction": args.oil_fraction,
                "train_class_counts": counts,
                "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "deterministic_algorithms": True,
                "selection": "lowest validation log loss; ties keep earliest epoch"}
    print("SETTINGS " + json.dumps(settings, sort_keys=True), flush=True)
    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.float().to(device), labels.long().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(labels)
        metrics = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": loss_sum / len(train), **metrics}
        history.append(record)
        checkpoint = {"model_state": model.state_dict(), "settings": settings, "epoch": epoch}
        torch.save(checkpoint, args.output / "final.pt")
        if metrics["log_loss"] < best:
            best = metrics["log_loss"]
            torch.save(checkpoint, args.output / "best.pt")
        print("EPOCH " + json.dumps(record), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    # Re-load and independently evaluate the checkpoint selected by validation log loss.
    saved = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state"])
    final = {"selected_epoch": saved["epoch"], "checkpoint": "best.pt",
             "checkpoint_sha256": digest(args.output / "best.pt"), "settings": settings,
             "validation": evaluate(model, val_loader, device)}
    assert final["validation"] == {k: v for k, v in history[saved['epoch'] - 1].items() if k not in ('epoch', 'train_loss')}
    (args.output / "results.json").write_text(json.dumps(final, indent=2) + "\n")
    print("FINAL_RESULTS " + json.dumps(final), flush=True)
    print("TRAIN_EVALUATION_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
