"""Evaluate the frozen Small ViT once on the authors' Part III benchmark."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath

DOI = "10.5281/zenodo.13761290"
ARCHIVE_MD5 = "5dce64cd7ff9d80189d13504bd3bcbf5"
TRAIN_MANIFEST = "5b885573754477fb4aae717afcb611c6b3944461c783522c890ddc04b3da2bf4"
SELECTED_SHA = "21ee765de65f9f1d4a03f4519c30450e730e4779c890eef440789d6c8e56dfc5"
LABEL_COUNTS = Counter({"Oil": 150, "No_oil": 150, "Lookalike": 150})


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def image_label(pathname):
    path = PurePosixPath(pathname)
    if path.suffix.lower() not in (".tif", ".tiff"):
        return None
    tokens = [re.sub("[^a-z0-9]", "", value.lower()) for value in path.parts]
    if any("mask" in name or "groundtruth" in name for name in tokens):
        # The archive's outer folder may name both images and ground truth.
        # Only ignore that outer wrapper when a separate Images directory follows it.
        inner = tokens[1:] if len(tokens) > 2 and tokens[0] in (
            "02testimagesandgroundtruth", "testimagesandgroundtruth") else tokens
        if any("mask" in name or "groundtruth" in name for name in inner):
            return None
    by_name = {"oil": "Oil", "oilspill": "Oil", "nooil": "No_oil", "lookalike": "Lookalike",
               "lookalikes": "Lookalike", "nooilimages": "No_oil", "lookalikeimages": "Lookalike",
               "oilimages": "Oil", "oilspillimages": "Oil"}
    for token in reversed(tokens[:-1]):
        if token in by_name:
            return by_name[token]
    return None


def stage_archive(archive, out):
    import libarchive

    if file_digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("The official archive checksum does not match")
    counts = Counter()
    rows, hashes, unknown = [], set(), []
    with libarchive.file_reader(str(archive)) as entries:
        for entry in entries:
            label = image_label(entry.pathname)
            if not label:
                name = str(entry.pathname)
                if name.lower().endswith((".tif", ".tiff")) and len(unknown) < 12:
                    unknown.append(name)
                continue
            if not entry.isfile or not 0 < entry.size <= 100 * 1024**2:
                raise ValueError("Unexpected image entry")
            counts[label] += 1
            if counts[label] > LABEL_COUNTS[label]:
                raise ValueError(f"Too many entries in {label}; check archive structure")
            rel = Path("images") / label / f"{counts[label]:03}.tif"
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with target.open("wb") as target_file:
                for block in entry.get_blocks():
                    target_file.write(block)
                    digest.update(block)
            if digest.hexdigest() in hashes:
                raise ValueError("Exact duplicate in the test images")
            hashes.add(digest.hexdigest())
            rows.append({"image": rel.as_posix(), "label": label, "split": "test",
                         "image_sha256": digest.hexdigest()})
    if counts != LABEL_COUNTS:
        raise ValueError(f"Unexpected class counts: {counts}; unclassified examples: {unknown}")
    return rows, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "train-manifest", "checkpoint", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if (args.output / "official-test.json").exists():
        raise FileExistsError("This frozen checkpoint has already been evaluated here")
    if file_digest(args.train_manifest) != TRAIN_MANIFEST or file_digest(args.checkpoint) != SELECTED_SHA:
        raise ValueError("Wrong shared training manifest or selected checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Verifying/extracting authors' benchmark", flush=True)
    rows, test_hashes = stage_archive(args.archive, args.output)
    with args.train_manifest.open(newline="") as raw:
        train = list(csv.DictReader(raw))
    if Counter(row["split"] for row in train) != {"train": 2058, "validation": 512}:
        raise ValueError("Unexpected training/validation manifest layout")
    root = args.train_manifest.resolve().parent
    print("Checking for exact shared train/validation file duplicates", flush=True)
    for row in train:
        if file_digest(root / row["image"]) in test_hashes:
            raise ValueError("Exact test image also appears in the train/validation manifest")
    manifest = args.output / "test-manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("image", "label", "split", "image_sha256"))
        writer.writeheader()
        writer.writerows(rows)

    import torch
    from torch.utils.data import DataLoader
    from dataset import OilSpillDataset
    from models.vit import SmallViT
    from train_small_vit import evaluate

    # The hash-pinned checkpoint stores PyTorch version metadata as TorchVersion.
    from torch.torch_version import TorchVersion

    with torch.serialization.safe_globals([TorchVersion]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if (settings["manifest_sha256"] != TRAIN_MANIFEST or settings["imbalance_strategy"] != "balanced"
            or settings["oil_fraction"] != 1.0 or checkpoint["epoch"] != 5):
        raise ValueError("Checkpoint settings do not match the validation selection")
    keys = ("image_size", "patch_size", "in_channels", "num_classes", "dim", "depth",
            "heads", "mlp_dim", "dropout")
    model = SmallViT(**{k: settings["architecture"][k] for k in keys}).to(args.device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    prep = settings["preprocessing"]
    data = OilSpillDataset(manifest, split="test", size=settings["architecture"]["image_size"],
                           channels=prep["channels"], normalization=prep["normalization"],
                           noise_filter=prep["noise_filter"])
    print("Scoring the frozen checkpoint on the 450 held-out images", flush=True)
    metrics = evaluate(model, DataLoader(data, batch_size=8, shuffle=False), args.device)
    assert metrics["n"] == 450
    assert [sum(row) for row in metrics["confusion_matrix_rows_actual_columns_predicted"]] == [150] * 3
    record = {
        "benchmark": {"doi": DOI, "archive_md5": ARCHIVE_MD5, "test_manifest_sha256": file_digest(manifest),
                      "class_counts": dict(LABEL_COUNTS), "exact_file_overlap_with_train_or_validation": 0,
                      "scene_level_independence_verified": False},
        "model": {"variant": "balanced", "selected_epoch": 5, "checkpoint_sha256": SELECTED_SHA,
                  "train_validation_manifest_sha256": TRAIN_MANIFEST},
        "test": metrics,
    }
    text = json.dumps(record, indent=2) + "\n"
    (args.output / "official-test.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
