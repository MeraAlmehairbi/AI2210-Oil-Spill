"""Evaluate a trusted Small ViT checkpoint on the project's validation split.

Checkpoints use Python pickle; only load files from a trusted source.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import OilSpillDataset
from models.vit import SmallViT
from train_small_vit import ROOT, digest, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    manifest = ROOT / 'dataset_manifest.csv'
    # Only use trusted checkpoints: weights_only=False can execute pickle code.
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    settings = checkpoint['settings']
    if digest(manifest) != settings['manifest_sha256']:
        raise ValueError('Manifest does not match checkpoint training manifest')
    a = settings['architecture']
    model = SmallViT(**{key: a[key] for key in ('image_size', 'patch_size', 'in_channels',
                     'num_classes', 'dim', 'depth', 'heads', 'mlp_dim', 'dropout')})
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(args.device)
    p = settings['preprocessing']
    data = OilSpillDataset(manifest, split='validation', size=a['image_size'],
                           channels=p['channels'], noise_filter=p['noise_filter'],
                           normalization=p['normalization'])
    if len(data) != settings['validation_n']:
        raise ValueError('Validation split size does not match the checkpoint')
    metrics = evaluate(model, DataLoader(data, batch_size=args.batch_size, shuffle=False), args.device)
    result = {'checkpoint_sha256': digest(args.checkpoint), 'selected_epoch': checkpoint['epoch'],
              'manifest_sha256': digest(manifest), 'validation': metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
