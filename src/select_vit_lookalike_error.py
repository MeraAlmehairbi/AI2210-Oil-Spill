"""Locate the first Lookalike-to-Oil validation error of a trusted ViT checkpoint.

This selects an example; it does not use the test set or claim an explanation.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import OilSpillDataset
from models.vit import SmallViT
from train_small_vit import ROOT, digest


def first_lookalike_false_alarm(actual, predicted):
    """Return the first batch index, or None if this batch has no such error."""
    if len(actual) != len(predicted):
        raise ValueError('actual and predicted lengths differ')
    return next((i for i, (a, p) in enumerate(zip(actual, predicted))
                 if int(a) == 2 and int(p) == 0), None)


def select_case(checkpoint_path, manifest, device='cpu', batch_size=8):
    if batch_size < 1:
        raise ValueError('batch size must be positive')
    # Only load trusted checkpoints: weights_only=False can execute pickle code.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    settings = checkpoint['settings']
    if digest(manifest) != settings['manifest_sha256']:
        raise ValueError('Manifest does not match checkpoint')
    architecture, prep = settings['architecture'], settings['preprocessing']
    keys = ('image_size', 'patch_size', 'in_channels', 'num_classes', 'dim', 'depth', 'heads', 'mlp_dim', 'dropout')
    model = SmallViT(**{key: architecture[key] for key in keys})
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(device).eval()
    dataset = OilSpillDataset(manifest, split='validation', size=architecture['image_size'],
                              channels=prep['channels'], noise_filter=prep['noise_filter'],
                              normalization=prep['normalization'])
    if len(dataset) != settings['validation_n']:
        raise ValueError('Validation size does not match checkpoint')
    offset = 0
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
            predictions = model(images.float().to(device)).argmax(dim=1).cpu().tolist()
            position = first_lookalike_false_alarm(labels.tolist(), predictions)
            if position is not None:
                index = offset + position
                return {'checkpoint_sha256': digest(checkpoint_path), 'manifest_sha256': digest(manifest),
                        'selection': 'first Lookalike predicted Oil in validation manifest order',
                        'validation_index': index, 'image': dataset.rows[index]['image'],
                        'actual': 'Lookalike', 'predicted': 'Oil'}
            offset += len(labels)
    raise ValueError('No Lookalike-to-Oil error found in validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted checkpoint only')
    parser.add_argument('--output', type=Path, required=True, help='Private output JSON path')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    case = select_case(args.checkpoint, ROOT / 'dataset_manifest.csv', args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(case, indent=2) + '\n')
    print(json.dumps(case, indent=2))
    print('To create its overlay, run src/visualize_vit_attention.py with this checkpoint and --index',
          case['validation_index'])


if __name__ == '__main__':
    main()
