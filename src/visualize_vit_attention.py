"""Save an attention-rollout overlay for one validation image and trusted checkpoint."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import OilSpillDataset
from models.vit import SmallViT
from train_small_vit import LABELS, ROOT, digest
from vit_attention import attention_rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Trusted checkpoint only; loading pickle can execute code')
    parser.add_argument('--index', type=int, required=True, help='Index in validation split')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Never load an untrusted checkpoint: weights_only=False uses pickle.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    settings = checkpoint['settings']
    manifest = ROOT / 'dataset_manifest.csv'
    if digest(manifest) != settings['manifest_sha256']:
        raise ValueError('Manifest does not match checkpoint')
    architecture, prep = settings['architecture'], settings['preprocessing']
    model = SmallViT(**{k: architecture[k] for k in ('image_size', 'patch_size', 'in_channels',
                      'num_classes', 'dim', 'depth', 'heads', 'mlp_dim', 'dropout')})
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.eval()
    dataset = OilSpillDataset(manifest, split='validation', size=architecture['image_size'],
                              channels=prep['channels'], noise_filter=prep['noise_filter'],
                              normalization=prep['normalization'])
    if not 0 <= args.index < len(dataset):
        raise ValueError(f'index must be in [0, {len(dataset) - 1}]')
    image, label = dataset[args.index]
    logits, attention = attention_rollout(model, torch.from_numpy(image).unsqueeze(0))
    weights = attention[0].cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(np.asarray(image[0]), cmap='gray', interpolation='nearest')
    ax.imshow(weights, cmap='magma', alpha=0.5, interpolation='nearest',
              extent=(0, image.shape[2], image.shape[1], 0))
    ax.set_title(f'Validation {args.index}: actual {LABELS[int(label)]}, predicted {LABELS[int(logits.argmax(1))]}')
    ax.axis('off')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print('Saved attention rollout (not a causal explanation):', args.output)


if __name__ == '__main__':
    main()
