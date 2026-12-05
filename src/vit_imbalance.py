"""Reproducible training-only imbalance strategies for the Small ViT."""
from collections import Counter
import random

import torch
from torch.utils.data import WeightedRandomSampler

LABELS = ('Oil', 'No_oil', 'Lookalike')


def select_oil_fraction(rows, fraction, seed):
    """Keep a reproducible fraction of oil training rows; never modify validation."""
    if not 0 < fraction <= 1:
        raise ValueError('oil fraction must be in (0, 1]')
    oil_indices = [i for i, row in enumerate(rows) if row['label'] == 'Oil']
    if not oil_indices:
        raise ValueError('training split has no Oil rows')
    keep_count = max(1, int(len(oil_indices) * fraction))
    if keep_count == len(oil_indices):
        return list(rows)
    selected = set(random.Random(seed).sample(oil_indices, keep_count))
    return [row for i, row in enumerate(rows) if row['label'] != 'Oil' or i in selected]


def make_training_strategy(rows, strategy, generator):
    counts = Counter(row['label'] for row in rows)
    if any(counts[label] == 0 for label in LABELS) or set(counts) != set(LABELS):
        raise ValueError('training split must contain exactly the three expected classes')
    counts = {label: counts[label] for label in LABELS}
    weights = torch.tensor([len(rows) / (len(LABELS) * counts[label]) for label in LABELS],
                           dtype=torch.float32)
    if strategy == 'standard':
        return None, None, counts
    if strategy == 'weighted':
        return None, weights, counts
    if strategy == 'balanced':
        sample_weights = torch.tensor([1.0 / counts[row['label']] for row in rows], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(rows),
                                        replacement=True, generator=generator)
        return sampler, None, counts
    raise ValueError(f'unknown strategy: {strategy}')
