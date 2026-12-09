import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from models.vit import SmallViT
from select_vit_lookalike_error import first_lookalike_false_alarm, select_case
from train_small_vit import digest


def test_selects_only_first_lookalike_false_alarm():
    assert first_lookalike_false_alarm([0, 1, 2, 2], [0, 0, 1, 0]) == 3
    assert first_lookalike_false_alarm([0, 1, 2], [0, 0, 2]) is None
    with pytest.raises(ValueError):
        first_lookalike_false_alarm([2], [])


def test_synthetic_checkpoint_finds_validation_case(tmp_path):
    torch.set_num_threads(1)
    architecture = {'image_size': 32, 'patch_size': 8, 'in_channels': 2, 'num_classes': 3,
                    'dim': 24, 'depth': 2, 'heads': 3, 'mlp_dim': 48, 'dropout': 0.1}
    model = SmallViT(**architecture)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([2., 0., 0.]))
    rng = np.random.default_rng(7)
    rows = []
    for i, (split, label) in enumerate([('train', 'Lookalike'), ('validation', 'No_oil'),
                                        ('validation', 'Lookalike'), ('validation', 'Lookalike')]):
        name = f'{i}.tif'
        tifffile.imwrite(tmp_path / name, rng.uniform(-50, 0, (32, 32, 2)).astype(np.float32))
        rows.append({'image': name, 'mask': '', 'label': label, 'split': split})
    manifest = tmp_path / 'dataset_manifest.csv'
    with manifest.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image', 'mask', 'label', 'split'])
        writer.writeheader()
        writer.writerows(rows)
    settings = {'architecture': architecture, 'validation_n': 3, 'manifest_sha256': digest(manifest),
                'preprocessing': {'channels': 'both', 'noise_filter': 'none', 'normalization': 'fixed'}}
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'model_state': model.state_dict(), 'settings': settings}, checkpoint)
    case = select_case(checkpoint, manifest, batch_size=1)
    assert case['validation_index'] == 1
    assert case['image'] == '2.tif'
    assert (case['actual'], case['predicted']) == ('Lookalike', 'Oil')
    assert case['checkpoint_sha256'] == digest(checkpoint)
    with torch.no_grad():
        model.head.bias.copy_(torch.tensor([0., 0., 2.]))
    torch.save({'model_state': model.state_dict(), 'settings': settings}, checkpoint)
    with pytest.raises(ValueError, match='No Lookalike-to-Oil error'):
        select_case(checkpoint, manifest, batch_size=2)
    manifest.write_text(manifest.read_text() + '\n')
    with pytest.raises(ValueError, match='Manifest does not match'):
        select_case(checkpoint, manifest)
