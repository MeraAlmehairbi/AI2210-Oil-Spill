import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from models.vit import SmallViT
from train_small_vit import evaluate
from vit_imbalance import make_training_strategy, select_oil_fraction
from vit_attention import attention_rollout

torch.set_num_threads(1)


def test_model_shape_and_backward():
    torch.manual_seed(3)
    model = SmallViT(image_size=32, patch_size=8, dim=24, depth=2, heads=3, mlp_dim=48)
    result = model(torch.randn(2, 2, 32, 32))
    assert result.shape == (2, 3)
    result.sum().backward()
    assert model.patch_embed.weight.grad is not None
    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 32, 32))


def test_evaluation_probabilities_and_confusion():
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x
    x = torch.tensor([[5., 0., 0.], [0., 4., 0.], [0., 0., 5.]])
    y = torch.tensor([0, 1, 2])
    result = evaluate(Identity(), DataLoader(TensorDataset(x, y), batch_size=2), 'cpu')
    assert result['accuracy'] == 1.0
    assert result['macro_f1'] == 1.0
    assert result['confusion_matrix_rows_actual_columns_predicted'] == np.eye(3, dtype=int).tolist()
    assert np.isfinite(result['log_loss'])


def test_recorded_metrics_arithmetic():
    result = json.loads((ROOT / 'results/small_vit/validation.json').read_text())
    matrix = np.asarray(result['confusion_matrix_rows_actual_columns_predicted'])
    assert matrix.sum() == result['n'] == 512
    assert matrix.trace() == result['correct'] == 297
    assert matrix.trace() / matrix.sum() == pytest.approx(result['accuracy'])
    f1 = [2 * matrix[i, i] / (matrix[:, i].sum() + matrix[i, :].sum()) for i in range(3)]
    assert np.mean(f1) == pytest.approx(result['macro_f1'])


def test_imbalance_strategies_are_reproducible_and_training_only():
    rows = ([{'label': 'Oil', 'image': str(i)} for i in range(8)] +
            [{'label': 'No_oil', 'image': str(i)} for i in range(4)] +
            [{'label': 'Lookalike', 'image': str(i)} for i in range(4)])
    before = list(rows)
    reduced = select_oil_fraction(rows, 0.5, 2210)
    assert rows == before
    assert reduced == select_oil_fraction(rows, 0.5, 2210)
    assert len(reduced) == 12
    assert sum(row['label'] == 'Oil' for row in reduced) == 4
    with pytest.raises(ValueError):
        select_oil_fraction(rows, 0, 2210)
    sampler, weights, counts = make_training_strategy(rows, 'weighted', torch.Generator().manual_seed(2))
    assert sampler is None and counts == {'Oil': 8, 'No_oil': 4, 'Lookalike': 4}
    assert weights[0] < weights[1] == weights[2]
    sample_a = make_training_strategy(rows, 'balanced', torch.Generator().manual_seed(2))[0]
    sample_b = make_training_strategy(rows, 'balanced', torch.Generator().manual_seed(2))[0]
    assert list(sample_a) == list(sample_b)
    assert sample_a.weights[0] < sample_a.weights[-1]


def test_attention_rollout_matches_prediction_and_cleans_hooks():
    torch.manual_seed(4)
    model = SmallViT(image_size=32, patch_size=8, dim=24, depth=2, heads=3, mlp_dim=48)
    model.eval()
    images = torch.randn(2, 2, 32, 32)
    with torch.no_grad():
        baseline = model(images)
    logits, maps = attention_rollout(model, images)
    assert torch.allclose(logits, baseline, atol=1e-5, rtol=1e-5)
    assert maps.shape == (2, 4, 4)
    assert torch.isfinite(maps).all() and (maps >= 0).all()
    assert (maps.sum(dim=(1, 2)) <= 1.0 + 1e-6).all()
    assert all(not layer.self_attn._forward_hooks and not layer.self_attn._forward_pre_hooks
               for layer in model.encoder.layers)
    with pytest.raises(ValueError):
        attention_rollout(model.train(), images)


def test_synthetic_checkpoint_evaluation_and_attention(tmp_path, monkeypatch):
    import tifffile
    import evaluate_small_vit
    import visualize_vit_attention
    from train_small_vit import digest

    rng = np.random.default_rng(8)
    tifffile.imwrite(tmp_path / 'synthetic.tif', rng.uniform(-50, 0, (64, 64, 2)).astype(np.float32))
    manifest = tmp_path / 'dataset_manifest.csv'
    manifest.write_text('image,mask,label,split\nsynthetic.tif,,Oil,validation\n')
    architecture = {'image_size': 32, 'patch_size': 8, 'in_channels': 2, 'num_classes': 3,
                    'dim': 24, 'depth': 2, 'heads': 3, 'mlp_dim': 48, 'dropout': 0.1}
    model = SmallViT(**architecture)
    checkpoint = tmp_path / 'synthetic.pt'
    torch.save({'model_state': model.state_dict(), 'epoch': 1,
                'settings': {'architecture': architecture, 'validation_n': 1,
                             'manifest_sha256': digest(manifest),
                             'preprocessing': {'channels': 'both', 'noise_filter': 'none',
                                               'normalization': 'fixed'}}}, checkpoint)
    output = tmp_path / 'metrics.json'
    monkeypatch.setattr(evaluate_small_vit, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--checkpoint', str(checkpoint), '--output', str(output)])
    evaluate_small_vit.main()
    assert json.loads(output.read_text())['validation']['n'] == 1
    image = tmp_path / 'attention.png'
    monkeypatch.setattr(visualize_vit_attention, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['visualize', '--checkpoint', str(checkpoint), '--index', '0', '--output', str(image)])
    visualize_vit_attention.main()
    assert image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
