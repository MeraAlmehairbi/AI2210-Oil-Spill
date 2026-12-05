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
