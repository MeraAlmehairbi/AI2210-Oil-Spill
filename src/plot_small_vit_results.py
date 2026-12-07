#!/usr/bin/env python3
"""Plot the historical Small ViT baseline from its saved history and recheck.

The confusion matrix and accuracy graph are validation-set results. The loss
figure includes training loss and validation log loss, explicitly labelled.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', required=True, type=Path)
    parser.add_argument('--validation', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    hist = json.loads(args.history.read_text())
    report = json.loads(args.validation.read_text())
    val = report['validation']
    classes = val['class_order']
    matrix = np.array(val['confusion_matrix_rows_actual_columns_predicted'], dtype=int)
    assert classes == ['Oil', 'No_oil', 'Lookalike'] and matrix.shape == (3, 3)
    assert tuple(matrix.sum(axis=1)) == (238, 137, 137)
    assert matrix.sum() == val['n'] == 512 and matrix.trace() == val['correct']
    assert math.isclose(matrix.trace() / matrix.sum(), val['accuracy'], abs_tol=1e-10)
    selected = next(row for row in hist if row['epoch'] == report['selected_epoch'])
    assert selected['confusion_matrix_rows_actual_columns_predicted'] == matrix.tolist()
    assert math.isclose(selected['log_loss'], val['log_loss'], abs_tol=1e-10)
    assert [row['epoch'] for row in hist] == [1, 2, 3, 4, 5]
    assert min(hist, key=lambda row: row['log_loss'])['epoch'] == report['selected_epoch']
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set(title='Small ViT Confusion Matrix — Validation', xlabel='Predicted label', ylabel='True label',
           xticks=np.arange(3), yticks=np.arange(3), xticklabels=classes, yticklabels=classes)
    for row in range(3):
        for col in range(3):
            value = int(matrix[row, col])
            ax.text(col, row, str(value), ha='center', va='center', color='white' if value > matrix.max() / 2 else '#08306b')
    fig.colorbar(im, ax=ax, label='Images')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'small_vit_confusion_matrix.png', dpi=100)
    plt.close(fig)

    epochs = [row['epoch'] for row in hist]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(epochs, [row['train_loss'] for row in hist], marker='o', label='Training cross-entropy loss')
    ax.plot(epochs, [row['log_loss'] for row in hist], marker='o', label='Validation log loss')
    ax.set(title='Small ViT Loss — Training and Validation', xlabel='Epoch', ylabel='Loss', xticks=epochs)
    ax.axvline(report['selected_epoch'], color='0.45', linestyle='--', linewidth=1, label='Selected epoch (validation loss)')
    ax.grid(True, alpha=.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output_dir / 'small_vit_loss.png', dpi=100)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(epochs, [100 * row['accuracy'] for row in hist], marker='o')
    ax.set(title='Small ViT Accuracy — Validation', xlabel='Epoch', ylabel='Validation accuracy (%)', xticks=epochs)
    ax.axvline(report['selected_epoch'], color='0.45', linestyle='--', linewidth=1, label='Selected epoch (validation loss)')
    ax.grid(True, alpha=.6)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output_dir / 'small_vit_accuracy.png', dpi=100)
    plt.close(fig)


if __name__ == '__main__':
    main()
