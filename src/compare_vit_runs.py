#!/usr/bin/env python3
"""Compare completed Small ViT runs on their common validation set only.

Use only with trusted, locally generated run files. Does not load checkpoints.
Missing/invalid runs are excluded and marked; no final winner is declared until
all six runs validate. Per-run checkpoints were originally selected by minimum
validation log loss; their selected checkpoints are ranked here by macro F1.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

NAMES = ('standard', 'weighted', 'balanced', 'rare-standard', 'rare-weighted', 'rare-balanced')
LABELS = ('Oil', 'No_oil', 'Lookalike')
SUPPORTS = (238, 137, 137)
COMMON_KEYS = ('seed', 'epochs', 'batch_size', 'optimizer', 'learning_rate', 'weight_decay', 'loss', 'architecture', 'preprocessing', 'validation_n', 'manifest_sha256', 'deterministic_algorithms', 'selection')
NESTED_KEYS = {
    'architecture': ('image_size', 'patch_size', 'in_channels', 'num_classes', 'dim', 'depth', 'heads', 'mlp_dim', 'dropout', 'pretrained'),
    'preprocessing': ('channels', 'normalization', 'noise_filter', 'resize'),
}


def require_settings(settings):
    """Reject missing provenance even when both runs omit the same field."""
    if not isinstance(settings, dict):
        raise ValueError('settings must be an object')
    for key in COMMON_KEYS:
        if key not in settings or settings[key] is None or settings[key] == '':
            raise ValueError(f'missing common setting: {key}')
    for key, required in NESTED_KEYS.items():
        values = settings[key]
        if not isinstance(values, dict):
            raise ValueError(f'{key} must be an object')
        for nested in required:
            if nested not in values or values[nested] is None or values[nested] == '':
                raise ValueError(f'missing common setting: {key}.{nested}')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_run(name, folder, expected_settings, baseline=False):
    data = json.loads((folder / 'results.json').read_text())
    history = json.loads((folder / 'history.json').read_text())
    settings = data['settings']
    require_settings(expected_settings)
    require_settings(settings)
    if any(settings[k] != expected_settings[k] for k in COMMON_KEYS):
        raise ValueError('common settings or manifest differ from baseline')
    if not baseline:
        expected_fraction = 0.25 if name.startswith('rare-') else 1.0
        expected_strategy = name.removeprefix('rare-')
        if settings.get('oil_fraction') != expected_fraction or settings.get('imbalance_strategy') != expected_strategy:
            raise ValueError('strategy or oil fraction does not match run name')
    if sha256(folder / data['checkpoint']) != data['checkpoint_sha256']:
        raise ValueError('checkpoint hash mismatch')
    if not history or data['selected_epoch'] != min(history, key=lambda h: h['log_loss'])['epoch']:
        raise ValueError('checkpoint epoch was not selected by validation log loss')
    v = data['validation']
    selected = next(h for h in history if h['epoch'] == data['selected_epoch'])
    if selected['confusion_matrix_rows_actual_columns_predicted'] != v['confusion_matrix_rows_actual_columns_predicted'] or any(not math.isclose(selected[k], v[k], abs_tol=1e-8) for k in ('accuracy', 'macro_f1', 'log_loss')):
        raise ValueError('re-evaluation does not match selected epoch history')
    matrix = v['confusion_matrix_rows_actual_columns_predicted']
    if tuple(v['class_order']) != LABELS or len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError('unexpected class order or confusion matrix')
    if tuple(map(sum, matrix)) != SUPPORTS or v['n'] != sum(SUPPORTS):
        raise ValueError('validation class supports do not match baseline')
    correct = sum(matrix[i][i] for i in range(3))
    accuracy = correct / v['n']
    f1 = sum(2 * matrix[i][i] / (sum(matrix[i]) + sum(row[i] for row in matrix)) if (sum(matrix[i]) + sum(row[i] for row in matrix)) else 0 for i in range(3)) / 3
    if correct != v['correct'] or not math.isclose(accuracy, v['accuracy'], abs_tol=1e-9) or not math.isclose(f1, v['macro_f1'], abs_tol=1e-9):
        raise ValueError('metrics do not match confusion matrix')
    if not math.isfinite(v['log_loss']):
        raise ValueError('invalid validation log loss')
    return {'run': name, 'selected_epoch': data['selected_epoch'], 'accuracy': accuracy, 'macro_f1': f1,
            'oil_recall': matrix[0][0] / sum(matrix[0]),
            'false_oil_alarms': matrix[1][0] + matrix[2][0],
            'false_oil_alarm_rate': (matrix[1][0] + matrix[2][0]) / (sum(matrix[1]) + sum(matrix[2])),
            'lookalike_false_oil': matrix[2][0],
            'no_oil_recall': matrix[1][1] / sum(matrix[1]), 'validation_log_loss': v['log_loss'],
            'checkpoint_sha256': data['checkpoint_sha256'], 'confusion_matrix': matrix}


def compare(baseline_dir, runs_dir):
    baseline_data = json.loads((baseline_dir / 'results.json').read_text())
    settings = baseline_data['settings']
    require_settings(settings)
    if settings['validation_n'] != 512:
        raise ValueError('baseline provenance incomplete')
    baseline = read_run('historical-baseline', baseline_dir, settings, baseline=True)
    rows, missing = [baseline], {}
    for name in NAMES:
        try:
            rows.append(read_run(name, runs_dir / name, settings))
        except (OSError, KeyError, ValueError, TypeError, IndexError, json.JSONDecodeError) as exc:
            missing[name] = str(exc)
    rows.sort(key=lambda r: (-r['macro_f1'], r['validation_log_loss'], r['run']))
    return {'manifest_sha256': settings['manifest_sha256'], 'metric': 'validation macro F1',
            'selection': 'each run: lowest validation log loss; between selected checkpoints: highest validation macro F1; ties: lower log loss, then name',
            'complete': not missing, 'winner': rows[0]['run'] if not missing else None, 'ranked': rows, 'not_verified': missing}


def render(report):
    lines = ['# Small ViT validation comparison', '',
             'Same 512-image validation split; never a held-out test result. Each checkpoint was selected within its run by lowest validation log loss. The selected checkpoints are ranked below by validation macro F1; ties use lower log loss, then run name.', '',
             '**Final selection: ' + (report['winner'] if report['complete'] else 'not yet possible; one or more runs are missing or invalid') + '.**', '',
             '| Rank | Run | Macro F1 | Log loss | Oil recall | False oil alarms | No-oil recall | Accuracy |', '|---:|---|---:|---:|---:|---:|---:|---:|']
    for rank, row in enumerate(report['ranked'], 1):
        lines.append(f"| {rank} | {row['run']} | {row['macro_f1']:.4f} | {row['validation_log_loss']:.4f} | {row['oil_recall']:.2%} | {row['false_oil_alarms']}/274 ({row['false_oil_alarm_rate']:.2%}) | {row['no_oil_recall']:.2%} | {row['accuracy']:.2%} |")
    lines += ['', 'False oil alarms are No_oil or Lookalike examples predicted Oil (out of 274 non-oil validation images); per-class counts are in the JSON confusion matrices.']
    if report['not_verified']:
        lines += ['', 'Not verified: ' + ', '.join(report['not_verified']) + '. Inspect their job logs before drawing conclusions.']
    lines += ['', 'Reduced-oil runs are training-set stress tests; their training distribution differs from the full-data runs. One seed does not establish statistical significance. The official test split must be verified independently before a single final test evaluation.', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir', type=Path, required=True)
    p.add_argument('--runs-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    args = p.parse_args()
    report = compare(args.baseline_dir, args.runs_dir)
    if sha256(args.manifest) != report['manifest_sha256']:
        raise ValueError('provided manifest does not match run provenance')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'ranked-validation.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output_dir / 'ranked-validation.md').write_text(render(report))
    print(render(report))


if __name__ == '__main__':
    main()
