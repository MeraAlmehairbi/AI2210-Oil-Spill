import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compare_vit_runs import compare, NAMES


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.baseline = self.root / 'baseline'
        self.runs = self.root / 'runs'
        self.settings = {'seed': 2210, 'epochs': 1, 'batch_size': 8, 'optimizer': 'AdamW',
                         'learning_rate': 0.0003, 'weight_decay': 0.01, 'loss': 'cross_entropy',
                         'architecture': {'image_size': 256, 'patch_size': 32, 'in_channels': 2,
                                          'num_classes': 3, 'dim': 192, 'depth': 6, 'heads': 3,
                                          'mlp_dim': 768, 'dropout': 0.0, 'pretrained': False},
                         'preprocessing': {'channels': 'both', 'normalization': 'fixed',
                                           'noise_filter': 'none', 'resize': 'index sampling'},
                         'validation_n': 512, 'manifest_sha256': 'abc',
                         'deterministic_algorithms': True,
                         'selection': 'lowest validation log loss; ties keep earliest epoch'}
        self.make_run(self.baseline, self.settings, [[183,10,45],[85,19,33],[39,3,95]])

    def tearDown(self):
        self.tmp.cleanup()

    def make_run(self, folder, settings, matrix):
        folder.mkdir(parents=True)
        ck = b'not a real model'
        (folder / 'best.pt').write_bytes(ck)
        correct = sum(matrix[i][i] for i in range(3))
        f1 = sum(2 * matrix[i][i] / (sum(matrix[i]) + sum(row[i] for row in matrix)) for i in range(3)) / 3
        data = {'settings': settings, 'checkpoint': 'best.pt', 'checkpoint_sha256': hashlib.sha256(ck).hexdigest(), 'selected_epoch': 1,
                'validation': {'n': 512, 'correct': correct, 'accuracy': correct / 512, 'macro_f1': f1, 'log_loss': .9,
                               'class_order': ['Oil','No_oil','Lookalike'], 'confusion_matrix_rows_actual_columns_predicted': matrix}}
        (folder / 'results.json').write_text(json.dumps(data))
        (folder / 'history.json').write_text(json.dumps([{'epoch': 1, 'log_loss': .9, 'accuracy': correct / 512, 'macro_f1': f1, 'confusion_matrix_rows_actual_columns_predicted': matrix}]))

    def test_incomplete_is_provisional(self):
        report = compare(self.baseline, self.runs)
        self.assertFalse(report['complete'])
        self.assertIsNone(report['winner'])
        self.assertEqual(len(report['not_verified']), 6)
        self.assertAlmostEqual(report['ranked'][0]['no_oil_recall'], 19/137)

    def test_complete_ranks_by_macro_f1(self):
        for i, name in enumerate(NAMES):
            settings = dict(self.settings, oil_fraction=.25 if name.startswith('rare-') else 1.0,
                            imbalance_strategy=name.removeprefix('rare-'))
            matrix = [[200,10,28],[60,50,27],[30,10,97]] if i == 1 else [[183,10,45],[85,19,33],[39,3,95]]
            self.make_run(self.runs / name, settings, matrix)
        report = compare(self.baseline, self.runs)
        self.assertTrue(report['complete'])
        self.assertEqual(report['winner'], 'weighted')
        self.assertEqual(report['ranked'][0]['run'], 'weighted')

    def test_different_manifest_excluded(self):
        settings = dict(self.settings, manifest_sha256='different', oil_fraction=1.0, imbalance_strategy='standard')
        self.make_run(self.runs / 'standard', settings, [[183,10,45],[85,19,33],[39,3,95]])
        report = compare(self.baseline, self.runs)
        self.assertIn('common settings or manifest differ', report['not_verified']['standard'])

    def test_missing_same_baseline_and_run_field_rejected(self):
        baseline_path = self.baseline / 'results.json'
        data = json.loads(baseline_path.read_text())
        del data['settings']['seed']
        baseline_path.write_text(json.dumps(data))
        settings = dict(self.settings, oil_fraction=1.0, imbalance_strategy='standard')
        del settings['seed']
        self.make_run(self.runs / 'standard', settings, [[183,10,45],[85,19,33],[39,3,95]])
        with self.assertRaisesRegex(ValueError, 'missing common setting: seed'):
            compare(self.baseline, self.runs)

    def test_missing_nested_and_null_settings_excluded(self):
        settings = dict(self.settings, oil_fraction=1.0, imbalance_strategy='standard')
        settings['architecture'] = dict(self.settings['architecture'])
        del settings['architecture']['pretrained']
        self.make_run(self.runs / 'standard', settings, [[183,10,45],[85,19,33],[39,3,95]])
        settings2 = dict(self.settings, oil_fraction=1.0, imbalance_strategy='weighted', seed=None)
        self.make_run(self.runs / 'weighted', settings2, [[183,10,45],[85,19,33],[39,3,95]])
        report = compare(self.baseline, self.runs)
        self.assertIn('architecture.pretrained', report['not_verified']['standard'])
        self.assertIn('missing common setting: seed', report['not_verified']['weighted'])
        self.assertIsNone(report['winner'])

    def test_oil_recall_and_false_alarm_metrics(self):
        row = compare(self.baseline, self.runs)['ranked'][0]
        self.assertAlmostEqual(row['oil_recall'], 183/238)
        self.assertEqual(row['false_oil_alarms'], 124)
        self.assertEqual(row['lookalike_false_oil'], 39)
        self.assertAlmostEqual(row['false_oil_alarm_rate'], 124/274)

    def test_bad_checkpoint_excluded(self):
        settings = dict(self.settings, oil_fraction=1.0, imbalance_strategy='standard')
        self.make_run(self.runs / 'standard', settings, [[183,10,45],[85,19,33],[39,3,95]])
        (self.runs / 'standard' / 'best.pt').write_bytes(b'changed')
        report = compare(self.baseline, self.runs)
        self.assertIn('checkpoint hash mismatch', report['not_verified']['standard'])
        self.assertFalse(report['complete'])


if __name__ == '__main__':
    unittest.main()
