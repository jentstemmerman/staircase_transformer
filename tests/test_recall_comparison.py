import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.training.recall_comparison import audit_data, audit_initialization, plan_trials, run
from src.training.trainer import load_config


class RecallComparisonTests(unittest.TestCase):
    def config(self):
        config = load_config('configs/recall_comparison.yaml')
        config['model'].update(d_model=16, n_heads=2, d_ff=32, n_layers=3)
        config['data'].update(train_size=32, validation_size=32, test_size=32)
        config['training'].update(device='cpu', compile_mode=None, steps=2,
                                  eval_every=2, checkpoint_every=2, warmup_steps=1)
        config['study']['seeds'] = [0]
        return config

    def test_raw_lookup_labels_balance_split_separation_and_matched_initialization(self):
        config = self.config()
        audit = audit_data(config['data'])
        self.assertTrue(audit['mappings_disjoint'])
        self.assertEqual(audit['chance_accuracy'], 1 / 16)
        self.assertEqual(set(audit['splits']['validation']['label_counts'].values()), {2})
        initialization = audit_initialization(config, plan_trials(config))
        self.assertEqual(initialization['0']['standard'], initialization['0']['staircase'])

    def test_runner_replays_checkpoints_tracks_predictions_and_resumes(self):
        config = self.config()
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'comparison'
            rows = run(config, output)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['fingerprints'], rows[1]['fingerprints'])
            for row in rows:
                self.assertEqual(sum(row['final_prediction_counts'].values()), 32)
                with (output / row['id'] / 'history.csv').open() as stream:
                    final = list(csv.DictReader(stream))[-1]
                counts = json.loads(final['validation_prediction_counts'])
                self.assertEqual(counts, row['final_prediction_counts'])
                self.assertEqual(int(final['validation_predicted_classes']), len(counts))
                self.assertEqual(float(final['validation_majority_prediction_fraction']),
                                 max(counts.values()) / 32)
            last = output / 'standard_seed0' / 'last.pt'
            before = last.read_bytes()
            self.assertEqual(rows, run(config, output, resume=True))
            self.assertEqual(before, last.read_bytes())


if __name__ == '__main__':
    unittest.main()
