import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.benchmarks import make_dataset
from src.training.learning_rate_sweep import (
    effective_config, learning_rate_plan, read_trial, run_learning_rate_sweep, sha256, summarize)
from src.training.trainer import load_config, train


class LearningRateSweepTests(unittest.TestCase):
    def test_plan_changes_only_learning_rate_in_effective_configs(self):
        base = load_config('configs/graph_exact_distance_staircase_lr_sweep.yaml')
        plan = learning_rate_plan(base)
        self.assertEqual(len(plan), 30)
        self.assertEqual(sum(e['lr'] != .001 for e in plan), 24)
        grouped = {}
        for entry in plan:
            config = copy.deepcopy(effective_config(entry['config']))
            config['training']['lr'] = .001
            key = entry['width'], entry['seed']
            if key in grouped:
                self.assertEqual(grouped[key], config)
            grouped[key] = config
            self.assertEqual(config['training']['regularizer']['weight'], .03)
            self.assertEqual(config['model']['readout'], 'concat')
            self.assertEqual(config['training']['steps'], 10000)

    def test_selection_waits_for_every_seed_and_uses_validation_tie_breaks(self):
        base = {'study': {'widths': [32], 'learning_rates': [.001, .003], 'seeds': [0, 1]}}
        # Binary-exact fractions make the intended accuracy tie exact.
        rows = [dict(width=32, lr=.001, seed=0, validation_accuracy=.75, validation_loss=.5),
                dict(width=32, lr=.001, seed=1, validation_accuracy=.875, validation_loss=.4),
                dict(width=32, lr=.003, seed=0, validation_accuracy=.8125, validation_loss=.3)]
        self.assertEqual(summarize(rows, base)[1], {})
        rows.append(dict(width=32, lr=.003, seed=1, validation_accuracy=.8125, validation_loss=.3))
        self.assertEqual(summarize(rows, base)[1], {'32': .003})
        for row in rows:
            row['validation_accuracy'] = .8
            row['validation_loss'] = .4
        self.assertEqual(summarize(rows, base)[1], {'32': .001})

    def test_reference_reuse_and_fresh_trials_never_evaluate_test(self):
        base = load_config('configs/graph_exact_distance_staircase_lr_sweep.yaml')
        base['study'].update(widths=[16], seeds=[0], learning_rates=[.001, .0003])
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', steps=2, batch_size=8, warmup_steps=1,
                                eval_every=1, checkpoint_every=1, compile_mode=None)
        with tempfile.TemporaryDirectory() as directory:
            reference_root = Path(directory)/'reference'
            base['study']['reference_root'] = str(reference_root)
            reference = next(e for e in learning_rate_plan(base) if e['lr'] == .001)
            source = reference_root/'width_16/staircase_seed0'
            train(reference['config'], source)
            before = {name: sha256(source/name) for name in ('best.pt', 'last.pt')}
            with patch('src.training.trainer.make_dataset', wraps=make_dataset) as factory:
                result = run_learning_rate_sweep(base, Path(directory)/'tuning')
            self.assertEqual(len(result['runs']), 2)
            self.assertEqual({r['source'] for r in result['runs']}, {'fresh', 'immutable_reference'})
            self.assertEqual(set(result['selected_learning_rates']), {'16'})
            self.assertTrue(all(call.args[1] != 'test' for call in factory.call_args_list))
            self.assertFalse(list((Path(directory)/'tuning').rglob('test.json')))
            self.assertEqual(before, {name: sha256(source/name) for name in before})
            self.assertEqual(json.loads((Path(directory)/'tuning/status.json').read_text())['state'], 'complete')
            wrong = copy.deepcopy(reference['config'])
            wrong['training']['lr'] = .003
            with self.assertRaisesRegex(ValueError, 'config mismatch'):
                read_trial(source, wrong)


if __name__ == '__main__':
    unittest.main()
