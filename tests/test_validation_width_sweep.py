import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.training.trainer import load_config
from src.training.validation_width_sweep import report, run_sweep
from src.training.width_sweep import width_plan


class ValidationWidthSweepTests(unittest.TestCase):
    def test_matched_normal_baselines(self):
        base = load_config('configs/graph_exact_distance_two_hop_width_comparison.yaml')
        plan = width_plan(base)
        self.assertEqual(len(plan), 36)
        for entry in plan:
            config = entry['config']
            self.assertEqual(config['data'], base['data'])
            self.assertEqual(config['training']['steps'], 10000)
            if entry['variant'] == 'standard':
                self.assertNotIn('regularizer', config['training'])
            else:
                expected = 'joint_sigreg' if entry['variant'] == 'standard_sigreg' else 'per_example_sigreg'
                self.assertEqual(config['training']['regularizer']['type'], expected)
        base['study'].update(widths=[16], seeds=[0])
        for name in ('staircase_regularizer', 'standard_regularizer'):
            base['study'][name]['num_projections'] = 4
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', compile_mode=None, steps=2, batch_size=8,
                                warmup_steps=1, eval_every=1, checkpoint_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            with patch('src.training.trainer.evaluate_checkpoint', side_effect=AssertionError('No test inference')):
                result = run_sweep(base, Path(temporary) / 'comparison')
            self.assertEqual(len(result['runs']), 3)
            rows = {r['variant']: r for r in result['runs']}
            self.assertEqual(rows['standard']['final_regularizer_loss'], 0.)
            self.assertGreater(rows['standard_sigreg']['final_regularizer_loss'], 0.)
            self.assertGreater(rows['staircase']['final_regularizer_loss'], 0.)
            self.assertEqual(len({json.dumps(r['fingerprints'], sort_keys=True) for r in rows.values()}), 1)

    def test_two_hop_plan_and_validation_only_resume(self):
        base = load_config('configs/graph_exact_distance_two_hop_per_example_width_sweep.yaml')
        original = copy.deepcopy(base)
        plan = width_plan(base)
        self.assertEqual(len(plan), 12)
        self.assertEqual(base, original)
        for entry in plan:
            config = entry['config']
            self.assertEqual(config['data']['hops'], [2])
            self.assertEqual(config['model']['d_ff'], 2 * entry['width'])
            self.assertEqual(config['training']['regularizer']['type'], 'per_example_sigreg')
            self.assertEqual(config['model']['n_layers'], 12)
        base['study'].update(widths=[16], seeds=[0])
        base['study']['staircase_regularizer']['num_projections'] = 4
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', compile_mode=None, steps=2, batch_size=8,
                                warmup_steps=1, eval_every=1, checkpoint_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'sweep'
            run_sweep(base, output, prepare_only=True)
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'prepared')
            with patch('src.training.trainer.evaluate_checkpoint', side_effect=AssertionError('No test inference')):
                result = run_sweep(base, output, resume=True)
            self.assertEqual(len(result['runs']), 1)
            self.assertEqual(result['runs'][0]['steps'], 2)
            self.assertNotIn('test_accuracy', result['runs'][0])
            with patch('src.training.validation_width_sweep.train', side_effect=AssertionError('Already complete')):
                replay = run_sweep(base, output, resume=True)
            self.assertEqual(result, replay)
            changed = copy.deepcopy(base)
            changed['training']['lr'] *= 2
            with self.assertRaisesRegex(ValueError, 'configuration changed'):
                run_sweep(changed, output, resume=True)
            with self.assertRaises(FileExistsError):
                run_sweep(base, output)

    def test_incomplete_seed_group_cannot_pass(self):
        base = load_config('configs/graph_exact_distance_two_hop_per_example_width_sweep.yaml')
        with tempfile.TemporaryDirectory() as temporary:
            result = report(Path(temporary), [dict(width=32, variant='staircase', seed=0,
                                                   validation_accuracy=1.)], base)
            self.assertFalse(result['summary'][0]['all_seeds_pass'])


if __name__ == '__main__':
    unittest.main()
