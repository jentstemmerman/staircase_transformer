import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.training.trainer import load_config
from src.training.width_sweep import run_width_sweep, width_plan


class WidthSweepTests(unittest.TestCase):
    def test_plan_and_tiny_end_to_end_study(self):
        base = load_config('configs/one_hop_width_sweep.yaml')
        original = copy.deepcopy(base)
        plan = width_plan(base)
        self.assertEqual(len(plan), 24)
        self.assertEqual({entry['width'] for entry in plan}, {16, 32, 64, 128})
        self.assertEqual(base, original)
        for entry in plan:
            config = entry['config']
            self.assertEqual(config['model']['d_ff'], 2 * entry['width'])
            self.assertEqual(config['model']['n_layers'], 12)
            self.assertEqual(config['model']['shift_start_layer'], 5)
            self.assertEqual(config['model']['n_heads'], 4)
            self.assertEqual(config['training']['steps'], 10000)
            if entry['variant'] == 'staircase':
                self.assertEqual(config['training']['regularizer']['weight'], 0.03)
            else:
                self.assertNotIn('regularizer', config['training'])
            expected = ('causal', 'last') if entry['variant'] == 'standard' else ('shifted', 'concat')
            self.assertEqual((config['model']['architecture'], config['model']['readout']), expected)

        base['study'].update(widths=[16], seeds=[0], validation_threshold=.5)
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', steps=2, batch_size=8, warmup_steps=1,
                                eval_every=1, checkpoint_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'sweep'
            result = run_width_sweep(base, output)
            self.assertEqual(len(result['runs']), 2)
            standard = next(row for row in result['runs'] if row['variant'] == 'standard')
            staircase = next(row for row in result['runs'] if row['variant'] == 'staircase')
            self.assertEqual(standard['classifier_input_features'], 16)
            self.assertEqual(staircase['classifier_input_features'], 96)
            import csv
            with (output / 'width_16/staircase_seed0/history.csv').open() as stream:
                history = list(csv.DictReader(stream))
            self.assertTrue(all(float(row['regularizer_loss']) > 0 for row in history))
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'complete')
            self.assertTrue((output / 'REPORT.md').exists())
            with self.assertRaises(FileExistsError):
                run_width_sweep(base, output)

    def test_rejects_width_with_invalid_rope_head_dimension(self):
        base = load_config('configs/one_hop_width_sweep.yaml')
        base['study']['widths'] = [4]
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            width_plan(base)

    def test_staircase_cannot_silently_disable_regularization(self):
        for setting in (None, {'type': 'joint_sigreg', 'weight': 0}):
            base = load_config('configs/one_hop_width_sweep.yaml')
            base['study']['staircase_regularizer'] = setting
            with self.assertRaisesRegex(ValueError, 'requires a positive SIGReg'):
                width_plan(base)


if __name__ == '__main__':
    unittest.main()
