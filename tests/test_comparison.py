import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
import yaml

from src.training.comparison import comparison_plan, run_comparison
from src.training.trainer import load_config


class ComparisonTests(unittest.TestCase):
    def test_plan_matches_settings_and_keeps_readouts_in_distinct_directories(self):
        base = load_config('configs/phase1_edge_tokens.yaml')
        original = copy.deepcopy(base)
        plan = comparison_plan(base, ['shifted'], [0, 1], ['last', 'concat'])
        self.assertEqual([name for name, _ in plan],
                         ['shifted_last_seed0', 'shifted_last_seed1',
                          'shifted_concat_seed0', 'shifted_concat_seed1'])
        for index in range(2):
            last, concat = copy.deepcopy(plan[index][1]), copy.deepcopy(plan[index + 2][1])
            self.assertEqual(last['model'].pop('readout'), 'last')
            self.assertEqual(concat['model'].pop('readout'), 'concat')
            self.assertEqual(last, concat)
        self.assertEqual(base, original)
        legacy = comparison_plan(base, ['causal', 'shifted'], [0])
        self.assertEqual([name for name, _ in legacy], ['causal_seed0', 'shifted_seed0'])
        for architectures, seeds, readouts in ((['causal', 'shifted'], [0], ['last', 'concat']),
                                               (['shifted'], [0, 0], ['last']),
                                               ([], [0], ['last'])):
            with self.assertRaises(ValueError):
                comparison_plan(base, architectures, seeds, readouts)

    def test_end_to_end_comparison_saves_separate_checkpoints_and_seed_summary(self):
        config = load_config('configs/smoke.yaml')
        config['data'].update(train_size=32, validation_size=16, test_size=16)
        config['training'].update(steps=2, eval_every=1, batch_size=8, warmup_steps=1,
                                  device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            result = run_comparison(config, root, ['shifted'], [0, 1], ['last', 'concat'], True)
            self.assertEqual(json.loads((Path(root) / 'comparison.json').read_text()), result)
            self.assertEqual(len(result['runs']), 4)
            self.assertEqual(len(result['summary']), 2)
            for group in result['summary']:
                self.assertEqual(group['seeds'], [0, 1])
                rows = [r for r in result['runs'] if r['readout'] == group['readout']]
                expected = sum(r['test_accuracy'] for r in rows) / 2
                self.assertEqual(group['test_accuracy']['mean'], expected)
            parameter_counts, costs, samplers = {}, {}, {}
            for row in result['runs']:
                run = Path(root) / row['run']
                saved = yaml.safe_load((run / 'config.yaml').read_text())
                self.assertEqual(saved['model']['readout'], row['readout'])
                test = json.loads((run / 'test.json').read_text())
                self.assertEqual(test['metrics']['count'], 16)
                self.assertEqual(test['readout'], row['readout'])
                parameter_counts[row['readout']] = row['parameters']
                costs[row['readout']] = row['train_flops_estimate']
                checkpoint = torch.load(run / 'last.pt', weights_only=False)
                samplers[(row['readout'], row['seed'])] = checkpoint['sampler_rng']
            # Same backbone; only the wider classification projection costs more.
            extra_width = (config['model']['n_layers'] - 2) * config['model']['d_model']
            self.assertEqual(parameter_counts['concat'] - parameter_counts['last'], extra_width * 2)
            self.assertEqual(costs['concat'] - costs['last'],
                             3 * 2 * 8 * extra_width * 2 * config['training']['steps'])
            for seed in (0, 1):
                torch.testing.assert_close(samplers[('last', seed)], samplers[('concat', seed)])
            with self.assertRaises(FileExistsError):
                run_comparison(config, root, ['shifted'], [0, 1], ['last', 'concat'], True)


if __name__ == '__main__':
    unittest.main()
