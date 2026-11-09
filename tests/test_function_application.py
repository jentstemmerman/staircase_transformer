from collections import Counter
import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import json

import torch

from src.benchmarks import make_dataset
from src.benchmarks.function_application import apply_function
from src.training.function_application_study import audit_data, audit_initialization, plan_trials, run
from src.training.trainer import load_config


class FunctionApplicationTests(unittest.TestCase):
    def config(self):
        return dict(task='function_application', n_symbols=8, applications=[1, 2, 3],
                    max_applications=6, train_size=96, validation_size=48, test_size=48,
                    sequence_length=24, seed=123)

    def test_user_example_and_zero_applications(self):
        table = [3, 5, 0, 4, 1, 2]
        self.assertEqual([apply_function(table, 0, k) for k in range(4)], [0, 3, 4, 1])
        self.assertEqual(apply_function(table, 5, 0), 5)
        # Use a six-symbol dataset so the exact example also round-trips through tokens.
        options = {**self.config(), 'n_symbols': 6, 'train_size': 18, 'validation_size': 18,
                   'test_size': 18, 'max_applications': 5}
        dataset = make_dataset(options, 'train')
        example = dataset.serialize(table, 0, 3, random.Random(0))
        self.assertEqual(dataset.decode(example['tokens']), (table, 0, 3))
        self.assertEqual(example['label'], 1)

    def test_raw_labels_strata_and_table_split_isolation(self):
        identities = []
        for split in ('train', 'validation', 'test'):
            dataset = make_dataset(self.config(), split)
            counts, tables = Counter(), set()
            for item in dataset:
                table, start, count = dataset.decode(item['tokens'])
                answer, visited = start, [start]
                for _ in range(count):
                    answer = table[answer]
                    visited.append(answer)
                self.assertEqual(answer, item['label'])
                self.assertEqual(len(set(visited)), len(visited))
                self.assertEqual(sorted(table), list(range(8)))
                self.assertEqual(apply_function(table, start, 8), start)
                counts[(count, answer)] += 1
                tables.add(tuple(table))
                self.assertEqual(item['tokens'][-1], dataset.ANSWER)
                self.assertTrue((item['tokens'] < dataset.vocab_size).all())
            self.assertEqual(len(counts), 24)
            self.assertEqual(len(set(counts.values())), 1)
            identities.append(tables)
        for i, ids in enumerate(identities):
            for other in identities[:i]:
                self.assertTrue(ids.isdisjoint(other))

    def test_reproducibility_order_invariance_and_augmentation(self):
        options = {**self.config(), 'orderings': 2, 'training_augmentation': True}
        first, second = make_dataset(options, 'train'), make_dataset(options, 'train')
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a['tokens'], b['tokens']))
            self.assertEqual(a['metadata'], b['metadata'])
        self.assertEqual(len(first), options['train_size'] * 2)
        orders = set()
        for nonce in range(12):
            item = first.sample_training(0, nonce)
            table, start, count = first.decode(item['tokens'])
            self.assertEqual(item['metadata']['problem_id'], first[0]['metadata']['problem_id'])
            self.assertEqual(apply_function(table, start, count), first[0]['label'])
            self.assertTrue(torch.equal(item['tokens'], first.sample_training(0, nonce)['tokens']))
            orders.add(tuple(item['tokens'].tolist()))
        self.assertGreater(len(orders), 1)
        with self.assertRaisesRegex(ValueError, 'only available for training'):
            make_dataset(options, 'validation').sample_training(0, 0)

    def test_other_families_and_explicit_count_token(self):
        for family in ('permutation', 'random_function'):
            options = {**self.config(), 'family': family, 'applications': [0, 1, 2]}
            dataset = make_dataset(options, 'train')
            for item in dataset:
                table, start, count = dataset.decode(item['tokens'])
                self.assertEqual(apply_function(table, start, count), item['label'])
                self.assertEqual(item['tokens'][-2], dataset.count_offset + count)

    def test_invalid_configs_and_solver_inputs(self):
        for overrides in (dict(sequence_length=10), dict(applications=[8], max_applications=8),
                          dict(applications=[1, 1]), dict(train_size=95), dict(n_symbols=1)):
            with self.assertRaises(ValueError):
                make_dataset({**self.config(), **overrides}, 'train')
        for table, start, count in [([1, 2], 0, 1), ([1, 0], 2, 1), ([1, 0], 0, -1)]:
            with self.assertRaises(ValueError):
                apply_function(table, start, count)

    def test_audits_and_end_to_end_comparison(self):
        base = load_config('configs/function_application.yaml')
        base['data'] = {**self.config(), 'training_augmentation': True}
        base['model'].update(d_model=16, n_heads=2, d_ff=32)
        base['training'].update(device='cpu', compile_mode=None, steps=2, batch_size=8,
                                eval_every=1, checkpoint_every=1, cpu_threads=1)
        self.assertTrue(audit_data(base['data'])['raw_labels_verified'])
        self.assertEqual(len(plan_trials(base)), 2)
        audit_initialization(base, plan_trials(base))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'study'
            rows = run(base, output)
            self.assertEqual(len(rows), 2)
            self.assertTrue((output / 'REPORT.md').exists())
            resumed = run(base, output, resume=True)
            self.assertEqual(rows, resumed)

    def test_regularized_plan_and_training(self):
        base = load_config('configs/function_application_regularized_30000.yaml')
        plan = plan_trials(base)
        self.assertEqual(len(plan), 3)
        self.assertEqual([p['config']['training']['steps'] for p in plan], [30000] * 3)
        self.assertNotIn('regularizer', plan[0]['config']['training'])
        self.assertNotIn('regularizer', plan[1]['config']['training'])
        self.assertEqual(plan[2]['config']['training']['regularizer']['type'], 'per_example_sigreg')
        self.assertEqual(plan[2]['config']['training']['regularizer']['weight'], .03)
        base['data'] = {**self.config(), 'training_augmentation': True}
        base['model'].update(d_model=16, n_heads=2, d_ff=32)
        base['training'].update(device='cpu', compile_mode=None, steps=2, batch_size=8,
                                eval_every=1, checkpoint_every=1, cpu_threads=1)
        base['study']['staircase_regularizer']['num_projections'] = 8
        audit_initialization(base, plan_trials(base))
        with tempfile.TemporaryDirectory() as directory:
            rows = run(base, Path(directory) / 'regularized')
            self.assertEqual([r['variant'] for r in rows], ['normal', 'staircase', 'staircase_sigreg'])

    def test_width_sweep_plan_and_initialization(self):
        base = load_config('configs/function_application_width_sweep.yaml')
        plan = plan_trials(base)
        self.assertEqual(len(plan), 18)
        self.assertEqual(len({p['id'] for p in plan}), 18)
        self.assertEqual(sum(p['config']['training']['steps'] for p in plan), 540000)
        self.assertEqual({(p['width'], p['config']['model']['d_ff']) for p in plan},
                         {(16, 64), (32, 128), (64, 256)})
        for p in plan:
            self.assertEqual(p['config']['model']['n_heads'], 4)
            self.assertEqual('regularizer' in p['config']['training'], p['variant'] == 'staircase_sigreg')
        base['data'] = self.config()
        audit = audit_initialization(base, plan_trials(base))
        self.assertEqual(len(audit), 9)
        for pair in audit.values():
            self.assertEqual(pair['normal'], pair['staircase_sigreg'])
        base['study']['widths'] = [15]
        with self.assertRaisesRegex(ValueError, 'Width must support'):
            plan_trials(base)

    def test_width_sweep_end_to_end_summary_and_resume(self):
        base = load_config('configs/function_application_width_sweep.yaml')
        base['study'].update(widths=[16, 32], seeds=[0, 1])
        base['study']['staircase_regularizer']['num_projections'] = 8
        base['data'] = {**self.config(), 'train_size': 24, 'validation_size': 24, 'test_size': 24}
        base['training'].update(device='cpu', compile_mode=None, steps=1, batch_size=4,
                                eval_every=1, checkpoint_every=1, cpu_threads=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'sweep'
            with patch('src.analysis.function_application_sweep.plot'):
                rows = run(base, output)
                self.assertEqual(len(rows), 8)
                self.assertEqual(rows, run(base, output, resume=True))
            summary = json.loads((output / 'comparison.json').read_text())['summary']
            self.assertEqual(len(summary), 4)
            self.assertTrue(all(g['completed_seeds'] == 2 for g in summary))
            self.assertTrue(all(g['metrics']['overall']['sd'] is not None for g in summary))
            self.assertTrue(json.loads((output / 'integrity_audit.json').read_text())['paired_sampler_states_equal'])
            self.assertEqual(json.loads((output / 'status.json').read_text())['state'], 'complete')


if __name__ == '__main__':
    unittest.main()
