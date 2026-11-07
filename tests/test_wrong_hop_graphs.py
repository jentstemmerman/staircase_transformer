import copy
from pathlib import Path
import tempfile
import unittest

from src.analysis.graph_data_audit import audit_graph_data, check_example
from src.benchmarks import make_dataset
from src.training.trainer import load_config
from src.training.width_sweep import width_plan, run_width_sweep


class WrongHopGraphTests(unittest.TestCase):
    def options(self, hop):
        return dict(task='graph', family='random', negative_mode='reachable_wrong_hop',
                    n_vertices=12, n_edges=24, sequence_length=26, edge_tokens=True,
                    hops=[hop], train_size=64, validation_size=32, test_size=32,
                    training_augmentation=True, order='random')

    def test_fixed_and_augmented_labels_against_independent_distance_solver(self):
        for hop in (1, 2, 3):
            options = self.options(hop)
            audit = audit_graph_data({'data': options}, augmentation_pairs=64)
            self.assertTrue(audit['graph_splits_disjoint'])
            for split in ('train', 'validation', 'test'):
                self.assertEqual(audit['splits'][split]['reachability_baseline_accuracy'], .5)
                self.assertEqual(audit['splits'][split]['direct_edge_baseline_accuracy'], 1 if hop == 1 else .5)
                dataset = make_dataset(options, split)
                for example in dataset:
                    # Independent set-frontier BFS on encoded edges.
                    edges = dataset.decode_edges(example['tokens'])
                    meta = example['metadata']
                    seen, frontier = {meta['source']}, {meta['source']}
                    distance = 0
                    while meta['target'] not in seen and frontier:
                        frontier = {b for a, b in edges if a in frontier} - seen
                        seen |= frontier
                        distance += 1
                    self.assertIn(meta['target'], seen)
                    self.assertEqual(example['label'], int(distance == hop))
                    self.assertEqual(meta['actual_hops'], distance)
            dataset = make_dataset(options, 'train')
            for index in range(len(dataset)):
                for nonce in (0, 7, 1234):
                    example = dataset.sample_training(index, nonce)
                    check_example(dataset, example)
                    self.assertEqual(example['label'], dataset[index]['label'])
                    repeated = dataset.sample_training(index, nonce)
                    self.assertEqual(example['tokens'].tolist(), repeated['tokens'].tolist())
            corrupted = copy.deepcopy(dataset[0])
            corrupted['label'] = 1 - corrupted['label']
            with self.assertRaises(AssertionError):
                check_example(dataset, corrupted)

    def test_historical_default_is_unchanged(self):
        options = self.options(1)
        options.pop('negative_mode')
        implicit = make_dataset(options, 'train')
        explicit = make_dataset(dict(options, negative_mode='unreachable'), 'train')
        for a, b in zip(implicit, explicit):
            self.assertEqual(a['tokens'].tolist(), b['tokens'].tolist())
            self.assertEqual(a['metadata'], b['metadata'])
            self.assertEqual(a['label'], b['label'])

    def test_rejects_ambiguous_hop_queries_and_old_topology(self):
        for changes in ({'hops': [1, 2]}, {'family': 'paired_components'},
                        {'negative_mode': 'invalid'}):
            with self.assertRaises(ValueError):
                make_dataset(dict(self.options(1), **changes), 'train')

    def test_fair_comparison_includes_regularized_standard_control(self):
        base = load_config('configs/graph_exact_distance_harder_one_hop.yaml')
        plan = width_plan(base)
        self.assertEqual(len(plan), 18)
        for entry in plan:
            c = entry['config']
            if entry['variant'] == 'standard':
                self.assertNotIn('regularizer', c['training'])
            else:
                self.assertEqual(c['training']['regularizer']['weight'], .03)
        self.assertEqual({x['variant'] for x in plan},
                         {'standard', 'standard_sigreg', 'staircase'})

    def test_all_three_variants_train_on_wrong_distance_data(self):
        base = load_config('configs/graph_exact_distance_harder_two_hop.yaml')
        base['study'].update(widths=[16], seeds=[0])
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', steps=2, batch_size=8,
                                warmup_steps=1, eval_every=1, checkpoint_every=1,
                                compile_mode=None)
        with tempfile.TemporaryDirectory() as directory:
            result = run_width_sweep(base, Path(directory) / 'study')
            self.assertEqual(len(result['runs']), 3)
            slots = {r['variant']: r['classifier_input_features'] for r in result['runs']}
            self.assertEqual(slots, {'standard': 16, 'standard_sigreg': 16,
                                     'staircase': 96})


if __name__ == '__main__':
    unittest.main()
