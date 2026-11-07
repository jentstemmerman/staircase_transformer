import copy
from pathlib import Path
import tempfile
import unittest

from src.analysis.graph_data_audit import audit_graph_data, check_example
from src.benchmarks import make_dataset
from src.training.trainer import load_config, train


class AugmentationControlsTests(unittest.TestCase):
    def options(self):
        base = load_config('configs/graph_exact_distance_two_hop_augmentation_followup.yaml')
        base['data'].update(train_size=32, validation_size=8, test_size=8)
        return base

    def test_independent_effects_labels_and_legacy_replay(self):
        data = self.options()['data']
        legacy = make_dataset(data, 'train')
        arms = {(q, s): make_dataset(dict(data, query_resampling=q, edge_order_shuffling=s), 'train')
                for q in (False, True) for s in (False, True)}
        changed_queries = changed_orders = 0
        for index in range(len(legacy)):
            original = legacy[index]
            for nonce in (0, 7, 1234):
                examples = {key: ds.sample_training(index, nonce) for key, ds in arms.items()}
                for key, example in examples.items():
                    check_example(arms[key], example)
                    self.assertEqual(example['label'], original['label'])
                    self.assertEqual(example['metadata']['graph_id'], original['metadata']['graph_id'])
                    self.assertTrue(example['tokens'].equal(arms[key].sample_training(index, nonce)['tokens']))
                self.assertTrue(examples[False, False]['tokens'].equal(original['tokens']))
                for s in (False, True):
                    for field in ('source', 'target'):
                        self.assertEqual(examples[False, s]['metadata'][field], original['metadata'][field])
                        self.assertEqual(examples[True, s]['metadata'][field],
                                         examples[True, False]['metadata'][field])
                for q in (False, True):
                    self.assertEqual(arms[q, False].decode_edges(examples[q, False]['tokens'], sort=False),
                                     legacy.decode_edges(original['tokens'], sort=False))
                self.assertEqual(arms[False, True].decode_edges(examples[False, True]['tokens'], sort=False),
                                 arms[True, True].decode_edges(examples[True, True]['tokens'], sort=False))
                historical = legacy._sample_joint_training(index, nonce)
                self.assertTrue(legacy.sample_training(index, nonce)['tokens'].equal(historical['tokens']))
                for field in ('source', 'target'):
                    self.assertEqual(examples[True, False]['metadata'][field], historical['metadata'][field])
                changed_queries += any(examples[True, False]['metadata'][field] != original['metadata'][field]
                                       for field in ('source', 'target'))
                changed_orders += not examples[False, True]['tokens'].equal(original['tokens'])
        self.assertGreater(changed_queries, 0)
        self.assertGreater(changed_orders, 0)
        for q, s in arms:
            report = audit_graph_data({'data': dict(data, query_resampling=q, edge_order_shuffling=s)})
            self.assertTrue(report['graph_splits_disjoint'])

    def test_rejects_partial_or_ambiguous_controls(self):
        data = self.options()['data']
        for changes in (dict(query_resampling=True),
                        dict(query_resampling=1, edge_order_shuffling=False),
                        dict(query_resampling=True, edge_order_shuffling=True, training_augmentation=False),
                        dict(query_resampling=True, edge_order_shuffling=False, order='path_first')):
            with self.assertRaises(ValueError):
                make_dataset(dict(data, **changes), 'train')

    def test_controlled_query_only_exact_resume(self):
        import torch
        base = self.options()
        base['data'].update(query_resampling=True, edge_order_shuffling=False)
        base['model'].update(d_model=16, d_ff=32)
        base['training'].update(device='cpu', compile_mode=None, steps=2, batch_size=8,
                                eval_every=1, checkpoint_every=1, warmup_steps=1)
        base['training']['regularizer']['num_projections'] = 4
        with tempfile.TemporaryDirectory() as temp:
            full, resumed = Path(temp) / 'full', Path(temp) / 'resumed'
            train(copy.deepcopy(base), full)
            train(copy.deepcopy(base), resumed, stop_after=1)
            train(copy.deepcopy(base), resumed, resume=resumed / 'last.pt')
            a = torch.load(full / 'last.pt', weights_only=False)
            b = torch.load(resumed / 'last.pt', weights_only=False)
            for key in a['model']:
                self.assertTrue(torch.equal(a['model'][key], b['model'][key]))
            self.assertTrue(torch.equal(a['sampler_rng'], b['sampler_rng']))


if __name__ == '__main__':
    unittest.main()
