from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from src.analysis.generalization import (diagnose_checkpoint, input_digest,
                                         make_diagnostic_sets, query_key, replay_observations)
from src.benchmarks.graph_reachability import GraphConfig, GraphReachability, distances
from src.training.trainer import load_config, train


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def datasets(self, **options):
        config = GraphConfig(train_size=48, validation_size=24, test_size=24,
                             n_vertices=12, n_edges=12, hops=(1, 2, 4), sequence_length=64)
        config = replace(config, **options)
        return GraphReachability(config), GraphReachability(config, 'test')

    def check_sets(self, training, heldout, observations, sets, audit):
        seen_queries = {query_key(x) for x in observations}
        seen_inputs = {input_digest(x): x for x in observations}
        actual_training_graphs = {x['metadata']['graph_id'] for x in training}
        self.assertTrue(sets['seen_training'])
        self.assertEqual(audit['new_query_overlap_with_all_observed_queries'], 0)
        self.assertEqual(audit['unseen_graph_overlap_with_configured_training_graphs'], 0)
        profiles = []
        for name, examples in sets.items():
            if not examples:
                continue
            counts = Counter(x['label'] for x in examples)
            self.assertEqual(counts[0], counts[1])
            profiles.append(Counter((x['metadata']['hops'], x['label']) for x in examples))
            for example in examples:
                meta = example['metadata']
                dataset = heldout if name == 'unseen_graphs' else training
                edges = dataset.decode_edges(example['tokens'])
                reachable = distances(dataset.config.n_vertices, edges, meta['source'])
                self.assertEqual(example['label'], int(meta['target'] in reachable))
                if example['label']:
                    self.assertEqual(reachable[meta['target']], meta['hops'])
                if name == 'seen_training':
                    self.assertIn(input_digest(example), seen_inputs)
                elif name == 'new_queries':
                    self.assertNotIn(query_key(example), seen_queries)
                    anchor = seen_inputs[meta['anchor_input_digest']]
                    width = 1 if training.config.edge_tokens else 2
                    torch.testing.assert_close(example['tokens'][:-width], anchor['tokens'][:-width])
                    self.assertNotIn('exposure_step', meta)
                else:
                    self.assertNotIn(meta['graph_id'], actual_training_graphs)
        self.assertTrue(all(profile == profiles[0] for profile in profiles))
        if sets['new_queries']:
            self.assertTrue(audit['seen_and_new_graphs_identical'])
            self.assertEqual({x['metadata']['graph_id'] for x in sets['new_queries']},
                             {x['metadata']['graph_id'] for x in sets['seen_training']})

    def test_three_sets_preserve_semantics_order_and_novelty_all_encodings(self):
        for options in ({}, {'edge_markers': True}, {'typed_vertices': True},
                        {'edge_tokens': True}, {'edge_tokens': True, 'query_tag': True}):
            with self.subTest(options=options):
                training, heldout = self.datasets(**options)
                observations = list(training)
                sets, audit = make_diagnostic_sets(training, heldout, observations, max_examples=16)
                self.check_sets(training, heldout, observations, sets, audit)
                self.assertEqual({len(x) for x in sets.values()}, {16})
                again, repeated = make_diagnostic_sets(training, heldout, observations, max_examples=16)
                self.assertEqual(audit, repeated)
                for name in sets:
                    self.assertEqual([input_digest(x) for x in sets[name]],
                                     [input_digest(x) for x in again[name]])

    def test_augmented_exposures_excluded_even_in_other_edge_orderings(self):
        training, heldout = self.datasets(training_augmentation=True)
        observations = [training.sample_training(i % len(training), i * 17) for i in range(600)]
        sets, audit = make_diagnostic_sets(training, heldout, observations, max_examples=16)
        self.check_sets(training, heldout, observations, sets, audit)
        self.assertTrue(sets['new_queries'])
        self.assertEqual(audit['processed_training_examples'], 600)

    def test_exhausted_queries_are_unavailable_not_reused(self):
        training, heldout = self.datasets(hops=(1,))
        first = training[0]
        edges = training.decode_edges(first['tokens'], sort=False)
        observations = []
        for source in range(training.config.n_vertices):
            reachable = distances(training.config.n_vertices, edges, source)
            for target in range(training.config.n_vertices):
                if target in reachable and reachable[target] != 1:
                    continue
                label = int(target in reachable)
                observations.append({'tokens': torch.tensor(training.encode(edges, source, target)),
                                     'label': label, 'metadata': dict(first['metadata'], source=source,
                                      target=target, hops=1, actual_hops=1 if label else -1)})
        sets, audit = make_diagnostic_sets(training, heldout, observations, max_examples=16)
        self.check_sets(training, heldout, observations, sets, audit)
        self.assertEqual(sets['new_queries'], [])
        self.assertEqual(audit['new_query_status'], 'unavailable_no_matched_balanced_unseen_query_pairs')
        self.assertEqual(len(sets['seen_training']), 2)
        self.assertEqual(len(sets['unseen_graphs']), 2)

    def test_degree_strata_match_between_sets_on_irregular_graphs(self):
        training, heldout = self.datasets(family='random', n_vertices=13, n_edges=15, hops=(1, 2))
        sets, audit = make_diagnostic_sets(training, heldout, list(training), max_examples=16)
        self.check_sets(training, heldout, list(training), sets, audit)
        profiles = []
        for examples in sets.values():
            profile = Counter()
            for item in examples:
                meta = item['metadata']
                edges = training.decode_edges(item['tokens'])
                source, target = meta['source'], meta['target']
                profile[(meta['hops'], item['label'], sum(b == source for a, b in edges),
                         sum(a == source for a, b in edges), sum(b == target for a, b in edges),
                         sum(a == target for a, b in edges))] += 1
            profiles.append(profile)
        self.assertTrue(all(profile == profiles[0] for profile in profiles))

    def test_replay_checks_saved_sampler_state_and_checkpoint_step(self):
        training, _ = self.datasets()
        generator = torch.Generator().manual_seed(7 + 1234567)
        for _ in range(3):
            torch.randint(len(training), (8,), generator=generator)
        checkpoint = {'config': {'training': {'seed': 7, 'batch_size': 8}},
                      'state': {'step': 3}, 'sampler_rng': generator.get_state()}
        examples = list(replay_observations(checkpoint, training))
        self.assertEqual(len(examples), 24)
        self.assertEqual(examples[-1]['metadata']['exposure_step'], 3)
        checkpoint['sampler_rng'] = torch.Generator().manual_seed(999).get_state()
        with self.assertRaisesRegex(ValueError, 'Sampler replay'):
            list(replay_observations(checkpoint, training))

    def test_frozen_checkpoint_end_to_end_and_fingerprint_guard(self):
        config = load_config('configs/smoke.yaml')
        config['data'].update(train_size=32, validation_size=16, test_size=16)
        config['training'].update(steps=4, eval_every=2, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / 'run'
            train(config, run)
            checkpoint = run / 'last.pt'
            before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            result = diagnose_checkpoint(checkpoint, Path(root) / 'diagnostic', max_examples=16)
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), before)
            self.assertEqual(result['checkpoint_step'], 4)
            self.assertTrue(result['audit']['sampler_rng_verified'])
            self.assertTrue(result['audit']['training_fingerprint_verified'])
            for entry in result['sets'].values():
                self.assertEqual(entry['status'], 'ok')
                self.assertEqual(entry['count'], 16)
                self.assertEqual(entry['class_counts'], {'0': 8, '1': 8})
            self.assertEqual(len(list((Path(root) / 'diagnostic').rglob('accuracy.png'))), 1)
            self.assertEqual(len(list((Path(root) / 'diagnostic').rglob('*_predictions.json'))), 3)
            self.assertEqual(len(list((Path(root) / 'diagnostic').rglob('summary.csv'))), 1)
            payload = torch.load(checkpoint, weights_only=False)
            payload['fingerprints']['train'] = 'incorrect'
            wrong = Path(root) / 'wrong.pt'
            torch.save(payload, wrong)
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                diagnose_checkpoint(wrong, Path(root) / 'invalid')
            self.assertFalse((Path(root) / 'invalid').exists())

    def test_invalid_limits_fail_before_replay(self):
        training, heldout = self.datasets()
        for size in (0, 1, 3, -2):
            with self.subTest(size=size), self.assertRaises(ValueError):
                make_diagnostic_sets(training, heldout, [], max_examples=size)


if __name__ == '__main__':
    unittest.main()
