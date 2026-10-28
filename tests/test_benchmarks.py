from collections import Counter, defaultdict
from dataclasses import replace
import unittest

import torch

from src.benchmarks import make_dataset
from src.benchmarks.graph_reachability import GraphConfig, GraphReachability, distances
from src.benchmarks.tasks import carry_profile, implied_parity


class BenchmarkTests(unittest.TestCase):
    def config(self):
        return GraphConfig(train_size=48, validation_size=24, test_size=24,
                           n_vertices=12, n_edges=12, hops=(1, 2, 4), sequence_length=32)

    def test_graph_labels_exact_hops_balance_and_degree_matching(self):
        c = self.config()
        dataset = GraphReachability(c)
        paired = defaultdict(list)
        self.assertEqual(Counter(x['label'] for x in dataset), {0: 24, 1: 24})
        for item in dataset:
            tokens = [x for x in item['tokens'].tolist() if x]
            flat = tokens[:-3]
            edges = [(a - 2, b - 2) for a, b in zip(flat[::2], flat[1::2])]
            source, target = tokens[-2] - 2, tokens[-1] - 2
            dist = distances(c.n_vertices, edges, source)
            self.assertEqual(int(target in dist), item['label'])
            if item['label']:
                self.assertEqual(dist[target], item['metadata']['hops'])
            self.assertEqual(len(set(edges)), c.n_edges)
            degrees = (sum(a == source for a, b in edges), sum(b == source for a, b in edges),
                       sum(a == target for a, b in edges), sum(b == target for a, b in edges))
            paired[item['metadata']['graph_id']].append(degrees)
        for pair in paired.values():
            self.assertEqual(pair[0], pair[1])

    def test_reproducibility_and_held_out_graphs(self):
        c = self.config()
        first, second = GraphReachability(c), GraphReachability(c)
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a['tokens'], b['tokens']))
            self.assertEqual(a['metadata'], b['metadata'])
        ids = [{x['metadata']['graph_id'] for x in GraphReachability(c, s)}
               for s in ('train', 'validation', 'test')]
        for i in range(3):
            for j in range(i):
                self.assertFalse(ids[i] & ids[j])

    def test_edge_order_changes_without_changing_problem(self):
        c = self.config()
        first = GraphReachability(replace(c, order='path_first', orderings=3))
        last = GraphReachability(replace(c, order='path_last', orderings=3))
        for a, b in zip(first, last):
            self.assertEqual(a['metadata']['graph_id'], b['metadata']['graph_id'])
            self.assertEqual(a['label'], b['label'])
            self.assertTrue(torch.equal(a['tokens'][-3:], b['tokens'][-3:]))

    def test_dense_graph_degree_matching(self):
        dataset = GraphReachability(replace(self.config(), n_edges=20, hops=(1, 2), sequence_length=48))
        grouped = defaultdict(list)
        for item in dataset:
            flat = [x for x in item['tokens'].tolist() if x][:-3]
            target = item['metadata']['target'] + 2
            grouped[item['metadata']['graph_id']].append((flat[::2].count(target), flat[1::2].count(target)))
        for pair in grouped.values():
            self.assertEqual(pair[0], pair[1])

    def test_general_random_graphs_exact_labels_and_matched_degrees(self):
        c = replace(self.config(), family='random', n_vertices=13, n_edges=15,
                    hops=(1, 2, 3), sequence_length=40)
        dataset = GraphReachability(c)
        degrees = defaultdict(list)
        for item in dataset:
            flat = [x for x in item['tokens'].tolist() if x][:-3]
            edges = [(a - 2, b - 2) for a, b in zip(flat[::2], flat[1::2])]
            meta = item['metadata']
            reachable = distances(c.n_vertices, edges, meta['source'])
            self.assertEqual(item['label'], int(meta['target'] in reachable))
            if item['label']:
                self.assertEqual(reachable[meta['target']], meta['hops'])
            degrees[meta['graph_id']].append((sum(a == meta['target'] for a, b in edges),
                                              sum(b == meta['target'] for a, b in edges)))
        for pair in degrees.values():
            self.assertEqual(pair[0], pair[1])

    def test_exact_constraint_solver(self):
        self.assertEqual(implied_parity(4, [(0, 1, 1), (1, 2, 0), (2, 3, 1)], 0, 3), 0)
        self.assertIsNone(implied_parity(4, [(0, 1, 1)], 0, 3))
        with self.assertRaises(ValueError):
            implied_parity(3, [(0, 1, 0), (1, 2, 0), (2, 0, 1)], 0, 2)

    def test_training_augmentation_keeps_labels_graphs_degrees_and_hops(self):
        for family in ('paired_components', 'random'):
            c = replace(self.config(), training_augmentation=True, family=family)
            dataset = GraphReachability(c)
            variants = set()
            for nonce in range(100):
                index = nonce % len(dataset)
                item = dataset.sample_training(index, nonce)
                repeat = dataset.sample_training(index, nonce)
                self.assertTrue(torch.equal(item['tokens'], repeat['tokens']))
                self.assertEqual(item['metadata']['graph_id'], dataset[index]['metadata']['graph_id'])
                self.assertEqual(item['label'], dataset[index]['label'])
                flat = [v for v in item['tokens'].tolist() if v][:-3]
                edges = [(a - 2, b - 2) for a, b in zip(flat[::2], flat[1::2])]
                from src.benchmarks.graph_reachability import graph_id, split_for
                self.assertEqual(split_for(graph_id(edges)), 'train')
                distance = distances(c.n_vertices, edges, item['metadata']['source'])
                target = item['metadata']['target']
                self.assertEqual(item['label'], int(target in distance))
                if item['label']:
                    self.assertEqual(distance[target], item['metadata']['hops'])
                # Same nonce on paired opposite labels yields the same source
                # and degree-matched targets, even for irregular random graphs.
                partner = next(i for i, x in enumerate(dataset)
                               if x['metadata']['graph_id'] == item['metadata']['graph_id']
                               and x['label'] != item['label'])
                paired = dataset.sample_training(partner, nonce)
                self.assertEqual(paired['metadata']['source'], item['metadata']['source'])
                other = paired['metadata']['target']
                self.assertEqual((sum(a == target for a, b in edges), sum(b == target for a, b in edges)),
                                 (sum(a == other for a, b in edges), sum(b == other for a, b in edges)))
                variants.add(tuple(dataset.sample_training(0, nonce)['tokens'].tolist()))
            self.assertGreater(len(variants), 50)
            validation = GraphReachability(c, 'validation')
            with self.assertRaises(ValueError):
                validation.sample_training(0, 0)

    def test_edge_markers_preserve_graph_problems_and_augmented_labels(self):
        config = self.config()
        plain = GraphReachability(config)
        marked = GraphReachability(replace(config, edge_markers=True, sequence_length=48,
                                          training_augmentation=True))
        for index, (a, b) in enumerate(zip(plain, marked)):
            self.assertEqual(a['metadata']['graph_id'], b['metadata']['graph_id'])
            self.assertEqual(a['label'], b['label'])
            self.assertEqual(plain.decode_edges(a['tokens']), marked.decode_edges(b['tokens']))
            self.assertEqual((b['tokens'] == 2).sum().item(), config.n_edges)
            augmented = marked.sample_training(index, index)
            edges = marked.decode_edges(augmented['tokens'])
            self.assertEqual(edges, marked.decode_edges(b['tokens']))
            reachable = distances(config.n_vertices, edges, augmented['metadata']['source'])
            self.assertEqual(augmented['label'], int(augmented['metadata']['target'] in reachable))

    def test_typed_vertices_keep_semantics_and_share_node_factors(self):
        for markers in (False, True):
            config = replace(self.config(), typed_vertices=True, edge_markers=markers,
                             sequence_length=48, training_augmentation=True)
            dataset = GraphReachability(config)
            offset = dataset.vertex_offset
            for node in range(config.n_vertices):
                self.assertEqual(dataset.token_factors[node + offset], (node + offset, 1))
                self.assertEqual(dataset.token_factors[node + offset + config.n_vertices], (node + offset, 2))
            for index in range(len(dataset)):
                item = dataset.sample_training(index, index)
                edges = dataset.decode_edges(item['tokens'])
                reachable = distances(config.n_vertices, edges, item['metadata']['source'])
                self.assertEqual(item['label'], int(item['metadata']['target'] in reachable))
                self.assertLess(item['tokens'].max(), dataset.vocab_size)

    def test_edge_tuple_tokens_preserve_problems_and_exact_one_hop_labels(self):
        config = replace(self.config(), hops=(1,), training_augmentation=True)
        plain = GraphReachability(config)
        tuples = GraphReachability(replace(config, edge_tokens=True))
        for index, (a, b) in enumerate(zip(plain, tuples)):
            self.assertEqual(a['metadata']['graph_id'], b['metadata']['graph_id'])
            self.assertEqual(plain.decode_edges(a['tokens']), tuples.decode_edges(b['tokens']))
            item = tuples.sample_training(index, index)
            tokens = item['tokens'][item['tokens'].ne(0)].tolist()
            self.assertEqual(int(tokens[-1] in tokens[:-2]), item['label'])
            source, target = item['metadata']['source'], item['metadata']['target']
            self.assertEqual(tuples.token_factors[tokens[-1]], (source + 2, target + 1))
            self.assertEqual(tuples.decode_edges(item['tokens']), tuples.decode_edges(b['tokens']))

    def test_query_tag_is_label_independent_and_shares_endpoint_factors(self):
        config = replace(self.config(), hops=(1,), edge_tokens=True, query_tag=True,
                         training_augmentation=True)
        data = GraphReachability(config)
        for index in range(len(data)):
            item = data.sample_training(index, index)
            tokens = item['tokens'][item['tokens'].ne(0)].tolist()
            query = tokens[-1]
            self.assertEqual(data.token_factors[query][2], 2)
            self.assertTrue(all(data.token_factors[v][2] == 1 for v in tokens[:-2]))
            edge_id = query - config.n_vertices ** 2
            self.assertEqual(data.token_factors[query][:2], data.token_factors[edge_id][:2])
            self.assertEqual(int(edge_id in tokens[:-2]), item['label'])

    def test_carries_match_integer_addition(self):
        self.assertEqual(carry_profile([9] * 6, [1, 0, 0, 0, 0, 0]), ([1] * 6, 6))
        for a in range(100):
            for b in range(0, 100, 7):
                carries, _ = carry_profile([a % 10, a // 10], [b % 10, b // 10])
                self.assertEqual(carries[0], int(a % 10 + b % 10 >= 10))
                self.assertEqual(carries[1], int(a + b >= 100))

    def test_other_tasks_labels_and_class_balance(self):
        for task in ('constraints', 'arithmetic', 'recall'):
            config = {'task': task, 'train_size': 32, 'validation_size': 16, 'test_size': 16,
                      'sequence_length': 64, 'n_values': 4, 'n_pairs': 8}
            dataset = make_dataset(config, 'train')
            self.assertEqual(set(Counter(x['label'] for x in dataset).values()), {len(dataset) // dataset.num_classes})
            for item in dataset:
                tokens = [x for x in item['tokens'].tolist() if x]
                if task == 'constraints':
                    flat = tokens[:-4]
                    constraints = [(a - 4, b - 4, p - 2) for a, b, p in zip(flat[::3], flat[1::3], flat[2::3])]
                    truth = implied_parity(32, constraints, tokens[-3] - 4, tokens[-2] - 4)
                    answer = int(truth == tokens[-1] - 2)
                elif task == 'arithmetic':
                    a = [x - 4 for x in tokens[:8]]
                    b = [x - 4 for x in tokens[9:17]]
                    answer = carry_profile(a, b)[0][tokens[-1] - 14]
                else:
                    key = tokens[-1]
                    mapping = dict(zip(tokens[:-2:2], tokens[1:-2:2]))
                    answer = mapping[key] - 34
                self.assertEqual(answer, item['label'])

    def test_invalid_graph_config_fails(self):
        for overrides in ({'n_vertices': 5}, {'n_edges': 7}, {'hops': (12,)}, {'sequence_length': 2}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                GraphReachability(replace(self.config(), **overrides))


if __name__ == '__main__':
    unittest.main()
