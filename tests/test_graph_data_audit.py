import copy
import unittest

from src.analysis.graph_data_audit import audit_graph_data, check_example
from src.benchmarks import make_dataset


class GraphDataAuditTests(unittest.TestCase):
    def setUp(self):
        self.config = {'data': {
            'task': 'graph', 'family': 'random', 'n_vertices': 16, 'n_edges': 24,
            'hops': [1], 'sequence_length': 26, 'edge_tokens': True,
            'training_augmentation': True,
            'train_size': 16, 'validation_size': 8, 'test_size': 8,
        }}

    def test_random_graph_audit_and_augmentation(self):
        report = audit_graph_data(self.config, augmentation_pairs=8)
        self.assertTrue(report['graph_splits_disjoint'])
        self.assertEqual(report['augmentation_samples_checked'], 16)
        self.assertEqual(report['splits']['test']['counts'],
                         {'hops=1,label=0': 4, 'hops=1,label=1': 4})

    def test_rejects_wrong_label_and_query_encoding(self):
        dataset = make_dataset(self.config['data'], 'train')
        example = copy.deepcopy(dataset[0])
        example['label'] = 1 - example['label']
        with self.assertRaises(AssertionError):
            check_example(dataset, example)
        example = copy.deepcopy(dataset[0])
        example['tokens'][-1] = 0
        with self.assertRaises(AssertionError):
            check_example(dataset, example)

    def test_attempt_cap_does_not_change_accepted_examples(self):
        options = self.config['data']
        original = make_dataset(options, 'train')
        increased = make_dataset(dict(options, max_generation_attempts=50000000), 'train')
        for first, second in zip(original, increased):
            self.assertEqual(first['tokens'].tolist(), second['tokens'].tolist())
            self.assertEqual(first['metadata'], second['metadata'])
            self.assertEqual(first['label'], second['label'])
        with self.assertRaisesRegex(ValueError, 'after 1 attempts'):
            make_dataset(dict(options, max_generation_attempts=1), 'train')


if __name__ == '__main__':
    unittest.main()
