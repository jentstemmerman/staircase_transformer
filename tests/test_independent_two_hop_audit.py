from pathlib import Path
import tempfile
import unittest

import torch

from src.analysis.independent_two_hop_audit import run, solve
from src.training.trainer import load_config


class IndependentTwoHopAuditTests(unittest.TestCase):
    def test_raw_query_and_graph_determine_distance_without_metadata(self):
        # 0 -> 1 -> 2 -> 3, with no graph/query metadata passed to the solver.
        edges = [3, 8, 13]  # IDs 2 + source*4 + destination.
        positive = solve(torch.tensor(edges + [1, 4]), 4, 3)  # query 0 -> 2
        negative = solve(torch.tensor(edges + [1, 5]), 4, 3)  # query 0 -> 3
        self.assertEqual((positive['prediction'], positive['distance']), (1, 2))
        self.assertEqual((negative['prediction'], negative['distance']), (0, 3))
        permuted = solve(torch.tensor(list(reversed(edges)) + [1, 4]), 4, 3)
        self.assertEqual(positive['key'], permuted['key'])
        self.assertEqual(positive['witnesses'], [1])
        direct = solve(torch.tensor([3, 8, 4, 1, 4]), 4, 3)
        self.assertEqual((direct['prediction'], direct['distance']), (0, 1))

    def test_malformed_tokens_rejected(self):
        for values in ([3, 8, 13, 0, 4], [3, 3, 13, 1, 4], [3, 8, 13, 1, 99]):
            with self.assertRaises(ValueError):
                solve(torch.tensor(values), 4, 3)

    def test_small_full_audit(self):
        base = load_config('configs/graph_exact_distance_two_hop_more_data_327680.yaml')
        base['data'].update(train_size=32, validation_size=8, test_size=8)
        base['training'].update(steps=3, batch_size=8)
        with tempfile.TemporaryDirectory() as temp:
            result = run(base, Path(temp) / 'audit', augmentation_stride=1)
        self.assertTrue(result['passed'])
        self.assertEqual(result['counts']['checked'], 64)
        self.assertEqual(result['augmentation_samples'], 24)


if __name__ == '__main__':
    unittest.main()
