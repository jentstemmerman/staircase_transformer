import unittest

import torch

from src.analysis.slot_information import analyze_features, feature_statistics


class SlotInformationTests(unittest.TestCase):
    def test_ablations_distinguish_used_from_unused_slot_and_exact_decomposition(self):
        features = torch.tensor([[[-2., 1.], [1., 2.]], [[-1., 2.], [3., 1.]],
                                 [[1., 1.], [-2., 3.]], [[2., 2.], [2., -1.]]])
        labels = torch.tensor([0, 0, 1, 1])
        weights = torch.tensor([[0., 0., 0., 0.], [1., 0., 0., 0.]])
        result = analyze_features(features, labels, weights, torch.zeros(2), shuffle_repeats=2)
        self.assertEqual(result['baseline']['accuracy'], 1)
        self.assertEqual(result['fp32_decomposition_vs_runtime_logits_max_abs'], 0)
        self.assertEqual(result['head_weight_l2_per_slot'], [1, 0])
        self.assertEqual(result['ablations']['drop_1']['accuracy'], .5)
        self.assertEqual(result['ablations']['drop_2']['accuracy'], 1)
        self.assertEqual(result['ablations']['drop_2']['prediction_change_rate'], 0)
        self.assertEqual(result['ablations']['only_1']['accuracy'], 1)
        self.assertEqual(result['ablations']['only_2']['accuracy'], .5)
        self.assertIsNone(result['binary_decision']['slot_margin_correlation'][1][1])

    def test_identical_vectors_are_detected_even_when_classifier_weights_differ(self):
        torch.manual_seed(1)
        features = torch.randn(8, 1, 4).expand(-1, 3, -1)
        stats = feature_statistics(features)
        torch.testing.assert_close(torch.tensor(stats['mean_feature_cosine']), torch.ones(3, 3))
        torch.testing.assert_close(torch.tensor(stats['dataset_centered_feature_cosine']), torch.ones(3, 3))
        self.assertEqual(torch.tensor(stats['feature_pair_rms_difference']).abs().max(), 0)


if __name__ == '__main__':
    unittest.main()
