import unittest

import torch
from torch.nn import functional as F

from src.models import DenseLanguageModel, ModelConfig
from src.training.sigreg import PerExampleSIGReg
from src.training.tiny_shakespeare import make_model, evaluate
from tests import test_tiny_shakespeare as legacy_tests


class DenseLanguageModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.options = dict(d_model=16, n_heads=2, d_ff=32, n_layers=4,
                            position='rope', readout_init='last_slot', dropout=0.)

    def test_counts_targets_and_final_prediction(self):
        x = torch.arange(1, 129)[None]
        final_target = torch.tensor([128])  # Class ID for input character ID 129.
        for variant, expected in [('regular', 128), ('staircase', 125)]:
            model = make_model(self.options, variant, 140, 0, 'dense').eval()
            dense = model.dense_forward(x)
            self.assertEqual(dense.logits.shape, (1, expected, 140))
            self.assertTrue(torch.equal(dense.logits[:, -1], model(x)))
            targets = dense.targets(x, final_target)
            self.assertTrue(torch.equal(targets, torch.arange(129 - expected, 129)[None]))
            manual = F.cross_entropy(dense.logits.float().flatten(0, 1), targets.flatten())
            self.assertTrue(torch.equal(dense.loss(x, final_target), manual))

    def test_future_perturbations_and_gradients_cannot_reach_earlier_predictions(self):
        settings = [dict(variant='regular'), dict(variant='staircase'),
                    dict(variant='staircase', shift_size=2, shift_start_layer=1),
                    dict(variant='staircase', shift_start_layer=2, shift_init='learned')]
        for setting in settings:
            variant = setting['variant']
            options = {**self.options, **{k: v for k, v in setting.items() if k != 'variant'}}
            model = make_model(options, variant, 32, 0, 'dense').eval()
            x = torch.arange(1, 13)[None]
            dense = model.dense_forward(x)
            for index, position in enumerate(dense.positions[:-1].tolist()):
                changed = x.clone()
                changed[:, position + 1:] += 16  # Includes the predicted token itself.
                actual = model.dense_forward(changed).logits[:, index]
                self.assertTrue(torch.equal(dense.logits[:, index], actual), (setting, position))
                gradient = torch.autograd.grad(dense.logits[0, index, 0],
                                                model.transformer.embedding.weight,
                                                retain_graph=True)[0]
                self.assertEqual(gradient[x[0, position + 1:]].count_nonzero().item(), 0,
                                 (setting, position))
                self.assertGreater(gradient[x[0, position]].abs().sum().item(), 0)

    def test_both_heads_and_backbone_receive_prediction_gradients(self):
        model = make_model(self.options, 'staircase_sigreg', 16, 0, 'dense')
        x = torch.arange(1, 13)[None]
        dense = model.dense_forward(x)
        penalty = PerExampleSIGReg(num_projections=8)(dense.slots)
        reg_head_gradients = torch.autograd.grad(penalty,
                                                (model.earlier_head.weight, model.classifier.weight),
                                                allow_unused=True, retain_graph=True)
        self.assertEqual(reg_head_gradients, (None, None))
        (dense.loss(x, torch.tensor([12])) + .03 * penalty).backward()
        for parameter in (model.earlier_head.weight, model.classifier.weight,
                          model.transformer.blocks[0].qkv.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_initialization_and_rng_match_regular_head(self):
        regular = make_model(self.options, 'regular', 16, 7, 'dense')
        rng = torch.get_rng_state()
        shifted = make_model(self.options, 'staircase', 16, 7, 'dense')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in regular.transformer.state_dict().items():
            self.assertTrue(torch.equal(value, shifted.transformer.state_dict()[name]), name)
        self.assertTrue(torch.equal(regular.classifier.weight, shifted.earlier_head.weight))

    def test_invalid_dense_contexts_rejected(self):
        model = make_model(self.options, 'staircase', 16, 0, 'dense')
        with self.assertRaisesRegex(ValueError, 'exceed'):
            model.dense_forward(torch.ones(1, 3, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, 'unpadded'):
            model.dense_forward(torch.tensor([[0, 1, 2, 3, 4]]))
        with self.assertRaisesRegex(ValueError, 'linear'):
            DenseLanguageModel.from_config(ModelConfig(architecture='causal', classifier_head='mlp'), 17, 16)

    def test_dense_validation_keeps_final_context_metric(self):
        model = make_model(self.options, 'staircase', 16, 0, 'dense').eval()
        tokens, starts = torch.tensor(list(range(1, 17)) * 4), torch.arange(4)
        metrics = evaluate(model, tokens, starts, 12, 2, torch.device('cpu'))
        x = torch.stack([tokens[i:i + 12] for i in starts])
        y = tokens[starts + 12] - 1
        expected = F.cross_entropy(model(x), y).item()
        self.assertAlmostEqual(metrics['nll'], expected, places=6)
        self.assertEqual(metrics['targets_per_window'], 9)
        self.assertIn('dense_bits_per_character', metrics)

    def test_dense_resume_with_dropout_and_sigreg(self):
        legacy_tests.TinyShakespeareTests().check_resume('dense')


if __name__ == '__main__':
    unittest.main()
