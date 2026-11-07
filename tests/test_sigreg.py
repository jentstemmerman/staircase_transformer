import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.training.sigreg import JointSIGReg, PerExampleSIGReg, make_regularizer
from src.training.trainer import load_config, train


class SIGRegTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_loss_matches_independent_characteristic_function_integral(self):
        features = torch.randn(5, 3, 2)
        module = JointSIGReg(num_projections=8, knots=7)
        value = module(features, torch.Generator().manual_seed(42))
        directions = torch.randn(6, 8, generator=torch.Generator().manual_seed(42)).numpy().astype(np.float64)
        directions /= np.linalg.norm(directions, axis=0, keepdims=True)
        projected = features.flatten(1).numpy() @ directions
        frequencies = np.linspace(0, 3, 7)
        characteristic = np.exp(1j * projected[..., None] * frequencies).mean(axis=0)
        gaussian = np.exp(-frequencies**2 / 2)
        integrand = np.abs(characteristic - gaussian)**2 * gaussian
        # Twice the trapezoid integral, as in the reference implementation.
        expected = 5 * ((integrand[:, 1:] + integrand[:, :-1]) * (3 / 6)).sum(axis=1).mean()
        self.assertAlmostEqual(value.item(), expected, places=5)

    def test_joint_loss_detects_copied_gaussian_slots(self):
        independent = torch.randn(2048, 3, 4)
        copied = independent[:, :1].expand_as(independent)
        module = JointSIGReg(num_projections=128)
        good = module(independent, torch.Generator().manual_seed(42))
        repeated = module(copied, torch.Generator().manual_seed(42))
        self.assertGreater(repeated.item(), good.item() * 2)

    def test_fp32_gradients_reach_every_slot_without_using_global_rng(self):
        features = torch.randn(16, 3, 4, dtype=torch.bfloat16, requires_grad=True)
        module = JointSIGReg(num_projections=16)
        before = torch.get_rng_state()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = module(features, torch.Generator().manual_seed(42))
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue((features.grad.abs().sum(dim=(0, 2)) > 0).all())
        torch.testing.assert_close(torch.get_rng_state(), before, atol=0, rtol=0)

    def test_invalid_configuration_and_input_are_rejected(self):
        for options in ({'type': 'wrong', 'weight': .1}, {'type': 'joint_sigreg'},
                        {'type': 'joint_sigreg', 'weight': -1},
                        {'type': 'joint_sigreg', 'weight': float('nan')},
                        {'type': 'joint_sigreg', 'weight': .1, 'knots': 1},
                        {'type': 'joint_sigreg', 'weight': .1, 'num_projections': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_regularizer(options)
        for shape in ((1, 3, 4), (3, 4), (4, 0, 4), (4, 3, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                JointSIGReg()(torch.zeros(shape))


class PerExampleSIGRegTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_loss_matches_independent_per_example_integral(self):
        features = torch.randn(3, 6, 4)
        module = PerExampleSIGReg(num_projections=8, knots=7)
        value = module(features, torch.Generator().manual_seed(42))
        directions = torch.randn(4, 8, generator=torch.Generator().manual_seed(42)).numpy().astype(np.float64)
        directions /= np.linalg.norm(directions, axis=0, keepdims=True)
        projected = features.numpy() @ directions
        frequencies = np.linspace(0, 3, 7)
        characteristic = np.exp(1j * projected[..., None] * frequencies).mean(axis=1)
        gaussian = np.exp(-frequencies**2 / 2)
        integrand = np.abs(characteristic - gaussian)**2 * gaussian
        expected = 6 * ((integrand[..., 1:] + integrand[..., :-1]) * (3 / 6)).sum(axis=-1).mean()
        self.assertAlmostEqual(value.item(), expected, places=5)

    def test_examples_are_independent_and_slot_order_does_not_matter(self):
        features = torch.randn(3, 6, 4)
        module = PerExampleSIGReg(num_projections=16)
        def loss(x):
            return module(x, torch.Generator().manual_seed(42))
        separate = torch.stack([loss(x[None]) for x in features]).mean()
        torch.testing.assert_close(loss(features), separate)
        torch.testing.assert_close(loss(features), loss(features[:, [3, 0, 5, 1, 4, 2]]))
        torch.testing.assert_close(loss(features), loss(features.repeat(2, 1, 1)))
        changed = features.clone().requires_grad_()
        loss(changed).backward()
        original_grad = changed.grad[0].clone()
        changed = features.clone()
        changed[1:] += 10
        changed.requires_grad_()
        loss(changed).backward()
        torch.testing.assert_close(changed.grad[0], original_grad, atol=0, rtol=0)

    def test_detects_collapse_within_examples_even_when_pooled_slots_are_gaussian(self):
        independent = torch.randn(32, 128, 4)
        collapsed = independent[:, :1].expand_as(independent)
        module = PerExampleSIGReg(num_projections=64)
        good = module(independent, torch.Generator().manual_seed(42))
        bad = module(collapsed, torch.Generator().manual_seed(42))
        self.assertGreater(bad.item(), good.item() * 5)

    def test_fp32_gradients_and_isolated_rng(self):
        features = torch.randn(1, 6, 32, dtype=torch.bfloat16, requires_grad=True)
        module = PerExampleSIGReg(num_projections=16)
        before = torch.get_rng_state()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = module(features, torch.Generator().manual_seed(42))
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue((features.grad.abs().sum(dim=2) > 0).all())
        torch.testing.assert_close(torch.get_rng_state(), before, atol=0, rtol=0)

    def test_factory_and_invalid_inputs(self):
        weight, module = make_regularizer({'type': 'per_example_sigreg', 'weight': .03})
        self.assertEqual(weight, .03)
        self.assertIsInstance(module, PerExampleSIGReg)
        for shape in ((0, 6, 4), (2, 1, 4), (2, 0, 4), (2, 6, 0), (6, 4)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                module(torch.zeros(shape))

    def test_default_matches_latest_experiment(self):
        config = load_config('configs/graph_exact_distance_per_example_sigreg.yaml')
        self.assertEqual(config['model']['n_layers'], 12)
        self.assertEqual(config['model']['shift_start_layer'], 5)
        self.assertEqual(config['model']['shift_size'], 1)
        self.assertEqual(config['model']['d_model'], 32)
        self.assertEqual(config['model']['readout'], 'concat')
        self.assertEqual(config['training']['steps'], 10000)
        self.assertEqual(config['training']['regularizer']['type'], 'per_example_sigreg')


class SIGRegTrainingTests(unittest.TestCase):
    kind = 'joint_sigreg'

    def config(self):
        config = load_config('configs/smoke.yaml')
        config['data'].update(train_size=32, validation_size=16, test_size=16)
        config['model'].update(readout='concat', dropout=0.1)
        config['training'].update(steps=4, eval_every=1, warmup_steps=1, device='cpu',
                                  cpu_threads=1, batch_size=8)
        return config

    def test_regularized_training_resume_is_exact_and_losses_are_separate(self):
        config = self.config()
        config['training']['regularizer'] = {'type': self.kind, 'weight': .01,
                                             'num_projections': 16, 'knots': 5}
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(config, full)
            train(config, partial, stop_after=2)
            train(config, partial, resume=partial / 'last.pt')
            a, b = (torch.load(path / 'last.pt', weights_only=False) for path in (full, partial))
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            for key in ('torch_rng', 'sampler_rng', 'regularizer_rng'):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            for x, y in zip(a['state']['history'], b['state']['history']):
                for key in ('train_loss', 'regularizer_loss', 'total_train_loss', 'validation_loss'):
                    self.assertEqual(x[key], y[key])
                self.assertGreater(x['regularizer_loss'], 0)
                self.assertAlmostEqual(x['total_train_loss'], x['train_loss'] + .01 * x['regularizer_loss'], places=6)

    def test_zero_weight_preserves_original_training_exactly(self):
        base = self.config()
        disabled = copy.deepcopy(base)
        disabled['training']['regularizer'] = {'type': self.kind, 'weight': 0}
        with tempfile.TemporaryDirectory() as root:
            for name, config in (('base', base), ('disabled', disabled)):
                train(config, Path(root) / name)
            a, b = (torch.load(Path(root) / name / 'last.pt', weights_only=False)
                    for name in ('base', 'disabled'))
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            for key in ('torch_rng', 'sampler_rng'):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            self.assertNotIn('regularizer_rng', b)
            for row in b['state']['history']:
                self.assertNotIn('regularizer_loss', row)


class PerExampleSIGRegTrainingTests(SIGRegTrainingTests):
    kind = 'per_example_sigreg'


if __name__ == '__main__':
    unittest.main()
