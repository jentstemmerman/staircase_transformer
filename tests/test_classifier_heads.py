import copy
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from src.models import ModelConfig, TransformerClassifier
from src.training.metrics import flop_estimate
from src.training.classifier_head_study import run
from src.training.trainer import load_config, train


class ClassifierHeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def model(self, head):
        torch.manual_seed(17)
        return TransformerClassifier.from_config(ModelConfig(
            d_model=16, n_heads=2, d_ff=32, n_layers=4,
            readout='concat', classifier_head=head), 32, 2)

    def test_mlp_preserves_backbone_and_backpropagates_through_all_slots(self):
        linear, mlp = self.model('linear'), self.model('mlp')
        for key, value in linear.transformer.state_dict().items():
            torch.testing.assert_close(value, mlp.transformer.state_dict()[key], atol=0, rtol=0)
        features = torch.randn(4, 3, 16, requires_grad=True)
        logits = mlp.classify(features)
        self.assertEqual(logits.shape, (4, 2))
        F.cross_entropy(logits, torch.tensor([0, 1, 0, 1])).backward()
        self.assertTrue((features.grad.abs().sum((0, 2)) > 0).all())
        for parameter in mlp.classifier.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        restored = self.model('mlp')
        restored.load_state_dict(mlp.state_dict())
        torch.testing.assert_close(restored.classify(features), logits, atol=0, rtol=0)

    def test_flops_include_both_mlp_projections(self):
        linear, mlp = self.model('linear'), self.model('mlp')
        expected_extra = 2 * 4 * (48 * 16 + 16 * 2 - 48 * 2)
        self.assertEqual(flop_estimate(mlp, 4, 6)['forward_flops_estimate'] -
                         flop_estimate(linear, 4, 6)['forward_flops_estimate'], expected_extra)

    def test_invalid_head_settings_fail(self):
        for options in ({'classifier_head': 'other'},
                        {'classifier_head': 'mlp', 'readout_init': 'last_slot'},
                        {'classifier_hidden_dim': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TransformerClassifier.from_config(ModelConfig(d_model=8, n_heads=2,
                    d_ff=16, n_layers=2, **options), 16, 2)

    def test_mlp_training_resume_is_exact(self):
        config = load_config('configs/smoke.yaml')
        config['model'].update(classifier_head='mlp', readout='concat',
                               readout_init='random', dropout=0.1)
        config['training'].update(steps=4, eval_every=2, warmup_steps=1,
                                  device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(copy.deepcopy(config), full)
            train(copy.deepcopy(config), partial, stop_after=2)
            train(copy.deepcopy(config), partial, resume=partial / 'last.pt')
            expected = torch.load(full / 'last.pt', weights_only=False)
            actual = torch.load(partial / 'last.pt', weights_only=False)
            for key, value in expected['model'].items():
                torch.testing.assert_close(actual['model'][key], value, atol=0, rtol=0)

    def test_paired_study_checks_data_and_resumes_completed_runs(self):
        config = load_config('configs/graph_two_hop_classifier_heads.yaml')
        config['model'].update(d_model=16, d_ff=32, n_layers=4,
                               shift_start_layer=1, classifier_hidden_dim=16)
        config['data'].update(train_size=32, validation_size=32, test_size=32)
        config['training'].update(steps=2, eval_every=2, checkpoint_every=2,
                                  warmup_steps=1, device='cpu', compile_mode=None)
        config['training']['regularizer']['num_projections'] = 8
        config['study']['seeds'] = [0]
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'study'
            result = run(config, output)
            self.assertEqual(len(result['runs']), 2)
            self.assertEqual(result['runs'][0]['fingerprints'], result['runs'][1]['fingerprints'])
            before = (output / 'mlp_seed0' / 'last.pt').read_bytes()
            self.assertEqual(result, run(config, output, resume=True))
            self.assertEqual(before, (output / 'mlp_seed0' / 'last.pt').read_bytes())


if __name__ == '__main__':
    unittest.main()
