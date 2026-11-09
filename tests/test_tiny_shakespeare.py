import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.training.tiny_shakespeare import load_text, windows, make_model, train_run, evaluate


class TinyShakespeareTests(unittest.TestCase):
    def test_split_before_windowing_and_exact_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'text.txt'
            path.write_text('abcd\n' * 200)
            splits, alphabet, audit = load_text(path, context=8)
        self.assertEqual(alphabet, sorted('abcd\n'))
        for name, tokens in splits.items():
            starts = torch.tensor([0, len(tokens) - 9])
            x, y = windows(tokens, starts, 8)
            self.assertTrue((x > 0).all())
            self.assertTrue(torch.equal(x[1], tokens[-9:-1]))
            self.assertEqual(y[1].item(), tokens[-1].item() - 1)
            self.assertEqual(audit['splits'][name]['windows'], len(tokens) - 8)
        self.assertEqual(audit['splits']['train']['end'], audit['splits']['validation']['start'])
        self.assertEqual(audit['splits']['validation']['end'], audit['splits']['test']['start'])

    def test_unknown_validation_characters_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'text.txt'
            path.write_text('a' * 900 + 'b' * 100)
            with self.assertRaisesRegex(ValueError, 'absent from training'):
                load_text(path, context=8)

    def test_backbones_and_last_head_initialization_match(self):
        options = dict(d_model=16, n_heads=2, d_ff=32, n_layers=4, position='rope',
                       shift_init='copy', readout_init='last_slot')
        causal, shifted, regularized = [make_model(options, name, 5, 7)
                                        for name in ('regular', 'staircase', 'staircase_sigreg')]
        for name, value in causal.transformer.state_dict().items():
            self.assertTrue(torch.equal(value, shifted.transformer.state_dict()[name]), name)
        self.assertTrue(torch.equal(causal.classifier.weight, shifted.classifier.weight[:, -16:]))
        self.assertEqual(shifted.classifier.weight[:, :-16].count_nonzero().item(), 0)
        for name, value in shifted.state_dict().items():
            self.assertTrue(torch.equal(value, regularized.state_dict()[name]), name)
        x = torch.randint(1, 6, (3, 12))
        self.assertEqual(shifted(x).shape, (3, 5))

    def test_all_variants_can_learn_next_character(self):
        torch.set_num_threads(1)
        options = dict(d_model=16, n_heads=2, d_ff=32, n_layers=3, position='rope',
                       shift_init='copy', readout_init='last_slot')
        # Each context ends in a different character; the next character cycles.
        tokens = torch.tensor([1, 2, 3, 4] * 5)
        x, y = windows(tokens, torch.arange(4), 8)
        for variant in ('regular', 'staircase', 'staircase_sigreg'):
            model = make_model(options, variant, 4, 0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            initial = F.cross_entropy(model(x), y).item()
            for _ in range(40):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(x), y)
                loss.backward()
                optimizer.step()
            final = F.cross_entropy(model(x), y).item()
            self.assertLess(final, initial * .2, variant)

    def test_interrupted_regularized_training_resumes_exactly(self):
        self.check_resume()

    def check_resume(self, objective='last'):
        torch.set_num_threads(1)
        config = dict(model=dict(d_model=16, n_heads=2, d_ff=32, n_layers=3,
                                 position='rope', dropout=.1, readout_init='last_slot'),
                      data=dict(context=8),
                      training=dict(objective=objective, lr=.001, weight_decay=.01, steps=6, warmup_steps=1,
                                    batch_size=4, log_every=3, eval_every=3, sample_characters=2,
                                    regularizer_weight=.03, num_projections=8))
        tokens = torch.tensor([1, 2, 3, 4] * 20)
        splits = dict(train=tokens, validation=tokens)
        starts, device = torch.arange(8), torch.device('cpu')
        with tempfile.TemporaryDirectory() as directory:
            direct, interrupted = Path(directory) / 'direct', Path(directory) / 'interrupted'
            direct.mkdir()
            interrupted.mkdir()
            args = (config, 'staircase_sigreg', 0, splits, list('abcd'), starts)
            train_run(*args, direct, device, False)
            calls = 0

            def fail_second_evaluation(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('simulated interruption')
                return evaluate(*args, **kwargs)

            with patch('src.training.tiny_shakespeare.evaluate', side_effect=fail_second_evaluation):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    train_run(*args, interrupted, device, False)
            train_run(*args, interrupted, device, True)
            checkpoints = [torch.load(path / 'staircase_sigreg_seed0' / 'last.pt',
                                      weights_only=False) for path in (direct, interrupted)]
            for name, value in checkpoints[0]['model'].items():
                self.assertTrue(torch.equal(value, checkpoints[1]['model'][name]), name)
            for stream in ('sampler', 'reg_rng', 'rng'):
                self.assertTrue(torch.equal(checkpoints[0][stream], checkpoints[1][stream]), stream)


if __name__ == '__main__':
    unittest.main()
