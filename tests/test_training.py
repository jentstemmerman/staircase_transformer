from pathlib import Path
import tempfile
import unittest

import torch

from src.training.metrics import flop_estimate
from src.models import ModelConfig, TransformerClassifier
from src.training.trainer import evaluate_checkpoint, load_config, train
from src.training.evaluation import evaluate
from src.benchmarks import make_dataset


class TrainingTests(unittest.TestCase):
    def test_explicit_extension_preserves_terminal_lr_and_exact_resume(self):
        config = load_config('configs/smoke.yaml')
        config['model']['dropout'] = 0.1
        config['training'].update(steps=4, eval_every=1, warmup_steps=1, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            source, full, interrupted = (Path(root) / name for name in ('source', 'full', 'interrupted'))
            train(config, source)
            source_bytes = (source / 'last.pt').read_bytes()
            with self.assertRaisesRegex(ValueError, 'completed resume checkpoint'):
                train(config, Path(root) / 'no_source', extend_to=6)
            with self.assertRaisesRegex(ValueError, 'larger total step count'):
                train(config, Path(root) / 'same_budget', resume=source / 'last.pt', extend_to=4)
            changed = load_config('configs/smoke.yaml')
            changed['model'] = dict(config['model'])
            changed['training'] = {**config['training'], 'lr': 0.1}
            with self.assertRaisesRegex(ValueError, 'identical config'):
                train(changed, Path(root) / 'changed_lr', resume=source / 'last.pt', extend_to=6)
            train(config, full, resume=source / 'last.pt', extend_to=6)
            train(config, interrupted, resume=source / 'last.pt', extend_to=6, stop_after=5)
            partial = torch.load(interrupted / 'last.pt', weights_only=False)
            train(partial['config'], interrupted, resume=interrupted / 'last.pt')
            expected = torch.load(full / 'last.pt', weights_only=False)
            actual = torch.load(interrupted / 'last.pt', weights_only=False)
            self.assertEqual((source / 'last.pt').read_bytes(), source_bytes)
            self.assertEqual(actual['config']['training']['schedule_steps'], 4)
            self.assertEqual(actual['state']['step'], 6)
            self.assertAlmostEqual(actual['optimizer']['param_groups'][0]['lr'], config['training']['lr'] * 0.1)
            self.assertEqual(actual['scheduler']['last_epoch'], 6)
            for key, value in expected['model'].items():
                torch.testing.assert_close(actual['model'][key], value, atol=0, rtol=0)
            torch.testing.assert_close(actual['sampler_rng'], expected['sampler_rng'], atol=0, rtol=0)
            torch.testing.assert_close(actual['torch_rng'], expected['torch_rng'], atol=0, rtol=0)
            for entry in actual['optimizer']['state'].values():
                self.assertEqual(int(entry['step']), 6)

    def test_legacy_learned_checkpoint_evaluation_and_exact_resume(self):
        config = load_config('configs/smoke.yaml')
        config['model']['shift_init'] = 'learned'
        config['training'].update(steps=4, eval_every=2, warmup_steps=1, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(config, full)
            train(config, partial, stop_after=2)
            before = evaluate_checkpoint(partial / 'last.pt', split='validation')['metrics']
            # Simulate checkpoints saved before insertion mode was explicit.
            for name in ('last.pt', 'best.pt'):
                path = partial / name
                payload = torch.load(path, weights_only=False)
                del payload['config']['model']['shift_init']
                del payload['config']['model']['readout']
                del payload['config']['model']['readout_init']
                # Historical models stored backbone and head weights together.
                payload['model'] = {key.removeprefix('transformer.'): value
                                    for key, value in payload['model'].items()}
                torch.save(payload, path)
            after = evaluate_checkpoint(partial / 'last.pt', split='validation')['metrics']
            self.assertEqual(before, after)
            del config['model']['shift_init']
            train(config, partial, resume=partial / 'last.pt')
            a = torch.load(full / 'last.pt', weights_only=False)
            b = torch.load(partial / 'last.pt', weights_only=False)
            self.assertEqual(b['config']['model']['shift_init'], 'learned')
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            selected = evaluate_checkpoint(partial / 'best.pt', split='validation')
            self.assertEqual(selected['shift_init'], 'learned')
            self.assertEqual(selected['step'], 4)
            config['model']['shift_init'] = 'copy'
            with self.assertRaisesRegex(ValueError, 'identical config'):
                train(config, Path(root) / 'wrong_mode', resume=partial / 'last.pt')

    def test_concat_checkpoint_resume_is_exact_with_dropout(self):
        config = load_config('configs/smoke.yaml')
        config['model'].update(readout='concat', readout_init='last_slot', dropout=0.1)
        config['training'].update(steps=4, eval_every=2, warmup_steps=1, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(config, full)
            train(config, partial, stop_after=2)
            del config['model']['readout']  # Inherit the saved mode on resume.
            del config['model']['readout_init']
            train(config, partial, resume=partial / 'last.pt')
            a = torch.load(full / 'last.pt', weights_only=False)
            b = torch.load(partial / 'last.pt', weights_only=False)
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            selected = evaluate_checkpoint(partial / 'best.pt', split='validation')
            self.assertEqual(selected['readout'], 'concat')
            self.assertEqual(selected['readout_init'], 'last_slot')
            self.assertEqual(selected['step'], 4)
            config['model']['readout'] = 'last'
            with self.assertRaisesRegex(ValueError, 'identical config'):
                train(config, Path(root) / 'wrong_readout', resume=partial / 'last.pt')

    def test_evaluation_exposes_constant_prediction_at_chance(self):
        config = load_config('configs/smoke.yaml')
        data = make_dataset(config['data'], 'validation')
        model = TransformerClassifier.from_config(ModelConfig(**config['model']), data.vocab_size, data.num_classes)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([0., 1.]))
        metrics, _ = evaluate(model, data, torch.device('cpu'))
        self.assertEqual(metrics['accuracy'], 0.5)
        self.assertEqual(metrics['prediction_counts'], {'1': len(data)})
        self.assertEqual(metrics['confusion_matrix'], [[0, len(data) // 2], [0, len(data) // 2]])
        self.assertEqual(metrics['groups']['label=0']['accuracy'], 0)
        self.assertEqual(metrics['groups']['label=1']['accuracy'], 1)

    def test_augmented_training_resume_is_exact(self):
        config = load_config('configs/smoke.yaml')
        config['data']['training_augmentation'] = True
        config['data']['edge_tokens'] = True
        config['data']['query_tag'] = True
        config['model']['dropout'] = 0.1
        config['training'].update(steps=4, eval_every=2, warmup_steps=1, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(config, full)
            train(config, partial, stop_after=3)
            train(config, partial, resume=partial / 'last.pt')
            a = torch.load(full / 'last.pt', weights_only=False)
            b = torch.load(partial / 'last.pt', weights_only=False)
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            self.assertEqual(a['state']['history'][-1]['train_accuracy'],
                             b['state']['history'][-1]['train_accuracy'])
            result = evaluate_checkpoint(partial / 'best.pt', split='validation')
            self.assertEqual(result['metrics']['count'], config['data']['validation_size'])

    def test_resume_matches_uninterrupted_training_with_dropout(self):
        config = load_config('configs/smoke.yaml')
        config['model']['dropout'] = 0.1
        config['training'].update(steps=6, eval_every=2, warmup_steps=1, device='cpu', cpu_threads=1)
        with tempfile.TemporaryDirectory() as root:
            full, partial = Path(root) / 'full', Path(root) / 'partial'
            train(config, full)
            train(config, partial, stop_after=3)
            train(config, partial, resume=partial / 'last.pt')
            a = torch.load(full / 'last.pt', weights_only=False)
            b = torch.load(partial / 'last.pt', weights_only=False)
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            self.assertEqual(a['state']['flops_estimate'], b['state']['flops_estimate'])
            for x, y in zip(a['state']['history'], b['state']['history']):
                for key in ('train_loss', 'validation_loss', 'validation_accuracy', 'lr'):
                    self.assertEqual(x[key], y[key])
            result = evaluate_checkpoint(partial / 'best.pt')
            self.assertEqual(result['metrics']['count'], config['data']['test_size'])
            self.assertTrue((partial / 'test_predictions.json').exists())

    def test_compute_budget_accounts_for_appended_positions(self):
        def model(architecture):
            return TransformerClassifier.from_config(ModelConfig(architecture=architecture, d_model=16,
                                                     n_heads=2, d_ff=32, n_layers=2,
                                                     scratchpad_tokens=8), 20, 2)
        causal = flop_estimate(model('causal'), 8, 20)['train_flops_estimate']
        shifted = flop_estimate(model('shifted'), 8, 20)['train_flops_estimate']
        scratch = flop_estimate(model('scratchpad'), 8, 20)['train_flops_estimate']
        self.assertEqual(causal, shifted)
        self.assertGreater(scratch, shifted)
        config = load_config('configs/smoke.yaml')
        m = TransformerClassifier.from_config(ModelConfig(**config['model']), 10, 2)
        step_cost = flop_estimate(m, 16, 20)['train_flops_estimate']
        config['training'].update(steps=10, max_train_flops=step_cost * 2, device='cpu', eval_every=1)
        with tempfile.TemporaryDirectory() as output:
            state = train(config, output)
            self.assertEqual(state['step'], 2)
            self.assertEqual(state['flops_estimate'], step_cost * 2)


if __name__ == '__main__':
    unittest.main()
