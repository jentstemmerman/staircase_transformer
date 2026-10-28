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

    def test_evaluation_exposes_constant_prediction_at_chance(self):
        config = load_config('configs/smoke.yaml')
        data = make_dataset(config['data'], 'validation')
        model = TransformerClassifier(ModelConfig(**config['model']), data.vocab_size, data.num_classes)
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
            return TransformerClassifier(ModelConfig(architecture=architecture, d_model=16,
                                                     n_heads=2, d_ff=32, n_layers=2,
                                                     scratchpad_tokens=8), 20, 2)
        causal = flop_estimate(model('causal'), 8, 20)['train_flops_estimate']
        shifted = flop_estimate(model('shifted'), 8, 20)['train_flops_estimate']
        scratch = flop_estimate(model('scratchpad'), 8, 20)['train_flops_estimate']
        self.assertEqual(causal, shifted)
        self.assertGreater(scratch, shifted)
        config = load_config('configs/smoke.yaml')
        m = TransformerClassifier(ModelConfig(**config['model']), 10, 2)
        step_cost = flop_estimate(m, 16, 20)['train_flops_estimate']
        config['training'].update(steps=10, max_train_flops=step_cost * 2, device='cpu', eval_every=1)
        with tempfile.TemporaryDirectory() as output:
            state = train(config, output)
            self.assertEqual(state['step'], 2)
            self.assertEqual(state['flops_estimate'], step_cost * 2)


if __name__ == '__main__':
    unittest.main()
