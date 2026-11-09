"""Append-only staircase preservation, causality, readout, and integration checks."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.models import DenseLanguageModel, ModelConfig, TransformerClassifier, build_transformer
from src.models.common.factory import build_readout
from src.models.common.shifted import initialize_shift_slots, shift_states
from src.training.compilation import compile_transformer_blocks
from src.training.metrics import flop_estimate, sequence_lengths, sequence_positions
from src.training.sigreg import PerExampleSIGReg
from src.training.trainer import evaluate_checkpoint, load_config, train


class AppendOnlyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)

    def config(self, **changes):
        return replace(ModelConfig(d_model=16, n_heads=2, d_ff=32, n_layers=4,
                                   architecture='shifted', readout='concat', position='rope',
                                   retain_input_slots=True), **changes)

    def test_transition_keeps_all_states_and_validity_and_copy_gradients(self):
        config = self.config(shift_size=3)
        x = torch.randn(1, 2, 16, requires_grad=True)
        valid = torch.tensor([[False, True]])
        shifted, mask = shift_states(x, valid, config, initialize_shift_slots(config), 0)
        self.assertEqual(shifted.shape[1], 5)  # More appended slots than original inputs is valid.
        torch.testing.assert_close(shifted[:, :2], x, atol=0, rtol=0)
        torch.testing.assert_close(shifted[:, 2:], x[:, -1:].expand(-1, 3, -1), atol=0, rtol=0)
        self.assertEqual(mask.tolist(), [[False, True, True, True, True]])
        shifted.sum().backward()
        torch.testing.assert_close(x.grad[:, 0], torch.ones_like(x.grad[:, 0]), atol=0, rtol=0)
        torch.testing.assert_close(x.grad[:, 1], torch.full_like(x.grad[:, 1], 4), atol=0, rtol=0)

    def test_original_slots_match_normal_causal_states_at_every_layer(self):
        tokens = torch.tensor([[0, 2, 3, 4, 5], [0, 6, 7, 8, 9]])
        for readout in ('last', 'concat'):
            for insertion in ('copy', 'learned'):
                with self.subTest(readout=readout, insertion=insertion):
                    config = self.config(readout=readout, shift_init=insertion)
                    staircase = build_transformer(config, 16)
                    causal = build_transformer(replace(config, architecture='causal', readout='last'), 16)
                    causal.embedding.load_state_dict(staircase.embedding.state_dict())
                    causal.blocks.load_state_dict(staircase.blocks.state_dict())
                    _, appended = staircase(tokens, trace=True)
                    _, normal = causal(tokens, trace=True)
                    self.assertEqual([x.shape[1] for x in appended['inputs']], [5, 6, 7, 8])
                    for layer in range(4):
                        torch.testing.assert_close(appended['outputs'][layer][:, :5], normal['outputs'][layer],
                                                   atol=1e-6, rtol=1e-6)
                        self.assertFalse(torch.equal(appended['outputs'][layer][:, 1:5],
                                                     appended['inputs'][0][:, 1:5]))
                        self.assertEqual(appended['outputs'][layer][:, 0].count_nonzero().item(), 0)
                        if layer:
                            length = appended['outputs'][layer - 1].shape[1]
                            torch.testing.assert_close(appended['inputs'][layer][:, :length],
                                                       appended['outputs'][layer - 1], atol=0, rtol=0)

    def test_concat_includes_only_final_added_states_without_evictions(self):
        config = self.config(n_layers=7, shift_size=3)
        model = build_transformer(config, 16)
        selected, trace = model(torch.tensor([[2, 3]]), trace=True)
        self.assertEqual([x.shape[1] for x in trace['inputs']], [2, 5, 8, 11, 14, 17, 20])
        self.assertEqual(selected.shape[1], 18)
        torch.testing.assert_close(selected, trace['outputs'][-1][:, 2:], atol=0, rtol=0)
        readout = build_readout(config)
        self.assertTrue(readout.new_history().retain_input_slots)

    def test_delayed_growth_and_cost_sum_actual_layer_lengths(self):
        model = TransformerClassifier.from_config(self.config(), 20, 3)
        self.assertEqual(sequence_lengths(model, 30), [30, 31, 32, 33])
        self.assertEqual(sequence_positions(model, 30), 33)
        delayed = TransformerClassifier.from_config(self.config(shift_start_layer=1, shift_size=2), 20, 3)
        self.assertEqual(sequence_lengths(delayed, 30), [30, 30, 32, 34])
        d, f, batch = 16, 32, 2
        expected = sum(batch * (8*n*d*d + 4*n*d*f + 4*n*n*d) for n in [30, 31, 32, 33])
        expected += 2 * batch * model.classifier.in_features * model.classifier.out_features
        self.assertEqual(flop_estimate(model, batch, 30)['forward_flops_estimate'], expected)
        sliding = TransformerClassifier.from_config(replace(model.config, retain_input_slots=False), 20, 3)
        self.assertEqual(sequence_lengths(sliding, 30), [30] * 4)
        self.assertGreater(expected, flop_estimate(sliding, batch, 30)['forward_flops_estimate'])

    def test_dense_predictions_keep_every_original_target_and_causality(self):
        model = DenseLanguageModel.from_config(self.config(), 24, 23).eval()
        tokens = torch.arange(1, 7)[None]
        predictions = model.dense_forward(tokens)
        self.assertEqual(predictions.positions.tolist(), list(range(6)))
        self.assertEqual(predictions.logits.shape, (1, 6, 23))
        self.assertEqual(predictions.slots.shape, (1, 3, 16))
        self.assertEqual(predictions.targets(tokens, torch.tensor([6])).tolist(), [[1, 2, 3, 4, 5, 6]])
        for index in range(5):
            changed = tokens.clone()
            changed[:, index + 1:] += 8
            torch.testing.assert_close(predictions.logits[:, index], model.dense_forward(changed).logits[:, index],
                                       atol=0, rtol=0)
            grad = torch.autograd.grad(predictions.logits[0, index, 0],
                                       model.transformer.embedding.weight, retain_graph=True)[0]
            self.assertEqual(grad[tokens[0, index + 1:]].count_nonzero().item(), 0)
        loss = predictions.loss(tokens, torch.tensor([6])) + .03 * PerExampleSIGReg(8)(predictions.slots)
        loss.backward()
        self.assertGreater(model.classifier.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.earlier_head.weight.grad.abs().sum().item(), 0)

    def test_learned_insertions_remain_trainable_and_readout_history_is_local(self):
        model = build_transformer(self.config(shift_init='learned'), 16)
        first = model(torch.tensor([[2, 3, 4]]))
        first.sum().backward()
        self.assertGreater(model.scratchpads.grad.abs().sum().item(), 0)
        second = model(torch.tensor([[2, 3, 4]]))
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    def test_compilation_primes_each_block_at_its_actual_length(self):
        model = TransformerClassifier.from_config(self.config(), 16, 3)
        compiled = copy.deepcopy(model)
        metadata = compile_transformer_blocks(compiled, {'compile_mode': 'default', 'compile_backend': 'aot_eager'},
                                               dtype=torch.float32, input_length=5)
        self.assertTrue(metadata['enabled'])
        self.assertEqual([b._causal_cache[1].shape[0] for b in compiled.transformer.blocks], [5, 6, 7, 8])
        tokens = torch.tensor([[0, 2, 3, 4, 5]])
        a, b = model(tokens), compiled(tokens)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        a.square().sum().backward()
        b.square().sum().backward()
        for first, second in zip(model.parameters(), compiled.parameters()):
            torch.testing.assert_close(first.grad, second.grad, atol=0, rtol=0)
        self.assertEqual(set(model.state_dict()), set(compiled.state_dict()))

    def test_legacy_defaults_and_invalid_policy(self):
        self.assertFalse(ModelConfig().retain_input_slots)
        self.assertFalse(ModelConfig.from_checkpoint({'shift_init': 'copy'}).retain_input_slots)
        with self.assertRaisesRegex(ValueError, 'Boolean'):
            build_transformer(self.config(retain_input_slots=1), 16)

    def test_training_resume_inherits_append_policy_and_legacy_false(self):
        for append in (False, True):
            with self.subTest(append=append), tempfile.TemporaryDirectory() as directory:
                config = load_config('configs/smoke.yaml')
                config['model'].update(d_model=8, n_heads=2, d_ff=16, n_layers=3,
                                       readout='concat', dropout=.1)
                if append:
                    config['model']['retain_input_slots'] = True
                config['data'].update(train_size=16, validation_size=8, test_size=8)
                config['training'].update(device='cpu', steps=2, batch_size=8, eval_every=1,
                                          checkpoint_every=1, cpu_threads=1)
                full, resumed = Path(directory) / 'full', Path(directory) / 'resumed'
                train(config, full)
                train(config, resumed, stop_after=1)
                resume_config = copy.deepcopy(config)
                if append:
                    resume_config['model'].pop('retain_input_slots')
                else:
                    resume_config['model']['retain_input_slots'] = False
                train(resume_config, resumed, resume=resumed / 'last.pt')
                a, b = [torch.load(path / 'last.pt', weights_only=False) for path in (full, resumed)]
                for key in a['model']:
                    torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
                result = evaluate_checkpoint(resumed / 'best.pt', 'validation')
                self.assertEqual(result['retain_input_slots'], append)
                metadata = json.loads((resumed / 'run.json').read_text())
                self.assertEqual(metadata['retain_input_slots'], append)
                wrong = copy.deepcopy(config)
                wrong['model']['retain_input_slots'] = not append
                with self.assertRaisesRegex(ValueError, 'identical config'):
                    train(wrong, resumed, resume=resumed / 'last.pt')


if __name__ == '__main__':
    unittest.main()
