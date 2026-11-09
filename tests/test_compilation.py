import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.models import ModelConfig, TransformerClassifier
from src.training.compilation import compile_transformer_blocks
from src.training.trainer import evaluate_checkpoint, load_config, train


class CompilationTests(unittest.TestCase):
    def test_deep_delayed_append_handles_modes_and_batch_shapes_under_low_global_limits(self):
        torch.set_num_threads(1)
        config = ModelConfig(d_model=8, n_heads=2, d_ff=16, n_layers=12,
                             readout='concat', shift_start_layer=2, shift_size=2,
                             retain_input_slots=True, position='rope')
        eager = TransformerClassifier.from_config(config, 16, 3)
        model = copy.deepcopy(eager)
        with torch._dynamo.config.patch(cache_size_limit=1, accumulated_cache_size_limit=2):
            metadata = compile_transformer_blocks(model, {'compile_mode': 'default', 'compile_backend': 'eager'},
                                                   dtype=torch.float32, input_length=5)
            self.assertEqual(metadata['cache_policy']['distinct_block_lengths'], 10)
            self.assertEqual(metadata['cache_policy']['recompile_limit'], 88)
            for training in (True, False):
                eager.train(training)
                model.train(training)
                for batch in (3, 2, 1):
                    tokens = torch.randint(1, 16, (batch, 5))
                    with torch.set_grad_enabled(training):
                        first, second = eager(tokens), model(tokens)
                        torch.testing.assert_close(first, second, atol=0, rtol=0)
                        if training:
                            first.square().sum().backward()
                            second.square().sum().backward()
                    self.assertEqual(torch._dynamo.config.cache_size_limit, 1)
                    self.assertEqual(torch._dynamo.config.accumulated_cache_size_limit, 2)
            for a, b in zip(eager.parameters(), model.parameters()):
                torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)

    def test_sequential_widths_reset_cache_and_preserve_global_limits(self):
        torch.set_num_threads(1)
        with torch._dynamo.config.patch(cache_size_limit=1, accumulated_cache_size_limit=2):
            with patch('torch.compiler.reset', wraps=torch.compiler.reset) as reset:
                for width in (8, 16, 24):
                    model = TransformerClassifier.from_config(
                        ModelConfig(d_model=width, n_heads=2, d_ff=2 * width, n_layers=4,
                                    readout='concat', retain_input_slots=True, position='rope'), 16, 3)
                    metadata = compile_transformer_blocks(model, {'compile_mode': 'default', 'compile_backend': 'eager'},
                                                           dtype=torch.float32, input_length=5)
                    self.assertTrue(metadata['cache_policy']['reset_at_model_boundary'])
                    for training in (True, False):
                        model.train(training)
                        for batch in (3, 2, 1):
                            with torch.set_grad_enabled(training):
                                logits = model(torch.randint(1, 16, (batch, 5)))
                                if training:
                                    logits.sum().backward()
                    self.assertEqual(torch._dynamo.config.cache_size_limit, 1)
                    self.assertEqual(torch._dynamo.config.accumulated_cache_size_limit, 2)
                self.assertEqual(reset.call_count, 3)

    def test_legacy_compile_api_uses_scoped_fallback_and_limits_are_bounded(self):
        torch.set_num_threads(1)
        model = TransformerClassifier.from_config(
            ModelConfig(d_model=8, n_heads=2, d_ff=16, n_layers=4,
                        readout='concat', retain_input_slots=True, position='rope'), 16, 3)
        with torch._dynamo.config.patch(cache_size_limit=1, accumulated_cache_size_limit=2):
            with patch('src.training.compilation._supports_public_recompile_limit', return_value=False):
                metadata = compile_transformer_blocks(model, {'compile_mode': 'default', 'compile_backend': 'eager'},
                                                       dtype=torch.float32, input_length=5)
            self.assertFalse(metadata['cache_policy']['public_recompile_limit'])
            for training in (True, False):
                model.train(training)
                for batch in (2, 1):
                    with torch.set_grad_enabled(training):
                        model(torch.randint(1, 16, (batch, 5)))
            self.assertEqual(torch._dynamo.config.cache_size_limit, 1)
            self.assertEqual(torch._dynamo.config.accumulated_cache_size_limit, 2)
        for options in ({'compile_recompile_limit': 1}, {'compile_recompile_limit': True},
                        {'compile_recompile_limit': 4097}, {'compile_accumulated_recompile_limit': 1},
                        {'compile_accumulated_recompile_limit': 8193}):
            with self.assertRaisesRegex(ValueError, 'must be an integer'):
                compile_transformer_blocks(model, {'compile_mode': 'default', **options}, input_length=5)

    def test_compiled_blocks_preserve_logits_gradients_and_checkpoint_keys(self):
        torch.set_num_threads(1)
        model = TransformerClassifier.from_config(
            ModelConfig(d_model=8, n_heads=2, d_ff=16, n_layers=3,
                        readout='concat', shift_start_layer=0, position='rope'), 16, 2)
        compiled = copy.deepcopy(model)
        tokens = torch.tensor([[0, 2, 3, 4, 5], [0, 6, 7, 8, 9]])
        rng = torch.get_rng_state().clone()
        metadata = compile_transformer_blocks(
            compiled, {'compile_mode': 'default', 'compile_backend': 'aot_eager'},
            dtype=torch.float32, input_length=5)
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
        self.assertTrue(metadata['enabled'])
        a, b = model(tokens), compiled(tokens)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        a.square().sum().backward()
        b.square().sum().backward()
        for pa, pb in zip(model.parameters(), compiled.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad, atol=0, rtol=0)
        self.assertEqual(set(model.state_dict()), set(compiled.state_dict()))
        restored = TransformerClassifier.from_config(model.config, 16, 2)
        restored.load_state_dict(compiled.state_dict(), strict=True)
        torch.testing.assert_close(restored(tokens), b, atol=0, rtol=0)

    def test_compiled_training_validation_checkpoint_and_resume(self):
        base = load_config('configs/smoke.yaml')
        base['model'].update(n_layers=3, shift_start_layer=0, readout='concat', dropout=0.)
        base['data'].update(train_size=16, validation_size=8, test_size=8)
        base['training'].update(device='cpu', steps=2, batch_size=8, warmup_steps=1,
                                eval_every=1, checkpoint_every=1, compile_mode='default',
                                compile_backend='aot_eager',
                                regularizer={'type': 'joint_sigreg', 'weight': .03,
                                             'num_projections': 8, 'knots': 5})
        with tempfile.TemporaryDirectory() as directory:
            full, resumed = Path(directory)/'full', Path(directory)/'resumed'
            train(base, full)
            train(base, resumed, stop_after=1)
            train(base, resumed, resume=resumed/'last.pt')
            a = torch.load(full/'last.pt', weights_only=False)
            b = torch.load(resumed/'last.pt', weights_only=False)
            for key in a['model']:
                self.assertNotIn('_orig_mod', key)
                torch.testing.assert_close(a['model'][key], b['model'][key], atol=0, rtol=0)
            torch.testing.assert_close(a['regularizer_rng'], b['regularizer_rng'], atol=0, rtol=0)
            result = evaluate_checkpoint(resumed/'best.pt', 'validation')
            self.assertEqual(result['step'], 2)
            self.assertTrue(result['compilation']['enabled'])
            self.assertEqual(json.loads((full/'run.json').read_text())['compilation']['backend'], 'aot_eager')

    def test_compilation_is_optional_and_invalid_modes_are_rejected(self):
        model = TransformerClassifier.from_config(
            ModelConfig(d_model=8, n_heads=2, d_ff=16, n_layers=2), 16, 2)
        self.assertEqual(compile_transformer_blocks(model, {}), {'enabled': False})
        with self.assertRaisesRegex(ValueError, 'compile_mode'):
            compile_transformer_blocks(model, {'compile_mode': 'invalid'})


if __name__ == '__main__':
    unittest.main()
