import unittest
from unittest.mock import patch
import math

import torch

from src.analysis.information_flow import perturbation_flow
from src.models import ModelConfig, TransformerClassifier
from src.models.transformer_block import TransformerBlock, rotary


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def model(self, architecture='shifted', **kwargs):
        options = dict(architecture=architecture, d_model=16, n_heads=2, d_ff=32,
                       n_layers=4, scratchpad_tokens=3)
        options.update(kwargs)
        return TransformerClassifier(ModelConfig(**options), 32, 3)

    def test_shapes_readouts_and_constant_sct_length(self):
        tokens = torch.tensor([[0, 2, 3, 4, 5], [0, 6, 7, 8, 9]])
        for architecture in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
            for position in ('none', 'rope'):
                with self.subTest(architecture=architecture, position=position):
                    model = self.model(architecture, position=position)
                    logits, trace = model(tokens, trace=True)
                    n = 8 if architecture == 'scratchpad' else (6 if architecture == 'bidirectional' else 5)
                    self.assertEqual(logits.shape, (2, 3))
                    self.assertTrue(all(x.shape == (2, n, 16) for x in trace['outputs']))
                    expected = model.classifier(model.final_norm(trace['outputs'][-1][:, -1]))
                    torch.testing.assert_close(logits, expected)

    def test_shift_is_exact_and_inserts_fresh_parameter(self):
        model = self.model(shift_size=2, shift_init='learned')
        x = torch.randn(2, 5, 16, requires_grad=True)
        valid = torch.tensor([[False, True, True, True, True]]).expand(2, -1)
        shifted, mask = model.shift(x, valid, 1)
        torch.testing.assert_close(shifted[:, :3], x[:, 2:])
        torch.testing.assert_close(shifted[:, 3:], model.scratchpads[1].expand(2, -1, -1))
        self.assertTrue(mask.all())
        shifted.sum().backward()
        torch.testing.assert_close(x.grad[:, :2], torch.zeros_like(x.grad[:, :2]))
        torch.testing.assert_close(x.grad[:, 2:], torch.ones_like(x.grad[:, 2:]))
        torch.testing.assert_close(model.scratchpads.grad[1], torch.full((2, 16), 2.0))

    def test_copy_shift_duplicates_last_state_and_accumulates_gradients(self):
        for k in (1, 2, 5):
            with self.subTest(shift_size=k):
                model = self.model(shift_size=k)
                self.assertIsNone(model.scratchpads)
                x = torch.randn(2, 5, 16, requires_grad=True)
                valid = torch.tensor([[False, False, True, True, True]]).expand(2, -1)
                shifted, mask = model.shift(x, valid, 0)
                torch.testing.assert_close(shifted[:, :5-k], x[:, k:])
                torch.testing.assert_close(shifted[:, -k:], x[:, -1:].expand(-1, k, -1))
                torch.testing.assert_close(mask[:, :5-k], valid[:, k:])
                self.assertTrue(mask[:, -k:].all())
                shifted.sum().backward()
                expected = torch.zeros_like(x)
                expected[:, k:] = 1
                expected[:, -1] += k
                torch.testing.assert_close(x.grad, expected)

    def test_copy_readout_has_residual_path_without_attention_or_mlp(self):
        model = self.model(position='rope')
        with torch.no_grad():
            for block in model.blocks:
                block.proj.weight.zero_()
                block.proj.bias.zero_()
                block.ff[-1].weight.zero_()
                block.ff[-1].bias.zero_()
        _, trace = model(torch.tensor([[2, 3, 4, 5, 6]]), trace=True)
        for inputs, outputs in zip(trace['inputs'], trace['outputs']):
            torch.testing.assert_close(inputs[:, -1], model.embedding.weight[6:7])
            torch.testing.assert_close(outputs[:, -1], model.embedding.weight[6:7])
        trace['outputs'][-1][:, -1].sum().backward()
        torch.testing.assert_close(model.embedding.weight.grad[6], torch.ones(16))

    def test_gradient_reaches_retained_states_and_all_layers(self):
        model = self.model()
        logits, trace = model(torch.tensor([[2, 3, 4, 5, 6]]), trace=True)
        for x in trace['outputs']:
            x.retain_grad()
        logits.square().sum().backward()
        for layer, x in enumerate(trace['outputs']):
            self.assertGreater(x.grad[:, -1].abs().sum().item(), 0)
            self.assertGreater(model.blocks[layer].qkv.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.scratchpads)
        self.assertGreater(model.embedding.weight.grad[2].abs().sum().item(), 0)

    def test_individual_block_causality(self):
        for position in ('none', 'rope'):
            block = TransformerBlock(16, 2, 32, position=position).eval()
            x = torch.randn(1, 6, 16)
            altered = x.clone()
            altered[:, 3:] += torch.randn(1, 3, 16)
            a, b = block(x), block(altered)
            torch.testing.assert_close(a[:, :3], b[:, :3], atol=0, rtol=0)
            self.assertGreater((a[:, 3:] - b[:, 3:]).abs().sum().item(), 0)

    def test_future_jacobian_is_zero(self):
        block = TransformerBlock(16, 2, 32)
        x = torch.randn(1, 5, 16, requires_grad=True)
        block(x)[:, 1].square().sum().backward()
        torch.testing.assert_close(x.grad[:, 2:], torch.zeros_like(x.grad[:, 2:]))

    def test_late_information_moves_left_only_after_shift(self):
        model = self.model()
        flow = perturbation_flow(model, torch.tensor([[2, 3, 4, 5, 6, 7]]))
        for layer in range(4):
            self.assertTrue((flow[layer, -1, :5 - layer] == 0).all())
            self.assertTrue((flow[layer, -1, 5 - layer:] > 1e-7).all())

    def test_new_scratchpad_is_context_free_until_next_block(self):
        model = self.model(shift_init='learned')
        _, first = model(torch.tensor([[2, 3, 4, 5, 6]]), trace=True)
        _, second = model(torch.tensor([[2, 3, 4, 5, 7]]), trace=True)
        torch.testing.assert_close(first['inputs'][1][:, -1], second['inputs'][1][:, -1])
        self.assertGreater((first['outputs'][1][:, -1] - second['outputs'][1][:, -1]).abs().sum().item(), 0)

    def test_no_final_shift_and_single_layer_equivalence(self):
        causal, shifted = self.model('causal', n_layers=1), self.model('shifted', n_layers=1)
        shifted.load_state_dict(causal.state_dict())
        tokens = torch.tensor([[2, 3, 4]])
        torch.testing.assert_close(causal(tokens), shifted(tokens))
        self.assertIsNone(shifted.scratchpads)

    def test_deterministic_eval_with_dropout(self):
        model = self.model(dropout=0.2).eval()
        x = torch.tensor([[2, 3, 4, 5]])
        torch.testing.assert_close(model(x), model(x), atol=0, rtol=0)

    def test_rope_norm_and_slot_dependence(self):
        x = torch.ones(1, 2, 5, 8)
        y = rotary(x)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(y[..., 0, :], x[..., 0, :])
        self.assertFalse(torch.equal(y[..., 1, :], y[..., 2, :]))
        with self.assertRaises(ValueError):
            TransformerBlock(18, 2, 32, position='rope')

    def test_shifted_rope_at_sdpa_matches_current_slots_for_retained_and_copied_states(self):
        # Capture the actual attention inputs, rather than only testing the
        # standalone RoPE helper. Use an independent scalar rotation reference.
        def reference_rotation(raw, positions):
            expected = torch.empty_like(raw)
            d = raw.shape[-1]
            for slot, position in enumerate(positions):
                for pair in range(d // 2):
                    angle = position * 10000 ** (-2 * pair / d)
                    a, b = raw[..., slot, 2 * pair], raw[..., slot, 2 * pair + 1]
                    expected[..., slot, 2 * pair] = a * math.cos(angle) - b * math.sin(angle)
                    expected[..., slot, 2 * pair + 1] = a * math.sin(angle) + b * math.cos(angle)
            return expected

        for position in ('none', 'rope'):
            for shift_size in (1, 2):
                with self.subTest(position=position, shift_size=shift_size):
                    model = self.model(position=position, shift_size=shift_size).eval()
                    tokens = torch.tensor([[0, 2, 3, 4, 5, 6], [0, 7, 8, 9, 10, 11]])
                    actual = []
                    original_sdpa = torch.nn.functional.scaled_dot_product_attention

                    def capture(q, k, v, **kwargs):
                        actual.append((q.detach().clone(), k.detach().clone(), v.detach().clone(),
                                       kwargs['attn_mask'].detach().clone()))
                        return original_sdpa(q, k, v, **kwargs)

                    with patch('src.models.transformer_block.F.scaled_dot_product_attention', side_effect=capture):
                        _, trace = model(tokens, trace=True)
                    self.assertEqual(len(actual), model.config.n_layers)
                    for layer, (block, inputs) in enumerate(zip(model.blocks, trace['inputs'])):
                        b, n, _ = inputs.shape
                        raw = block.qkv(block.norm1(inputs)).view(b, n, 3, block.n_heads, block.head_dim)
                        q, k, v = (x.transpose(1, 2) for x in raw.unbind(2))
                        expected_q = reference_rotation(q, range(n)) if position == 'rope' else q
                        expected_k = reference_rotation(k, range(n)) if position == 'rope' else k
                        torch.testing.assert_close(actual[layer][0], expected_q, atol=2e-6, rtol=2e-6)
                        torch.testing.assert_close(actual[layer][1], expected_k, atol=2e-6, rtol=2e-6)
                        torch.testing.assert_close(actual[layer][2], v)
                        if layer > 0:
                            torch.testing.assert_close(inputs[:, :-shift_size],
                                                       trace['outputs'][layer - 1][:, shift_size:])
                            torch.testing.assert_close(inputs[:, -shift_size:],
                                                       trace['outputs'][layer - 1][:, -1:].expand(-1, shift_size, -1))
                            self.assertTrue(actual[layer][3][:, :, -1, -shift_size:].all())
                            if position == 'rope':
                                # Retained states must not keep the preceding
                                # layer's slot numbers; copied states use their new slots.
                                stale = reference_rotation(q, range(shift_size, n + shift_size))
                                self.assertGreater((actual[layer][0][..., :-shift_size, :]
                                                    - stale[..., :-shift_size, :]).abs().max().item(), 1e-3)
                                torch.testing.assert_close(actual[layer][0][..., -1, :], expected_q[..., -1, :])
                                self.assertGreater((actual[layer][0][..., -1, :] - q[..., -1, :]).abs().max().item(), 1e-3)

    def test_padding_cannot_influence_valid_states(self):
        for architecture in ('causal', 'shifted', 'scratchpad', 'bidirectional'):
            model = self.model(architecture).eval()
            tokens = torch.tensor([[0, 0, 2, 3, 4]])
            before = model(tokens)
            with torch.no_grad():
                model.embedding.weight[0].fill_(100)
            torch.testing.assert_close(before, model(tokens))

    def test_shared_zero_scratchpad_and_deep_shift(self):
        model = self.model(n_layers=10, shared_scratchpad=True, scratchpad_init='zero', shift_init='learned')
        self.assertEqual(model.scratchpads.shape, (1, 1, 16))
        self.assertEqual(model.scratchpads.abs().sum().item(), 0)
        model(torch.tensor([[2, 3, 4]])).sum().backward()
        self.assertGreater(model.scratchpads.grad.abs().sum().item(), 0)

    def test_checkpoint_config_preserves_old_learned_shift(self):
        old_options = dict(architecture='shifted', d_model=16, n_heads=2, d_ff=32, n_layers=4)
        old = TransformerClassifier(ModelConfig(**old_options, shift_init='learned'), 32, 3)
        restored = TransformerClassifier(ModelConfig.from_checkpoint(old_options), 32, 3)
        restored.load_state_dict(old.state_dict())
        tokens = torch.tensor([[2, 3, 4, 5]])
        torch.testing.assert_close(old(tokens), restored(tokens), atol=0, rtol=0)
        self.assertEqual(ModelConfig.from_checkpoint({**old_options, 'shift_init': 'copy'}).shift_init, 'copy')

    def test_factored_input_roles_share_node_identity_all_architectures(self):
        factors = [(0, 0), (1, 0)] + [(v + 2, 1) for v in range(8)] + [(v + 2, 2) for v in range(8)]
        for architecture in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
            model = TransformerClassifier(ModelConfig(architecture=architecture, d_model=16, n_heads=2,
                                                     d_ff=32, n_layers=3), 18, 2, factors)
            logits, trace = model(torch.tensor([[0, 2, 10, 3, 11, 1, 2, 11]]), trace=True)
            expected = model.role_embedding.weight[1] - model.role_embedding.weight[2]
            torch.testing.assert_close(trace['inputs'][0][0, 1] - trace['inputs'][0][0, 2], expected)
            logits.square().sum().backward()
            self.assertGreater(model.role_embedding.weight.grad[1:].abs().sum().item(), 0)
            self.assertGreater(model.embedding.weight.grad[2].abs().sum().item(), 0)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class CudaModelTests(unittest.TestCase):
    def test_mixed_precision_forward_backward_all_architectures(self):
        dtypes = [torch.float16]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)
        for architecture in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
            for dtype in dtypes:
                with self.subTest(architecture=architecture, dtype=dtype):
                    model = TransformerClassifier(ModelConfig(architecture=architecture, d_model=32,
                                                             n_heads=4, d_ff=64, n_layers=3), 20, 2).cuda()
                    x = torch.tensor([[0, 2, 3, 4, 5], [0, 6, 7, 8, 9]], device='cuda')
                    with torch.autocast('cuda', dtype=dtype):
                        logits = model(x)
                        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 1], device='cuda'))
                    loss.backward()
                    self.assertTrue(torch.isfinite(logits).all())
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_cuda_causal_information_frontier(self):
        model = TransformerClassifier(ModelConfig(d_model=32, n_heads=4, d_ff=64,
                                                 n_layers=3, position='rope'), 20, 2).cuda().eval()
        with torch.autocast('cuda', dtype=torch.float16):
            flow = perturbation_flow(model, torch.tensor([[2, 3, 4, 5, 6]], device='cuda'))
        for layer in range(3):
            self.assertTrue((flow[layer, -1, :4 - layer] == 0).all())
            self.assertTrue((flow[layer, -1, 4 - layer:] > 1e-5).all())


if __name__ == '__main__':
    unittest.main()
