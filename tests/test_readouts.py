import unittest

import torch
from torch.nn import functional as F

from src.models import ModelConfig, TransformerClassifier
from src.models.common.factory import build_readout
from src.models.shifted_concat.readout import AddedSlotHistory, ConcatReadoutSlots


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def model(self, readout, **kwargs):
        options = dict(d_model=16, n_heads=2, d_ff=32, n_layers=4,
                       architecture='shifted', position='rope', readout=readout)
        options.update(kwargs)
        return TransformerClassifier.from_config(ModelConfig(**options), 32, 3)

    def test_matched_initialization_preserves_logits_backbone_gradients_and_rng(self):
        for length, shift, depth in ((6, 1, 4), (2, 2, 5)):
            with self.subTest(length=length, shift=shift, depth=depth):
                options = dict(shift_size=shift, n_layers=depth, dropout=0.1, readout_init='last_slot')
                torch.manual_seed(17)
                last = self.model('last', **options)
                last_rng = torch.get_rng_state()
                torch.manual_seed(17)
                concat = self.model('concat', **options)
                torch.testing.assert_close(torch.get_rng_state(), last_rng, atol=0, rtol=0)
                torch.testing.assert_close(concat.classifier.weight[:, :-16],
                                           torch.zeros_like(concat.classifier.weight[:, :-16]), atol=0, rtol=0)
                torch.testing.assert_close(concat.classifier.weight[:, -16:], last.classifier.weight, atol=0, rtol=0)
                torch.testing.assert_close(concat.classifier.bias, last.classifier.bias, atol=0, rtol=0)
                tokens = torch.arange(2, length + 2).repeat(2, 1)
                labels = torch.tensor([0, 1])
                logits = last(tokens)
                F.cross_entropy(logits, labels).backward()
                torch.set_rng_state(last_rng)
                matched_logits = concat(tokens)
                F.cross_entropy(matched_logits, labels).backward()
                torch.testing.assert_close(logits, matched_logits, atol=2e-6, rtol=2e-6)
                for name, parameter in last.named_parameters():
                    if name.startswith('classifier.'):
                        continue
                    matched = dict(concat.named_parameters())[name]
                    torch.testing.assert_close(parameter, matched, atol=0, rtol=0)
                    if parameter.grad is not None:
                        torch.testing.assert_close(parameter.grad, matched.grad, atol=2e-6, rtol=3e-5)
                torch.testing.assert_close(last.classifier.weight.grad, concat.classifier.weight.grad[:, -16:],
                                           atol=2e-6, rtol=3e-5)
                # Earlier-slot weights start at zero but are free to learn.
                self.assertGreater(concat.classifier.weight.grad[:, :-16].abs().sum().item(), 0)

    def test_concat_uses_all_added_final_states_and_same_backbone(self):
        torch.manual_seed(7)
        last = self.model('last')
        torch.manual_seed(7)
        concat = self.model('concat')
        # The readout changes no backbone parameters or operations.
        for name, parameter in last.state_dict().items():
            if not name.startswith('classifier.'):
                torch.testing.assert_close(parameter, concat.state_dict()[name], atol=0, rtol=0)
        tokens = torch.tensor([[0, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
        last_logits, last_trace = last(tokens, trace=True)
        logits, trace = concat(tokens, trace=True)
        for a, b in zip(last_trace['outputs'], trace['outputs']):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        final = trace['outputs'][-1]
        expected = F.linear(concat.final_norm(final[:, -3:]).flatten(1),
                            concat.classifier.weight, concat.classifier.bias)
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(last_logits, last.classifier(last.final_norm(final[:, -1])))
        final.retain_grad()
        F.cross_entropy(logits, torch.tensor([0, 1])).backward()
        torch.testing.assert_close(final.grad[:, :-3], torch.zeros_like(final.grad[:, :-3]))
        self.assertTrue((final.grad[:, -3:].abs().sum(dim=-1) > 0).all())
        torch.testing.assert_close(concat(tokens), logits, atol=0, rtol=0)

    def test_deep_models_preserve_every_added_slot_in_insertion_order(self):
        # Independent identity bookkeeping: update each added state's latest
        # output until eviction, then compare the model's actual logits.
        for length, shift, depth in ((5, 1, 4), (2, 1, 7), (3, 2, 6), (2, 2, 5)):
            for init in ('copy', 'learned'):
                with self.subTest(length=length, shift=shift, depth=depth, init=init):
                    model = self.model('concat', shift_size=shift, n_layers=depth, shift_init=init)
                    tokens = torch.arange(2, length + 2).unsqueeze(0)
                    logits, trace = model(tokens, trace=True)
                    identities, latest = [None] * length, {}
                    next_identity = 0
                    for layer, states in enumerate(trace['outputs']):
                        for index, identity in enumerate(identities):
                            if identity is not None:
                                latest[identity] = states[:, index]
                        if layer < depth - 1:
                            identities = identities[shift:] + list(range(next_identity, next_identity + shift))
                            next_identity += shift
                    slots = torch.stack([latest[i] for i in range(next_identity)], dim=1)
                    self.assertEqual(slots.shape[1], (depth - 1) * shift)
                    expected = model.classifier(model.final_norm(slots).flatten(1))
                    torch.testing.assert_close(logits, expected)
                    for states in trace['outputs']:
                        states.retain_grad()
                    F.cross_entropy(logits, torch.tensor([1])).backward()
                    # Every insertion is processed by a subsequent block; even
                    # evicted outputs contribute gradients through the head.
                    for output in trace['outputs'][1:]:
                        self.assertGreater(output.grad[:, -shift:].abs().sum().item(), 0)

    def test_evicted_history_preserves_gradient_without_attention(self):
        history = AddedSlotHistory()
        first = torch.randn(1, 2, 4, requires_grad=True)
        history.before_shift(first, 2)  # Original inputs are excluded.
        added = torch.randn(1, 2, 4, requires_grad=True)
        history.before_shift(added, 2)  # First added group is evicted.
        final = torch.randn(1, 2, 4, requires_grad=True)
        selected = history.finish(final)
        torch.testing.assert_close(selected, torch.cat([added, final], dim=1))
        selected.sum().backward()
        self.assertIsNone(first.grad)
        torch.testing.assert_close(added.grad, torch.ones_like(added))
        torch.testing.assert_close(final.grad, torch.ones_like(final))

    def test_empty_history_excludes_original_inputs(self):
        history = AddedSlotHistory()
        original = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
        selected = history.finish(original)
        self.assertEqual(selected.shape, (2, 0, 4))
        self.assertEqual(selected.dtype, original.dtype)
        selected.sum().backward()
        torch.testing.assert_close(original.grad, torch.zeros_like(original), atol=0, rtol=0)
        # Reading an empty history must not affect later insertion bookkeeping.
        history.before_shift(original, 1)
        final = torch.randn(2, 3, 4, dtype=torch.float64)
        torch.testing.assert_close(history.finish(final), final[:, -1:], atol=0, rtol=0)

    def test_direct_concat_readout_validates_configuration(self):
        for mode, architecture, depth in (('last', 'causal', 4), ('last', 'shifted', 4),
                                          ('mean', 'shifted', 4), ('concat', 'causal', 4),
                                          ('concat', 'shifted', 1)):
            with self.subTest(mode=mode, architecture=architecture, depth=depth):
                with self.assertRaises(ValueError):
                    ConcatReadoutSlots(mode, architecture, depth, 1)
        direct = ConcatReadoutSlots('concat', 'shifted', 3, 1)
        dispatched = build_readout(ModelConfig(readout='concat', n_layers=3, shift_size=1))
        self.assertIs(type(dispatched), ConcatReadoutSlots)
        states = torch.randn(1, 3, 4)
        history = direct.new_history()
        history.before_shift(states, 1)
        history.before_shift(states, 1)
        torch.testing.assert_close(direct(states, history), states[:, -2:], atol=0, rtol=0)

    def test_invalid_modes_and_architectures_fail_early(self):
        for mode, architecture, depth in (('mean', 'shifted', 4), ('concat', 'causal', 4),
                                           ('concat', 'scratchpad', 4), ('concat', 'bidirectional', 4),
                                           ('concat', 'shifted', 1)):
            with self.subTest(mode=mode, architecture=architecture, depth=depth):
                with self.assertRaises(ValueError):
                    build_readout(ModelConfig(readout=mode, architecture=architecture, n_layers=depth))
        with self.assertRaisesRegex(ValueError, 'readout_init'):
            self.model('concat', readout_init='unknown')


if __name__ == '__main__':
    unittest.main()
