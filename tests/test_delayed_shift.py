import unittest

import torch

from src.models import ModelConfig, TransformerClassifier


class DelayedShiftTests(unittest.TestCase):
    def test_twelve_layers_shift_after_sixth_block(self):
        tokens = torch.tensor([[0, 2, 3, 4, 5, 6, 7, 8]])
        for readout in ('last', 'concat'):
            for initialization in ('copy', 'learned'):
                with self.subTest(readout=readout, initialization=initialization):
                    config = ModelConfig(n_layers=12, shift_start_layer=5,
                                         d_model=8, n_heads=2, d_ff=16,
                                         readout=readout, shift_init=initialization)
                    model = TransformerClassifier.from_config(config, 16, 2)
                    logits, trace = model(tokens, trace=True)
                    self.assertEqual(len(trace['outputs']), 12)
                    for layer in range(1, 12):
                        previous = trace['outputs'][layer - 1]
                        current = trace['inputs'][layer]
                        if layer <= 5:
                            torch.testing.assert_close(current, previous)
                        else:
                            torch.testing.assert_close(current[:, :-1], previous[:, 1:])
                            fresh = (previous[:, -1:] if initialization == 'copy' else
                                     model.transformer.scratchpads[layer - 6].unsqueeze(0))
                            torch.testing.assert_close(current[:, -1:], fresh)
                    self.assertEqual(model.classifier.in_features, 48 if readout == 'concat' else 8)
                    logits.square().sum().backward()
                    for block in model.transformer.blocks:
                        self.assertGreater(block.qkv.weight.grad.abs().sum().item(), 0)
                    restored = TransformerClassifier.from_config(
                        ModelConfig.from_checkpoint(model.specification()), 16, 2)
                    restored.load_state_dict(model.state_dict(), strict=True)
                    torch.testing.assert_close(restored(tokens), logits)

    def test_invalid_start_and_empty_concat_are_rejected(self):
        for start in (-1, 12, 1.5):
            with self.assertRaisesRegex(ValueError, 'shift_start_layer'):
                TransformerClassifier.from_config(ModelConfig(n_layers=12, shift_start_layer=start), 16, 2)
        with self.assertRaisesRegex(ValueError, 'at least one shift'):
            TransformerClassifier.from_config(
                ModelConfig(n_layers=12, shift_start_layer=11, readout='concat'), 16, 2)


if __name__ == '__main__':
    unittest.main()
