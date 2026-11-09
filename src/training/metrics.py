"""Explicit algorithmic FLOP estimates, never presented as hardware measurements."""

from torch import nn


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def sequence_positions(model, input_length):
    """Maximum active length, including appended workspace positions."""
    return max(sequence_lengths(model, input_length))


def sequence_lengths(model, input_length):
    """Active sequence length at each block, including delayed append-only growth."""
    c = model.config
    if c.architecture == 'shifted' and c.retain_input_slots:
        return [input_length + max(0, layer - c.shift_start_layer) * c.shift_size
                for layer in range(c.n_layers)]
    length = input_length + (c.scratchpad_tokens if c.architecture == 'scratchpad'
                             else int(c.architecture == 'bidirectional'))
    return [length] * c.n_layers


def flop_estimate(model, batch_size, input_length):
    """Multiply-add=2 FLOPs; dense attention, excludes softmax/norm/GELU.

    Backward is approximated as twice forward. Dense attention is deliberately
    counted for all masks: fused causal kernels may execute fewer operations.
    """
    c = model.config
    d, f = c.d_model, c.d_ff
    forward = sum(batch_size * (8 * n * d * d + 4 * n * d * f + 4 * n * n * d)
                  for n in sequence_lengths(model, input_length))
    forward += sum(2 * batch_size * layer.in_features * layer.out_features
                   for layer in model.classifier.modules() if isinstance(layer, nn.Linear))
    return {'forward_flops_estimate': forward, 'train_flops_estimate': 3 * forward}
