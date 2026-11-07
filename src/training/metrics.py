"""Explicit algorithmic FLOP estimates, never presented as hardware measurements."""

from torch import nn


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def sequence_positions(model, input_length):
    c = model.config
    return input_length + (c.scratchpad_tokens if c.architecture == 'scratchpad'
                           else int(c.architecture == 'bidirectional'))


def flop_estimate(model, batch_size, input_length):
    """Multiply-add=2 FLOPs; dense attention, excludes softmax/norm/GELU.

    Backward is approximated as twice forward. Dense attention is deliberately
    counted for all masks: fused causal kernels may execute fewer operations.
    """
    c = model.config
    n, d, f = sequence_positions(model, input_length), c.d_model, c.d_ff
    forward = batch_size * c.n_layers * (8 * n * d * d + 4 * n * d * f + 4 * n * n * d)
    forward += sum(2 * batch_size * layer.in_features * layer.out_features
                   for layer in model.classifier.modules() if isinstance(layer, nn.Linear))
    return {'forward_flops_estimate': forward, 'train_flops_estimate': 3 * forward}
