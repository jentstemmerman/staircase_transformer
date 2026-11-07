"""Gaussian regularization of raw readout slots across examples or within each.

The Epps–Pulley statistic and its normalization follow LeWorldModel's SIGReg:
https://github.com/lucas-maes/le-wm/blob/main/module.py
Adapted under the MIT license; see THIRD_PARTY_NOTICES.md.
JointSIGReg concatenates slots; PerExampleSIGReg uses slots as samples.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _SIGReg(nn.Module):
    """Shared random-projection and Gaussian quadrature configuration.

    The loss is computed in FP32, including under autocast. A caller-supplied
    generator can isolate sketch randomness from model/dropout randomness.
    """

    def __init__(self, num_projections=1024, knots=17):
        super().__init__()
        if type(num_projections) is not int or num_projections < 1:
            raise ValueError('num_projections must be a positive integer')
        if type(knots) is not int or knots < 2:
            raise ValueError('knots must be an integer of at least two')
        self.num_projections = num_projections
        frequencies = torch.linspace(0, 3, knots, dtype=torch.float32)
        gaussian = torch.exp(-frequencies.square() / 2)
        # Twice the trapezoid weights, matching the reference loss scale.
        quadrature = torch.full((knots,), 6 / (knots - 1), dtype=torch.float32)
        quadrature[[0, -1]] /= 2
        self.register_buffer('frequencies', frequencies)
        self.register_buffer('gaussian', gaussian)
        self.register_buffer('integration_weights', quadrature * gaussian)


class JointSIGReg(_SIGReg):
    """Encourage [batch, slots * width] to follow N(0, I), before LayerNorm."""

    min_batch_size = 2
    min_slots = 1

    def forward(self, slots, generator=None):
        if slots.ndim != 3 or slots.shape[0] < 2 or min(slots.shape[1:]) < 1:
            raise ValueError('Expected [batch >= 2, slots >= 1, width >= 1] features')
        with torch.autocast(device_type=slots.device.type, enabled=False):
            samples = slots.float().flatten(1)
            directions = torch.randn(samples.shape[1], self.num_projections,
                                     device=samples.device, dtype=torch.float32, generator=generator)
            projections = samples @ F.normalize(directions, dim=0)
            phases = projections.unsqueeze(-1) * self.frequencies.float()
            real_error = phases.cos().mean(dim=0) - self.gaussian.float()
            imaginary = phases.sin().mean(dim=0)
            discrepancy = real_error.square() + imaginary.square()
            return samples.shape[0] * (discrepancy @ self.integration_weights.float()).mean()


class PerExampleSIGReg(_SIGReg):
    """Match the distribution of slot vectors within each example to N(0, I).

    Inputs are raw [batch, slots, width] activations before LayerNorm. Slots
    are the samples; examples are never pooled. Shared random directions keep
    the comparison consistent across examples. The statistic is scaled by the
    number of slots, then averaged over projections and examples. With few
    slots this is only a soft distribution-matching objective.
    """

    min_batch_size = 1
    min_slots = 2

    def forward(self, slots, generator=None):
        if (slots.ndim != 3 or slots.shape[0] < 1
                or slots.shape[1] < 2 or slots.shape[2] < 1):
            raise ValueError('Expected [batch >= 1, slots >= 2, width >= 1] features')
        with torch.autocast(device_type=slots.device.type, enabled=False):
            samples = slots.float()
            directions = torch.randn(samples.shape[2], self.num_projections,
                                     device=samples.device, dtype=torch.float32, generator=generator)
            projections = samples @ F.normalize(directions, dim=0)
            phases = projections.unsqueeze(-1) * self.frequencies.float()
            real_error = phases.cos().mean(dim=1) - self.gaussian.float()
            imaginary = phases.sin().mean(dim=1)
            discrepancy = real_error.square() + imaginary.square()
            return samples.shape[1] * (discrepancy @ self.integration_weights.float()).mean()


def make_regularizer(options):
    """Return (weight, optional module); weight zero is an exact disabled path."""
    if options is None:
        return 0.0, None
    options = dict(options)
    kind = options.pop('type', None)
    if 'weight' not in options:
        raise ValueError('Regularizer weight must be specified')
    weight = float(options.pop('weight'))
    kinds = {'joint_sigreg': JointSIGReg, 'per_example_sigreg': PerExampleSIGReg}
    if kind not in kinds:
        raise ValueError('Unknown regularizer type; expected joint_sigreg or per_example_sigreg')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Regularizer weight must be finite and nonnegative')
    module = kinds[kind](**options)
    return weight, module if weight else None
