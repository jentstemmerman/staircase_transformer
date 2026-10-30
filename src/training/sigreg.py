"""Joint Gaussian regularization of raw readout slots across a minibatch.

The Epps–Pulley statistic and its normalization follow LeWorldModel's SIGReg:
https://github.com/lucas-maes/le-wm/blob/main/module.py
Adapted under the MIT license; see THIRD_PARTY_NOTICES.md.
Unlike per-slot regularization, slots are concatenated before projection.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class JointSIGReg(nn.Module):
    """Encourage [batch, slots * width] to follow N(0, I), before LayerNorm.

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


def make_regularizer(options):
    """Return (weight, optional module); weight zero is an exact disabled path."""
    if options is None:
        return 0.0, None
    options = dict(options)
    kind = options.pop('type', None)
    if 'weight' not in options:
        raise ValueError('Regularizer weight must be specified')
    weight = float(options.pop('weight'))
    if kind != 'joint_sigreg':
        raise ValueError('Unknown regularizer type; expected joint_sigreg')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Regularizer weight must be finite and nonnegative')
    module = JointSIGReg(**options)
    return weight, module if weight else None
