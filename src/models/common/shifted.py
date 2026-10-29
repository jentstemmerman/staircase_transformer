"""Explicit utilities used by both shifted models; no shared model superclass."""

import torch
from torch import nn


def initialize_shift_slots(config):
    """Validate shift settings and optionally create learned insertion vectors."""
    if config.shift_size < 1:
        raise ValueError('shift_size must be positive')
    if config.shift_init not in ('copy', 'learned'):
        raise ValueError('shift_init must be copy or learned')
    if config.scratchpad_init not in ('normal', 'zero'):
        raise ValueError('scratchpad_init must be normal or zero')
    if config.shift_init == 'copy' or config.n_layers == 1:
        return None
    count = 1 if config.shared_scratchpad else config.n_layers - 1
    slots = nn.Parameter(torch.empty(count, config.shift_size, config.d_model))
    nn.init.zeros_(slots) if config.scratchpad_init == 'zero' else nn.init.normal_(slots, std=0.02)
    return slots


def shift_states(x, valid, config, scratchpads, layer):
    """Discard leftmost slots and append copied or learned states and validity."""
    k = config.shift_size
    if k > x.shape[1]:
        raise ValueError('shift_size exceeds sequence length')
    if config.shift_init == 'copy':
        # Copied slots carry gradients to the rightmost output. Its retained
        # occurrence also contributes when k < sequence length.
        fresh = x[:, -1:].expand(-1, k, -1)
    else:
        index = 0 if config.shared_scratchpad else layer
        fresh = scratchpads[index].unsqueeze(0).expand(x.shape[0], -1, -1)
    shifted = torch.cat((x[:, k:], fresh), dim=1)
    validity = torch.cat((valid[:, k:], valid.new_ones((x.shape[0], k))), dim=1)
    return shifted, validity
