"""Explicit utilities used by both shifted models; no shared model superclass."""

import torch
from torch import nn


def initialize_shift_slots(config):
    """Validate shift settings and optionally create learned insertion vectors."""
    if (not isinstance(config.shift_start_layer, int)
            or not 0 <= config.shift_start_layer < config.n_layers):
        raise ValueError('shift_start_layer must index an existing layer')
    if config.shift_size < 1:
        raise ValueError('shift_size must be positive')
    if type(config.retain_input_slots) is not bool:
        raise ValueError('retain_input_slots must be Boolean')
    if config.shift_init not in ('copy', 'learned'):
        raise ValueError('shift_init must be copy or learned')
    if config.scratchpad_init not in ('normal', 'zero'):
        raise ValueError('scratchpad_init must be normal or zero')
    transitions = config.n_layers - 1 - config.shift_start_layer
    if config.shift_init == 'copy' or transitions == 0:
        return None
    count = 1 if config.shared_scratchpad else transitions
    slots = nn.Parameter(torch.empty(count, config.shift_size, config.d_model))
    nn.init.zeros_(slots) if config.scratchpad_init == 'zero' else nn.init.normal_(slots, std=0.02)
    return slots


def shift_states(x, valid, config, scratchpads, layer):
    """Append workspace, retaining all states or evicting the leftmost slots."""
    k = config.shift_size
    if k > x.shape[1] and not config.retain_input_slots:
        raise ValueError('shift_size exceeds sequence length')
    if config.shift_init == 'copy':
        # Copied slots carry gradients to the rightmost output. Its retained
        # occurrence also contributes when k < sequence length.
        fresh = x[:, -1:].expand(-1, k, -1)
    else:
        index = 0 if config.shared_scratchpad else layer - config.shift_start_layer
        fresh = scratchpads[index].unsqueeze(0).expand(x.shape[0], -1, -1)
    retained = x if config.retain_input_slots else x[:, k:]
    retained_valid = valid if config.retain_input_slots else valid[:, k:]
    shifted = torch.cat((retained, fresh), dim=1)
    validity = torch.cat((retained_valid, valid.new_ones((x.shape[0], k))), dim=1)
    return shifted, validity
