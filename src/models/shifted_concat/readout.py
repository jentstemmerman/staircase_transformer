"""Concatenated added-slot readout and differentiable eviction history."""

import torch

from torch import nn


class AddedSlotHistory:
    """Keep evicted added states, in insertion order, with their gradients.

    Surviving slots are read after the final block. Evicted slots are read after
    their last block, immediately before removal. Original input slots are never
    included. Each forward pass owns its history; nothing persists between calls.

    Call before_shift on block outputs immediately before each shift inserts new
    slots, then finish on the final block outputs. Without insertions, finish
    returns an empty selection with shape [batch, 0, width].
    """

    def __init__(self, retain_input_slots=False):
        self.retain_input_slots = retain_input_slots
        self.surviving = 0
        self.evicted = []

    def before_shift(self, states, shift_size):
        if self.retain_input_slots:
            self.surviving += shift_size
            return
        length = states.shape[1]
        if shift_size > length:
            raise ValueError('shift_size exceeds sequence length')
        first_added = length - self.surviving
        if first_added < shift_size:
            self.evicted.append(states[:, first_added:shift_size])
        self.surviving = min(length, self.surviving + shift_size)

    def finish(self, states):
        surviving = states[:, -self.surviving:] if self.surviving else states[:, :0]
        return torch.cat([*self.evicted, surviving], dim=1)


class ConcatReadoutSlots(nn.Module):
    """Collect each added slot's last processed state in insertion order."""

    def __init__(self, mode, architecture, n_layers, shift_size, shift_start_layer=0,
                 retain_input_slots=False):
        if mode != 'concat':
            raise ValueError("ConcatReadoutSlots requires mode='concat'")
        super().__init__()
        if architecture != 'shifted' or n_layers < 2:
            raise ValueError('concat readout requires shifted architecture with at least two layers')
        if shift_size < 1:
            raise ValueError('shift_size must be positive')
        self.mode = mode
        if type(retain_input_slots) is not bool:
            raise ValueError('retain_input_slots must be Boolean')
        self.retain_input_slots = retain_input_slots
        if not 0 <= shift_start_layer < n_layers - 1:
            raise ValueError('concat readout requires at least one shift')
        self.num_slots = (n_layers - 1 - shift_start_layer) * shift_size

    def new_history(self):
        return AddedSlotHistory(self.retain_input_slots)

    def forward(self, states, history=None):
        slots = history.finish(states)
        if slots.shape[1] != self.num_slots:
            raise RuntimeError('Added-slot history does not match configured readout size')
        return slots
