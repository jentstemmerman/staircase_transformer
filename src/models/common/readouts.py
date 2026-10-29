"""Reusable selection of the rightmost hidden vector."""

from torch import nn


class LastSlotReadout(nn.Module):
    """Return [batch, 1, width] without normalization or projection."""

    num_slots = 1

    def forward(self, states):
        return states[:, -1:]
