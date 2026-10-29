"""Explicit bidirectional baseline with a final-slot feature readout."""

import torch
from torch import nn

from ..common.base import Transformer
from ..common.readouts import LastSlotReadout


class BidirectionalTransformer(Transformer):
    def __init__(self, config, vocab_size, token_factors=None):
        if (config.architecture, config.readout) != ('bidirectional', 'last'):
            raise ValueError("BidirectionalTransformer requires architecture='bidirectional', readout='last'")
        if config.scratchpad_init not in ('normal', 'zero'):
            raise ValueError('scratchpad_init must be normal or zero')
        super().__init__(config, vocab_size, token_factors)
        c = self.config
        self.readout_slots = LastSlotReadout()
        self.readout = nn.Parameter(torch.empty(1, 1, c.d_model))
        nn.init.zeros_(self.readout) if c.scratchpad_init == 'zero' else nn.init.normal_(self.readout, std=0.02)

    def forward(self, tokens, trace=False):
        x, valid = self.embed(tokens)
        extra = self.readout.expand(x.shape[0], -1, -1)
        x = torch.cat((x, extra), dim=1)
        valid = torch.cat((valid, valid.new_ones(extra.shape[:2])), dim=1)
        inputs, outputs = [], []
        for block in self.blocks:
            if trace:
                inputs.append(x)
            x = block(x, valid, causal=False)
            if trace:
                outputs.append(x)
        selected = self.readout_slots(x)
        return (selected, {'inputs': inputs, 'outputs': outputs}) if trace else selected
