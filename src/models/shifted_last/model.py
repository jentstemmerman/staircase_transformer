"""Shifted causal transformer with an explicit last readout."""

from ..common.base import Transformer
from ..common.shifted import initialize_shift_slots, shift_states
from ..common.readouts import LastSlotReadout


class ShiftedLastTransformer(Transformer):
    """Shift after non-final causal blocks and read the final rightmost slot."""

    def __init__(self, config, vocab_size, token_factors=None):
        if (config.architecture, config.readout) != ('shifted', 'last'):
            raise ValueError("ShiftedLastTransformer requires architecture='shifted', readout='last'")
        super().__init__(config, vocab_size, token_factors)
        c = self.config
        self.readout_slots = LastSlotReadout()
        self.scratchpads = initialize_shift_slots(c)

    def shift(self, x, valid, layer):
        return shift_states(x, valid, self.config, self.scratchpads, layer)

    def forward(self, tokens, trace=False):
        x, valid = self.embed(tokens)
        inputs, outputs = [], []
        for layer, block in enumerate(self.blocks):
            if trace:
                inputs.append(x)
            x = block(x, valid, causal=True)
            if trace:
                outputs.append(x)
            if self.config.shift_start_layer <= layer < len(self.blocks) - 1:
                x, valid = self.shift(x, valid, layer)
        selected = self.readout_slots(x)
        return (selected, {'inputs': inputs, 'outputs': outputs}) if trace else selected
