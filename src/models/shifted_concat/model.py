"""Shifted causal transformer with an explicit concat readout."""

from ..common.base import Transformer
from ..common.shifted import initialize_shift_slots, shift_states
from .readout import ConcatReadoutSlots


class ShiftedConcatTransformer(Transformer):
    """Read every added slot's last state, including states saved before eviction.

    History belongs to this forward pass. Shifts follow non-final causal blocks;
    surviving added slots are read after the final block. With retained inputs,
    transitions append only and every added slot survives to the final block.
    """

    def __init__(self, config, vocab_size, token_factors=None):
        if (config.architecture, config.readout) != ('shifted', 'concat'):
            raise ValueError("ShiftedConcatTransformer requires architecture='shifted', readout='concat'")
        super().__init__(config, vocab_size, token_factors)
        c = self.config
        self.readout_slots = ConcatReadoutSlots('concat', 'shifted', c.n_layers, c.shift_size,
                                               c.shift_start_layer, c.retain_input_slots)
        self.scratchpads = initialize_shift_slots(c)

    def shift(self, x, valid, layer):
        return shift_states(x, valid, self.config, self.scratchpads, layer)

    def forward(self, tokens, trace=False, return_states=False):
        """Optionally return (readout, final states) without retaining a trace."""
        x, valid = self.embed(tokens)
        inputs, outputs = [], []
        history = self.readout_slots.new_history()
        for layer, block in enumerate(self.blocks):
            if trace:
                inputs.append(x)
            x = block(x, valid, causal=True)
            if trace:
                outputs.append(x)
            if self.config.shift_start_layer <= layer < len(self.blocks) - 1:
                history.before_shift(x, self.config.shift_size)
                x, valid = self.shift(x, valid, layer)
        selected = self.readout_slots(x, history)
        if return_states:
            selected = (selected, x)
        return (selected, {'inputs': inputs, 'outputs': outputs}) if trace else selected
