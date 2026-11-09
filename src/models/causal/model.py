"""Normal causal transformer with an explicit last-slot readout."""

from ..common.base import Transformer
from ..common.readouts import LastSlotReadout


class CausalTransformer(Transformer):
    """Retain the input slots at every block and return the final input slot."""

    def __init__(self, config, vocab_size, token_factors=None):
        if (config.architecture, config.readout) != ('causal', 'last'):
            raise ValueError("CausalTransformer requires architecture='causal', readout='last'")
        super().__init__(config, vocab_size, token_factors)
        self.readout_slots = LastSlotReadout()

    def forward(self, tokens, trace=False, return_states=False):
        """Optionally return (readout, final states) for dense language modeling."""
        x, valid = self.embed(tokens)
        inputs, outputs = [], []
        for block in self.blocks:
            if trace:
                inputs.append(x)
            x = block(x, valid, causal=True)
            if trace:
                outputs.append(x)
        selected = self.readout_slots(x)
        if return_states:
            selected = (selected, x)
        return (selected, {'inputs': inputs, 'outputs': outputs}) if trace else selected
