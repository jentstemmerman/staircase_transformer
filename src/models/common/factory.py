"""Explicit model and readout selection for configuration-driven callers."""


def build_readout(config):
    from .readouts import LastSlotReadout
    from ..shifted_concat.readout import ConcatReadoutSlots

    if config.readout == 'concat':
        return ConcatReadoutSlots('concat', config.architecture, config.n_layers, config.shift_size,
                                 config.shift_start_layer, config.retain_input_slots)
    if config.readout == 'last':
        return LastSlotReadout()
    raise ValueError('readout must be last or concat')


def build_transformer(config, vocab_size, token_factors=None):
    from ..causal import CausalTransformer
    from ..shifted_last import ShiftedLastTransformer
    from ..shifted_concat import ShiftedConcatTransformer
    from ..baselines.scratchpad import ScratchpadTransformer
    from ..baselines.bidirectional import BidirectionalTransformer

    variants = {
        ('causal', 'last'): CausalTransformer,
        ('shifted', 'last'): ShiftedLastTransformer,
        ('shifted', 'concat'): ShiftedConcatTransformer,
        ('scratchpad', 'last'): ScratchpadTransformer,
        ('bidirectional', 'last'): BidirectionalTransformer,
    }
    model_class = variants.get((config.architecture, config.readout))
    if model_class is None:
        raise ValueError('Unsupported architecture/readout combination')
    return model_class(config, vocab_size, token_factors)
