"""Shared model configuration and historical checkpoint defaults."""

from dataclasses import dataclass

@dataclass
class ModelConfig:
    architecture: str = 'shifted'
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 1024
    n_layers: int = 8
    dropout: float = 0.0
    position: str = 'none'
    scratchpad_tokens: int = 8
    shift_size: int = 1
    shift_init: str = 'copy'
    # Append workspace without evicting original or earlier workspace slots.
    # False preserves historical sliding-window configurations/checkpoints.
    retain_input_slots: bool = False
    # Zero-based first block after which a shift is allowed.
    shift_start_layer: int = 0
    readout: str = 'last'
    readout_init: str = 'random'
    classifier_head: str = 'linear'
    # Zero selects d_model for the MLP hidden width.
    classifier_hidden_dim: int = 0
    shared_scratchpad: bool = False
    scratchpad_init: str = 'normal'

    @classmethod
    def from_checkpoint(cls, config):
        # Checkpoints predating shift_init always inserted learned parameters.
        return cls(**{'shift_init': 'learned', 'retain_input_slots': False, **config})


