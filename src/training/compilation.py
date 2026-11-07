"""Optional compilation of tensor-only blocks; retain normal model/checkpoint APIs."""

import torch

from .metrics import sequence_positions


def compile_transformer_blocks(model, settings, dtype=None, input_length=None):
    mode = settings.get('compile_mode')
    if mode is None:
        return {'enabled': False}
    if mode not in ('default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'):
        raise ValueError('Unknown training.compile_mode')
    backend = settings.get('compile_backend', 'inductor')
    if not isinstance(backend, str) or not backend:
        raise ValueError('compile_backend must name a PyTorch compiler backend')
    length = input_length
    device = next(model.parameters()).device
    if length is not None:
        length = sequence_positions(model, length)
        for block in model.transformer.blocks:
            # Prime derived constants without running the model or drawing RNG.
            block._causal_mask(length, device)
            if block.position == 'rope':
                block._rotary_tables(torch.empty(length, block.head_dim, device=device,
                                                 dtype=dtype or next(block.parameters()).dtype))
    for block in model.transformer.blocks:
        # In-place Module.compile preserves checkpoint names, unlike wrapping
        # the entire model in an OptimizedModule. Eager input checks, staircase
        # histories, SIGReg's checkpointed RNG and the optimizer stay outside.
        block.compile(backend=backend, mode=mode, fullgraph=True, dynamic=False)
    return {'enabled': True, 'mode': mode, 'backend': backend,
            'scope': 'transformer_blocks', 'fullgraph': True, 'dynamic': False}


def begin_compiled_step(metadata, device):
    if metadata['enabled'] and device.type == 'cuda':
        torch.compiler.cudagraph_mark_step_begin()
