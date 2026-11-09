"""Optional compilation of tensor-only blocks; retain normal model/checkpoint APIs."""

import inspect

import torch

from .metrics import sequence_lengths


def _cache_budget(model, settings, lengths):
    """Finite room for lengths × train/eval/partial-batch/cache-priming modes."""
    distinct = len(set(lengths)) if lengths is not None else model.config.n_layers
    minimum = max(32, 8 * distinct + 8)
    limit = settings.get('compile_recompile_limit', minimum)
    accumulated = settings.get('compile_accumulated_recompile_limit', max(64, 2 * limit)
                               if type(limit) is int else 64)
    for name, value, lower, upper in (('compile_recompile_limit', limit, minimum, 4096),
                                      ('compile_accumulated_recompile_limit', accumulated,
                                       max(64, 2 * limit) if type(limit) is int else 64, 8192)):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f'{name} must be an integer in [{lower}, {upper}] for this model')
    return limit, accumulated, distinct


def _scoped_compiled_call(compiled, patches):
    # Dynamo's accumulated code-cache budget is not exposed through torch.compile.
    # Scope its config patch to one compiled call and restore globals even on error.
    # Study workers run models sequentially, never concurrently on another thread.
    def call(*args, **kwargs):
        with torch._dynamo.config.patch(patches):
            return compiled(*args, **kwargs)
    return call


def _supports_public_recompile_limit():
    return 'recompile_limit' in inspect.signature(torch.compile).parameters


def compile_transformer_blocks(model, settings, dtype=None, input_length=None):
    mode = settings.get('compile_mode')
    if mode is None:
        return {'enabled': False}
    if mode not in ('default', 'reduce-overhead', 'max-autotune', 'max-autotune-no-cudagraphs'):
        raise ValueError('Unknown training.compile_mode')
    backend = settings.get('compile_backend', 'inductor')
    if not isinstance(backend, str) or not backend:
        raise ValueError('compile_backend must name a PyTorch compiler backend')
    lengths = sequence_lengths(model, input_length) if input_length is not None else None
    limit, accumulated, distinct = _cache_budget(model, settings, lengths)
    # A completed model's many length/mode variants must not consume the next
    # model's budget. This setup boundary precedes any forward/backward call.
    torch.compiler.reset()
    public_limit = _supports_public_recompile_limit()
    dynamo_config = torch._dynamo.config
    specific_key = 'recompile_limit' if hasattr(dynamo_config, 'recompile_limit') else 'cache_size_limit'
    accumulated_key = ('accumulated_recompile_limit' if hasattr(dynamo_config, 'accumulated_recompile_limit')
                       else 'accumulated_cache_size_limit')
    patches = {accumulated_key: accumulated}
    if not public_limit:
        patches[specific_key] = limit
    device = next(model.parameters()).device
    if lengths is not None:
        for block, length in zip(model.transformer.blocks, lengths):
            # Prime derived constants without running the model or drawing RNG.
            block._causal_mask(length, device)
            if block.position == 'rope':
                block._rotary_tables(torch.empty(length, block.head_dim, device=device,
                                                 dtype=dtype or next(block.parameters()).dtype))
    for block in model.transformer.blocks:
        # In-place Module.compile preserves checkpoint names, unlike wrapping
        # the entire model in an OptimizedModule. Eager input checks, staircase
        # histories, SIGReg's checkpointed RNG and the optimizer stay outside.
        options = dict(backend=backend, mode=mode, fullgraph=True, dynamic=False)
        if public_limit:
            options['recompile_limit'] = limit
        block.compile(**options)
        block._compiled_call_impl = _scoped_compiled_call(block._compiled_call_impl, patches)
    return {'enabled': True, 'mode': mode, 'backend': backend,
            'scope': 'transformer_blocks', 'fullgraph': True, 'dynamic': False,
            'cache_policy': {'reset_at_model_boundary': True, 'distinct_block_lengths': distinct,
                             'recompile_limit': limit, 'accumulated_recompile_limit': accumulated,
                             'scope': 'compiled_block_calls', 'public_recompile_limit': public_limit,
                             'maximum_recompile_limit': 4096,
                             'maximum_accumulated_recompile_limit': 8192}}


def begin_compiled_step(metadata, device):
    if metadata['enabled'] and device.type == 'cuda':
        torch.compiler.cudagraph_mark_step_begin()
