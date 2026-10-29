"""Shared transformer backbone returning selected hidden vectors."""

from abc import ABC, abstractmethod
from dataclasses import asdict, replace

import torch
from torch import nn

from .transformer_block import TransformerBlock


class Transformer(nn.Module, ABC):
    """Shared embeddings and blocks; concrete models implement their forward pass.

    Each model returns unnormalized [batch, selected_slots, d_model] vectors.
    No attention-mask policy, slot transitions, or readout policy lives here.
    """
    def __init__(self, config, vocab_size, token_factors=None):
        super().__init__()
        # Keep model behavior and saved metadata independent of caller edits.
        self.config = replace(config)
        c = self.config
        if min(c.n_layers, c.d_model, c.n_heads, c.d_ff) < 1:
            raise ValueError('Model dimensions must be positive')
        self.vocab_size = vocab_size
        self.extra_factor_embeddings = nn.ModuleList()
        if token_factors is None:
            self.register_buffer('token_factors', None)
            self.role_embedding = None
            self.embedding = nn.Embedding(vocab_size, c.d_model, padding_idx=0)
        else:
            factors = torch.as_tensor(token_factors)
            factor_error = ('token_factors must map every token to nonnegative integer '
                            'factor IDs, with all-zero PAD')
            if (factors.ndim != 2 or factors.shape[0] != vocab_size or factors.shape[1] < 2
                    or factors.numel() == 0 or factors.is_complex() or factors.dtype == torch.bool):
                raise ValueError(factor_error)
            # Check floating values before conversion can truncate them or
            # overflow the signed integer range used by embedding indices.
            if factors.is_floating_point() and (
                    not torch.isfinite(factors).all() or (factors != factors.trunc()).any()
                    or (factors >= 2**63).any()):
                raise ValueError(factor_error)
            factors = factors.to(dtype=torch.long)
            if (factors < 0).any() or factors[0].any():
                raise ValueError(factor_error)
            # The caller's tensor must not share storage with model state.
            factors = factors.clone()
            self.register_buffer('token_factors', factors)
            self.embedding = nn.Embedding(int(factors[:, 0].max()) + 1, c.d_model, padding_idx=0)
            self.role_embedding = nn.Embedding(int(factors[:, 1].max()) + 1, c.d_model, padding_idx=0)
            self.extra_factor_embeddings.extend(nn.Embedding(int(factors[:, i].max()) + 1,
                                                            c.d_model, padding_idx=0)
                                                for i in range(2, factors.shape[1]))
        self.blocks = nn.ModuleList([TransformerBlock(c.d_model, c.n_heads, c.d_ff,
                                                      c.dropout, c.position)
                                     for _ in range(c.n_layers)])

    def embed(self, tokens):
        """Embed input tokens and return their Boolean validity mask."""
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError('Expected a nonempty [batch, sequence] token tensor')
        valid = tokens.ne(0)
        if not valid[:, -1].all():
            raise ValueError('Use left padding; the final input token must be valid')
        if self.token_factors is None:
            x = self.embedding(tokens)
        else:
            if ((tokens < 0) | (tokens >= self.vocab_size)).any():
                raise IndexError('Token IDs must be in [0, vocab_size)')
            factors = self.token_factors[tokens]
            x = self.embedding(factors[..., 0]) + self.role_embedding(factors[..., 1])
            for i, embedding in enumerate(self.extra_factor_embeddings):
                x = x + embedding(factors[..., i + 2])
        return x, valid

    @abstractmethod
    def forward(self, tokens, trace=False):
        """Return model-specific readout vectors and, optionally, block traces."""
        raise NotImplementedError

    def specification(self):
        return asdict(self.config)
