from dataclasses import asdict, dataclass

import torch
from torch import nn

from .transformer_block import TransformerBlock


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
    shared_scratchpad: bool = False
    scratchpad_init: str = 'normal'

    @classmethod
    def from_checkpoint(cls, config):
        # Checkpoints predating shift_init always inserted learned parameters.
        return cls(**{'shift_init': 'learned', **config})


class TransformerClassifier(nn.Module):
    """Four readouts over the same pre-norm SDPA transformer block.

    Padding is on the left. SCT shifts both states and validity masks, and never
    shifts after its final block. trace=True retains differentiable block outputs.
    """
    def __init__(self, config, vocab_size, num_classes, token_factors=None):
        super().__init__()
        self.config = config
        c = config
        if c.architecture not in ('causal', 'scratchpad', 'shifted', 'bidirectional'):
            raise ValueError('Unknown architecture')
        if min(c.n_layers, c.d_model, c.n_heads, c.d_ff, c.shift_size) < 1:
            raise ValueError('Model dimensions and shift size must be positive')
        if c.architecture == 'scratchpad' and c.scratchpad_tokens < 1:
            raise ValueError('The scratchpad baseline needs at least one scratchpad')
        if c.scratchpad_init not in ('normal', 'zero'):
            raise ValueError('scratchpad_init must be normal or zero')
        if c.shift_init not in ('copy', 'learned'):
            raise ValueError('shift_init must be copy or learned')
        self.vocab_size = vocab_size
        self.extra_factor_embeddings = nn.ModuleList()
        if token_factors is None:
            self.register_buffer('token_factors', None)
            self.role_embedding = None
            self.embedding = nn.Embedding(vocab_size, c.d_model, padding_idx=0)
        else:
            factors = torch.as_tensor(token_factors, dtype=torch.long)
            if (factors.ndim != 2 or factors.shape[0] != vocab_size or factors.shape[1] < 2
                    or factors.min() < 0 or factors[0].any()):
                raise ValueError('token_factors must map every token to nonnegative factor IDs, with all-zero PAD')
            self.register_buffer('token_factors', factors)
            self.embedding = nn.Embedding(int(factors[:, 0].max()) + 1, c.d_model, padding_idx=0)
            self.role_embedding = nn.Embedding(int(factors[:, 1].max()) + 1, c.d_model, padding_idx=0)
            self.extra_factor_embeddings.extend(nn.Embedding(int(factors[:, i].max()) + 1,
                                                            c.d_model, padding_idx=0)
                                                for i in range(2, factors.shape[1]))
        self.blocks = nn.ModuleList([TransformerBlock(c.d_model, c.n_heads, c.d_ff,
                                                      c.dropout, c.position)
                                     for _ in range(c.n_layers)])
        self.scratchpads = None
        self.readout = None
        if c.architecture == 'shifted' and c.n_layers > 1 and c.shift_init == 'learned':
            count = 1 if c.shared_scratchpad else c.n_layers - 1
            self.scratchpads = nn.Parameter(torch.empty(count, c.shift_size, c.d_model))
        elif c.architecture == 'scratchpad':
            self.scratchpads = nn.Parameter(torch.empty(1, c.scratchpad_tokens, c.d_model))
        elif c.architecture == 'bidirectional':
            self.readout = nn.Parameter(torch.empty(1, 1, c.d_model))
        for p in (self.scratchpads, self.readout):
            if p is not None:
                nn.init.zeros_(p) if c.scratchpad_init == 'zero' else nn.init.normal_(p, std=0.02)
        self.final_norm = nn.LayerNorm(c.d_model)
        self.classifier = nn.Linear(c.d_model, num_classes)

    def shift(self, x, valid, layer):
        k = self.config.shift_size
        if k > x.shape[1]:
            raise ValueError('shift_size exceeds sequence length')
        if self.config.shift_init == 'copy':
            # Every added slot inherits the previous rightmost output, with
            # gradients through both the retained and appended occurrences.
            fresh = x[:, -1:].expand(-1, k, -1)
        else:
            index = 0 if self.config.shared_scratchpad else layer
            fresh = self.scratchpads[index].unsqueeze(0).expand(x.shape[0], -1, -1)
        x = torch.cat((x[:, k:], fresh), dim=1)
        valid = torch.cat((valid[:, k:], valid.new_ones((x.shape[0], k))), dim=1)
        return x, valid

    def forward(self, tokens, trace=False):
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError('Expected a nonempty [batch, sequence] token tensor')
        valid = tokens.ne(0)
        if not valid[:, -1].all():
            raise ValueError('Use left padding; the final input token must be valid')
        if self.token_factors is None:
            x = self.embedding(tokens)
        else:
            factors = self.token_factors[tokens]
            x = self.embedding(factors[..., 0]) + self.role_embedding(factors[..., 1])
            for i, embedding in enumerate(self.extra_factor_embeddings):
                x = x + embedding(factors[..., i + 2])
        c = self.config
        extra = self.scratchpads[0:1] if c.architecture == 'scratchpad' else self.readout
        if extra is not None:
            extra = extra.expand(x.shape[0], -1, -1)
            x = torch.cat((x, extra), 1)
            valid = torch.cat((valid, valid.new_ones(extra.shape[:2])), 1)
        states, inputs = [], []
        for layer, block in enumerate(self.blocks):
            if trace:
                inputs.append(x)
            x = block(x, valid, causal=c.architecture != 'bidirectional')
            if trace:
                states.append(x)
            if c.architecture == 'shifted' and layer < c.n_layers - 1:
                x, valid = self.shift(x, valid, layer)
        logits = self.classifier(self.final_norm(x[:, -1]))
        return (logits, {'inputs': inputs, 'outputs': states}) if trace else logits

    def specification(self):
        return asdict(self.config)
