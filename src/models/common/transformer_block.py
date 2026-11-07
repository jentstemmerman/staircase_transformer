import torch
from torch import nn
from torch.nn import functional as F


def rotary_tables(n, d, device, dtype):
    """Constant tables for current computational slots, with historical numerics."""
    freq = torch.exp(-torch.arange(0, d, 2, device=device, dtype=torch.float32)
                     * (torch.log(torch.tensor(10000.0, device=device)) / d))
    angles = torch.arange(n, device=device, dtype=torch.float32)[:, None] * freq
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotary(x, tables=None):
    """RoPE uses current slots, independently of a state's original token index."""
    cos, sin = tables if tables is not None else rotary_tables(
        x.shape[-2], x.shape[-1], x.device, x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0, position='none'):
        super().__init__()
        if d_model % n_heads or (position == 'rope' and (d_model // n_heads) % 2):
            raise ValueError('Head dimension must divide width and be even for RoPE')
        if position not in ('none', 'rope'):
            raise ValueError('position must be none or rope')
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.position, self.dropout = position, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        
        # the following is equivalent to:
        #self.q = nn.Linear(d_model, d_model)
        #self.k = nn.Linear(d_model, d_model)
        #self.v = nn.Linear(d_model, d_model)
        
        self.qkv = nn.Linear(d_model, 3 * d_model)
        
        self.proj = nn.Linear(d_model, d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.residual_dropout = nn.Dropout(dropout)
        # Derived constants only: no checkpoint entries, parameters or RNG use.
        # Keep one shape/device/dtype per block to bound cache memory.
        self._rope_cache = None
        self._causal_cache = None

    def _apply(self, fn, recurse=True):
        # Drop derived tensors when moving/casting the model.
        self._rope_cache = self._causal_cache = None
        return super()._apply(fn, recurse)

    def _rotary_tables(self, x):
        key = (x.shape[-2], x.shape[-1], x.device, x.dtype)
        if self._rope_cache is None or self._rope_cache[0] != key:
            self._rope_cache = (key, rotary_tables(*key))
        return self._rope_cache[1]

    def _causal_mask(self, n, device):
        key = (n, device)
        if self._causal_cache is None or self._causal_cache[0] != key:
            self._causal_cache = (key, torch.ones(n, n, dtype=torch.bool, device=device).tril())
        return self._causal_cache[1]

    def forward(self, x, valid=None, causal=True):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, self.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if self.position == 'rope':
            tables = self._rotary_tables(q)
            q, k = rotary(q, tables), rotary(k, tables)
        mask = None
        # SDPA Boolean True means an allowed attention connection.
        if valid is not None:
            mask = valid[:, None, None, :].expand(b, 1, n, n)
            if causal:
                mask = mask & self._causal_mask(n, x.device)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0,
                                           is_causal=causal and mask is None)
        x = x + self.residual_dropout(self.proj(y.transpose(1, 2).reshape(b, n, d)))
        x = x + self.residual_dropout(self.ff(self.norm2(x)))
        if valid is not None:
            x = x * valid.unsqueeze(-1)
        return x
