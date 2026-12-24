"""Rotary Position Embedding (RoPE)."""

import torch
import torch.nn as nn


class RoPEPositionalEncoding(nn.Module):
    """Rotary Position Embedding applied to the full feature axis.

    Caches cos/sin tables up to `max_seq_len`; rebuilds the cache lazily when a
    longer sequence is encountered.
    """

    def __init__(self, hidden_dim: int, max_seq_len: int = 1024, base: float = 10000.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, hidden_dim, 2).float() / hidden_dim))
        self.register_buffer("inv_freq", inv_freq)
        self._init_cache(max_seq_len)

    def _init_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, :, :])
        self.max_seq_len = max(self.max_seq_len, seq_len)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to `x` of shape ``[B, T, hidden_dim]``."""
        seq_len = x.shape[1]
        if seq_len > self.max_seq_len:
            self._init_cache(seq_len)
        cos = self.cos_cached[:, :seq_len, :].to(x.device)
        sin = self.sin_cached[:, :seq_len, :].to(x.device)
        return x * cos + self._rotate_half(x) * sin
