"""Residual vector quantization wrapper."""

from typing import Tuple

import torch
import torch.nn as nn
from vector_quantize_pytorch import ResidualVQ


class ResidualVectorQuantizer(nn.Module):
    """Thin wrapper over `vector_quantize_pytorch.ResidualVQ`.

    Exposes ``forward`` for encode-time quantization and
    ``get_output_from_indices`` for decode-from-indices reconstruction.
    """

    def __init__(
        self,
        hidden_dim: int,
        codebook_size: int = 1024,
        num_quantizers: int = 4,
        use_kmeans_init: bool = True,
        use_ema_update: bool = True,
        ema_decay: float = 0.8,
        threshold_ema_dead_code: int = 2,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.codebook_size = codebook_size
        self.num_quantizers = num_quantizers

        self.rvq = ResidualVQ(
            dim=hidden_dim,
            num_quantizers=num_quantizers,
            codebook_size=codebook_size,
            decay=ema_decay if use_ema_update else 0.0,
            kmeans_init=use_kmeans_init,
            kmeans_iters=100,
            threshold_ema_dead_code=threshold_ema_dead_code,
            use_cosine_sim=False,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``x`` of shape ``[B, T, hidden_dim]``.

        Returns:
            quantized: ``[B, T, hidden_dim]`` (sum of selected codewords).
            indices:   ``[B, T, num_quantizers]`` long.
        """
        quantized, indices, _ = self.rvq(x)
        return quantized, indices

    def get_output_from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Reconstruct the quantized vector from codebook indices."""
        return self.rvq.get_output_from_indices(indices)
