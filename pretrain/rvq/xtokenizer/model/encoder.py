"""Cross-attention temporal compression encoder."""

from typing import Optional

import torch
import torch.nn as nn

from .position_encoding import RoPEPositionalEncoding


class Encoder(nn.Module):
    """Compress a variable-length action sequence into a fixed number of latents.

    Pipeline:
        1. project input to hidden dim
        2. add robot-type embedding (optional)
        3. apply self-attention over the action sequence
        4. optionally cross-attend to a single observation-state frame
        5. cross-attend learnable latent queries to the encoded sequence
        6. FFN refine the latents

    Output length is ``ceil(T / compression_ratio)``, supporting any input length
    up to ``max_latents * compression_ratio``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        compression_ratio: int = 8,
        max_latents: int = 32,
        action_dim: int = 46,
        num_robot_types: int = 1024,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.compression_ratio = compression_ratio
        self.max_latents = max_latents
        self.action_dim = action_dim

        self.robot_type_embedding = nn.Embedding(num_robot_types, hidden_dim)

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.latent_queries = nn.Embedding(max_latents, hidden_dim)

        self.input_pos_encoding = RoPEPositionalEncoding(hidden_dim)
        self.query_pos_encoding = RoPEPositionalEncoding(hidden_dim)

        self_attn_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.self_attention = nn.TransformerEncoder(self_attn_layer, num_layers=num_layers)

        self.obs_proj = nn.Linear(action_dim, hidden_dim)
        self.obs_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.obs_norm = nn.LayerNorm(hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        obs_state: Optional[torch.Tensor] = None,
        robot_type_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode actions into latent tokens.

        Args:
            x: ``[B, T, input_dim]`` (normalized delta action).
            padding_mask: ``[B, T]`` bool, ``True`` = valid time step.
            obs_state: ``[B, 1, action_dim]`` normalized absolute reference frame.
            robot_type_id: ``[B]`` long, indexes into ``robot_type_embedding``.

        Returns:
            ``[B, ceil(T / compression_ratio), hidden_dim]``.
        """
        B, T, _ = x.shape
        num_latents = (T + self.compression_ratio - 1) // self.compression_ratio

        x = self.input_proj(x)

        if robot_type_id is not None:
            robot_embed = self.robot_type_embedding(robot_type_id)
            x = x + robot_embed.unsqueeze(1)

        x = self.input_pos_encoding(x)

        attn_mask = ~padding_mask if padding_mask is not None else None
        x = self.self_attention(x, src_key_padding_mask=attn_mask)

        if obs_state is not None:
            obs_feat = self.obs_proj(obs_state)
            obs_out, _ = self.obs_cross_attn(query=x, key=obs_feat, value=obs_feat)
            x = self.obs_norm(x + obs_out)

        query_indices = torch.arange(num_latents, device=x.device)
        queries = self.latent_queries(query_indices)
        queries = queries.unsqueeze(0).expand(B, -1, -1)
        queries = self.query_pos_encoding(queries)

        cross_out, _ = self.cross_attn(
            query=queries, key=x, value=x, key_padding_mask=attn_mask
        )
        queries = self.cross_norm(queries + cross_out)

        ffn_out = self.ffn(queries)
        latents = self.ffn_norm(queries + ffn_out)
        return latents
