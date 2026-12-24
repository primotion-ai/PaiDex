"""Cross-attention decoder reconstructing actions from latent tokens."""

from typing import Optional

import torch
import torch.nn as nn

from .position_encoding import RoPEPositionalEncoding


class Decoder(nn.Module):
    """Recover an action sequence of arbitrary length from a latent code.

    Position queries (one per output time step) cross-attend to the latents,
    optionally absorb robot-type and observation-state conditioning, then go
    through self-attention refinement and a linear projection back to action
    space.
    """

    def __init__(
        self,
        output_dim: int,
        hidden_dim: int,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        compression_ratio: int = 8,
        max_seq_len: int = 256,
        num_robot_types: int = 1024,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.compression_ratio = compression_ratio
        self.max_seq_len = max_seq_len

        self.robot_type_embedding = nn.Embedding(num_robot_types, hidden_dim)
        self.position_queries = nn.Embedding(max_seq_len, hidden_dim)

        self.pos_encoding = RoPEPositionalEncoding(hidden_dim)
        self.latent_pos_encoding = RoPEPositionalEncoding(hidden_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)

        self.obs_proj = nn.Linear(output_dim, hidden_dim)
        self.obs_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.obs_norm = nn.LayerNorm(hidden_dim)

        self_attn_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.self_attention = nn.TransformerEncoder(self_attn_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        latents: torch.Tensor,
        target_length: Optional[int] = None,
        dof_mask: Optional[torch.Tensor] = None,
        obs_state: Optional[torch.Tensor] = None,
        robot_type_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode latents back to an action sequence.

        Args:
            latents: ``[B, num_latents, hidden_dim]``.
            target_length: desired output length; defaults to
                ``num_latents * compression_ratio``.
            dof_mask: ``[B, T, output_dim]`` zero-mask for inactive DOFs.
            obs_state: ``[B, 1, output_dim]`` reference frame (optional).
            robot_type_id: ``[B]`` (optional).

        Returns:
            ``[B, target_length, output_dim]``.
        """
        B, num_latents, _ = latents.shape
        if target_length is None:
            target_length = num_latents * self.compression_ratio

        latents = self.latent_pos_encoding(latents)

        pos_indices = torch.arange(target_length, device=latents.device)
        queries = self.position_queries(pos_indices)
        queries = queries.unsqueeze(0).expand(B, -1, -1)
        queries = self.pos_encoding(queries)

        if robot_type_id is not None:
            robot_embed = self.robot_type_embedding(robot_type_id)
            queries = queries + robot_embed.unsqueeze(1)

        cross_out, _ = self.cross_attn(query=queries, key=latents, value=latents)
        x = self.cross_norm(queries + cross_out)

        if obs_state is not None:
            obs_feat = self.obs_proj(obs_state)
            obs_out, _ = self.obs_cross_attn(query=x, key=obs_feat, value=obs_feat)
            x = self.obs_norm(x + obs_out)

        x = self.self_attention(x)
        output = self.output_proj(x)

        if dof_mask is not None:
            output = output * dof_mask.float()
        return output
