"""Inference-only tokenizer: Encoder + Residual VQ + Decoder."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .decoder import Decoder
from .encoder import Encoder
from .rvq import ResidualVectorQuantizer


def _apply_dof_mask(x: torch.Tensor, dof_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if dof_mask is None:
        return x
    return x.nan_to_num(nan=0.0) * dof_mask.float()


def _apply_padding_mask(x: torch.Tensor, padding_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if padding_mask is None:
        return x
    return x * padding_mask.unsqueeze(-1).float()


class InferenceTokenizerModel(nn.Module):
    """Inference-only model holding Encoder + RVQ + Decoder.

    Constructed from the ``architecture`` dict embedded in the released
    checkpoint. No training-time augmentations or auxiliary heads.
    """

    REQUIRED_TOP_KEYS = (
        "action_dim",
        "hidden_dim",
        "compression_ratio",
        "max_robot_types",
        "max_chunk_length",
        "encoder",
        "decoder",
        "rvq",
    )

    def __init__(self, architecture: Dict[str, Any]):
        super().__init__()
        for key in self.REQUIRED_TOP_KEYS:
            if key not in architecture:
                raise KeyError(f"architecture is missing required key '{key}'")

        self.action_dim = int(architecture["action_dim"])
        self.hidden_dim = int(architecture["hidden_dim"])
        self.compression_ratio = int(architecture["compression_ratio"])
        self.max_robot_types = int(architecture["max_robot_types"])
        self.max_chunk_length = int(architecture["max_chunk_length"])

        max_latents = (self.max_chunk_length + self.compression_ratio - 1) // self.compression_ratio

        enc = architecture["encoder"]
        dec = architecture["decoder"]
        rvq = architecture["rvq"]

        self.encoder = Encoder(
            input_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
            num_heads=int(enc["num_heads"]),
            num_layers=int(enc["num_layers"]),
            dropout=float(enc.get("dropout", 0.0)),
            compression_ratio=self.compression_ratio,
            max_latents=max_latents,
            action_dim=self.action_dim,
            num_robot_types=self.max_robot_types,
        )

        self.decoder = Decoder(
            output_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
            num_heads=int(dec["num_heads"]),
            num_layers=int(dec["num_layers"]),
            dropout=float(dec.get("dropout", 0.0)),
            compression_ratio=self.compression_ratio,
            max_seq_len=self.max_chunk_length,
            num_robot_types=self.max_robot_types,
        )

        self.rvq = ResidualVectorQuantizer(
            hidden_dim=self.hidden_dim,
            codebook_size=int(rvq["codebook_size"]),
            num_quantizers=int(rvq["num_quantizers"]),
            use_kmeans_init=bool(rvq.get("use_kmeans_init", True)),
            use_ema_update=bool(rvq.get("use_ema_update", True)),
            ema_decay=float(rvq.get("ema_decay", 0.8)),
            threshold_ema_dead_code=int(rvq.get("threshold_ema_dead_code", 2)),
        )

    @torch.no_grad()
    def encode(
        self,
        normalized_delta: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        obs_state: Optional[torch.Tensor] = None,
        robot_type_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode normalized delta actions into discrete indices.

        Args:
            normalized_delta: ``[B, T, action_dim]`` in roughly ``[-1, 1]``.
            padding_mask: ``[B, T]`` bool, ``True`` = valid step.
            obs_state: ``[B, 1, action_dim]`` normalized reference frame.
            robot_type_id: ``[B]`` long.

        Returns:
            ``{'indices', 'quantized_features', 'continuous_features',
            'target_length'}``.
        """
        if obs_state is not None:
            obs_state = obs_state.nan_to_num(nan=0.0)
        continuous = self.encoder(normalized_delta, padding_mask, obs_state, robot_type_id)
        quantized, indices = self.rvq(continuous)
        return {
            "indices": indices,
            "quantized_features": quantized,
            "continuous_features": continuous,
            "target_length": normalized_delta.shape[1],
        }

    @torch.no_grad()
    def decode(
        self,
        quantized_features: torch.Tensor,
        target_length: int,
        dof_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        obs_state: Optional[torch.Tensor] = None,
        robot_type_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode quantized features into a normalized delta action sequence."""
        if obs_state is not None:
            obs_state = obs_state.nan_to_num(nan=0.0)
        out = self.decoder(
            quantized_features,
            target_length=target_length,
            dof_mask=dof_mask,
            obs_state=obs_state,
            robot_type_id=robot_type_id,
        )
        out = _apply_padding_mask(out, padding_mask)
        out = _apply_dof_mask(out, dof_mask)
        return out

    @torch.no_grad()
    def decode_from_indices(
        self,
        indices: torch.Tensor,
        target_length: int,
        dof_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        obs_state: Optional[torch.Tensor] = None,
        robot_type_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Look up codewords by indices and decode."""
        quantized = self.rvq.get_output_from_indices(indices)
        return self.decode(
            quantized,
            target_length=target_length,
            dof_mask=dof_mask,
            padding_mask=padding_mask,
            obs_state=obs_state,
            robot_type_id=robot_type_id,
        )
