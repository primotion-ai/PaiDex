"""Phoenix EMA DINO backbone features and trainable Qwen input projection."""
from pathlib import Path
import os
import sys

import torch
from torch import nn


class FrozenPhoenixEncoder(nn.Module):
    """Match Phoenix-MWA output_source=backbone; never instantiate its adapter."""

    def __init__(self, config):
        super().__init__()
        if config.get('output_source') != 'backbone' or config.get('image_size') not in (256,448):
            raise ValueError('Phoenix requires backbone-only, 256px or 448px input')
        self.image_size = int(config['image_size'])
        self.normalization_dtype = config.get('normalization_dtype', 'float32')
        source = Path(os.environ.get('PAIDEX_PHOENIX_SOURCE', config['source_root'])).resolve()
        dino_root = source / 'src/wam/third_party/dino_runtime/dinov3'
        if not (dino_root / 'dinov3/hub/backbones.py').is_file():
            raise FileNotFoundError(f'Missing bundled DINO source: {dino_root}')
        for name, module in tuple(sys.modules.items()):
            if name == 'dinov3' or name.startswith('dinov3.'):
                filename = getattr(module, '__file__', None)
                if filename and not Path(filename).resolve().is_relative_to(dino_root):
                    raise RuntimeError(f'Conflicting DINO import: {filename}')
        sys.path.insert(0, str(dino_root))
        from dinov3.hub.backbones import dinov3_vitl16
        checkpoint = Path(os.environ.get('PAIDEX_PHOENIX_CHECKPOINT', config['checkpoint_path']))
        payload = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
        kind=config.get('checkpoint_format','phoenix_ema')
        if kind=='vggt_backbone':
            state=payload
            for key in ('state_dict','model','module'):
                if isinstance(state.get(key),dict) and state[key]:
                    state=state[key];break
            prefix='aggregator.patch_embed.'
        elif kind=='phoenix_ema':
            state=payload.get('training_model',payload)['ema_student'];prefix='dino.'
        else:raise ValueError('Unknown visual initializer format')
        dino_state={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        if not dino_state:
            raise ValueError('Checkpoint has no ema_student.dino.* weights')
        self.dino = dinov3_vitl16(pretrained=False)
        self.dino.load_state_dict(dino_state, strict=True)
        self.checkpoint_step = payload.get('step')
        self.compute_dtype = getattr(torch, config.get('dtype', 'bfloat16'))
        self.dino.to(dtype=self.compute_dtype)
        self.microbatch_size = int(config.get('microbatch_size', 4))
        if self.microbatch_size < 1:
            raise ValueError('Phoenix microbatch_size must be positive')
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, pixels):
        if pixels.ndim != 4 or pixels.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f'Phoenix expects current-frame RGB [B,3,{self.image_size},{self.image_size}] in [0,1]')
        # Normalize exactly once, matching StudentVideoEncoder._dino_features.
        normalization_dtype = self.compute_dtype if self.normalization_dtype == 'encoder' else torch.float32
        normalized = (pixels.to(normalization_dtype) - self.mean.to(normalization_dtype)) / self.std.to(normalization_dtype)
        dtype = next(self.dino.parameters()).dtype
        tokens = []
        for part in normalized.split(self.microbatch_size):
            with torch.autocast(part.device.type, dtype=dtype, enabled=dtype in (torch.float16, torch.bfloat16)):
                tokens.append(self.dino.forward_features(part.to(dtype))['x_norm_patchtokens'])
        result = torch.cat(tokens)
        if result.shape[1:] != ((self.image_size // 16)**2, 1024):
            raise RuntimeError(f'Unexpected Phoenix features: {tuple(result.shape)}')
        return result


class PhoenixMLPProjector(nn.Module):
    """Per-patch mapping preserves all 16x16 Phoenix spatial tokens."""

    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.LayerNorm(1024)
        self.fc1 = nn.Linear(1024, hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (256, 1024):
            raise ValueError('Projector expects Phoenix raster patches [B,256,1024]')
        return self.fc2(self.act(self.fc1(self.norm(features))))


def build_projector(hidden_size):
    return PhoenixMLPProjector(hidden_size)


def project_phoenix_inputs(backbone, encoder, projector, inputs):
    """Inject a second visual block with explicit MRoPE, encoding RGB only once."""
    prepared = dict(inputs)
    pixels = prepared.pop('phoenix_pixels')
    mask = prepared.pop('phoenix_token_mask')
    if mask.shape != prepared['input_ids'].shape or mask.dtype != torch.bool:
        raise ValueError('Phoenix token mask must align with input_ids')
    features = encoder(pixels)  # no_grad applies only to the frozen encoder
    features = features.to(dtype=next(projector.parameters()).dtype)
    projected = projector(features)
    if not torch.all(mask.sum(-1) == projected.shape[1]):
        raise ValueError('Phoenix token count does not match feature count')
    # Only the REAL RGB grid goes to Qwen's vision encoder. For MRoPE, each
    # sample has two visual blocks: RGB 14x14, then projected Phoenix 16x16.
    # Keeping placeholder IDs distinct from image_pad prevents Qwen's visual
    # masked_scatter from overwriting the Phoenix embeddings.
    grid = prepared['image_grid_thw']
    merge = backbone.config.vision_config.spatial_merge_size
    expected_grid = grid.new_tensor([1, 14 * merge, 14 * merge])
    if grid.shape != (pixels.shape[0], 3) or not torch.all(grid == expected_grid):
        raise ValueError('Require one Qwen image with a merged 14x14 grid per sample')
    if not torch.all(prepared['mm_token_type_ids'][mask] == 1):
        raise ValueError('Phoenix patches must be marked as visual for MRoPE')
    positions, deltas = backbone.model.get_rope_index(
        input_ids=prepared['input_ids'],
        mm_token_type_ids=prepared['mm_token_type_ids'],
        image_grid_thw=torch.stack((grid, grid.new_tensor([1, 16 * merge, 16 * merge]).expand_as(grid)), dim=1).reshape(-1, 3),
        attention_mask=prepared['attention_mask'],
    )
    prepared['position_ids'] = positions
    # This path always encodes the whole prefix with use_cache=False.
    backbone.model.rope_deltas = deltas
    embeddings = backbone.get_input_embeddings()(prepared['input_ids'])
    prepared['inputs_embeds'] = embeddings.masked_scatter(
        mask.unsqueeze(-1), projected.to(embeddings.dtype))
    # Explicit position_ids bypass automatic MRoPE generation from the single
    # real image grid. Do not pass the doubled position-only grid to forward().
    return prepared
