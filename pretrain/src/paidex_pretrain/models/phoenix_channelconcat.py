"""Patch-aligned channel fusion with a zero-extended pretrained Qwen merger."""
from contextlib import contextmanager
import torch
from torch import nn


class ChannelConcatMerger(nn.Module):
    """Pack each branch's 2x2 patches separately, then concatenate channels."""
    def __init__(self, original, phoenix_width=1024, grid_size=28, merge_size=2):
        super().__init__()
        if original.use_postshuffle_norm:
            raise ValueError('Expected the original per-patch Qwen normalization')
        self.hidden_size = original.hidden_size
        self.use_postshuffle_norm = False
        self.grid_size = int(grid_size)
        self.merge_size = int(merge_size)
        if self.grid_size % self.merge_size:
            raise ValueError('Grid must be divisible by spatial merge size')
        self.phoenix_width = int(phoenix_width)
        self.norm = original.norm
        self.phoenix_norm = nn.LayerNorm(phoenix_width, eps=original.norm.eps)
        previous = original.linear_fc1
        extra = phoenix_width * merge_size**2
        self.linear_fc1 = nn.Linear(previous.in_features + extra, previous.out_features,
                                    bias=previous.bias is not None,
                                    device=previous.weight.device, dtype=previous.weight.dtype)
        self.phoenix_norm.to(device=previous.weight.device, dtype=previous.weight.dtype)
        with torch.no_grad():
            self.linear_fc1.weight.zero_()
            self.linear_fc1.weight[:, :previous.in_features].copy_(previous.weight)
            if previous.bias is not None:
                self.linear_fc1.bias.copy_(previous.bias)
        self.act_fn = original.act_fn
        self.linear_fc2 = original.linear_fc2
        self._phoenix_features = None

    @contextmanager
    def phoenix_context(self, features):
        if self._phoenix_features is not None:
            raise RuntimeError('Nested Phoenix feature contexts are unsupported')
        self._phoenix_features = features
        try:
            yield
        finally:
            self._phoenix_features = None

    def pack_phoenix(self, features):
        grid, merge = self.grid_size, self.merge_size
        if features.ndim != 3 or features.shape[1:] != (grid*grid, self.phoenix_width):
            raise ValueError(f'Expected Phoenix [B,{grid*grid},{self.phoenix_width}], got {tuple(features.shape)}')
        # DINO is raster-ordered; Qwen is ordered by 2x2 spatial merge blocks.
        return features.reshape(-1, grid//merge, merge, grid//merge, merge, self.phoenix_width).permute(
            0, 1, 3, 2, 4, 5).reshape(-1, self.phoenix_width*merge*merge)

    def forward(self, x):
        features = self._phoenix_features
        if features is None:
            raise RuntimeError('Channel-concat merger requires current-frame Phoenix features')
        qwen = self.norm(x).reshape(-1, self.hidden_size)
        phoenix = self.pack_phoenix(self.phoenix_norm(features.to(x.dtype)))
        if qwen.shape[0] != phoenix.shape[0]:
            raise ValueError('Qwen/Phoenix patch batches do not match')
        fused = torch.cat((qwen, phoenix), dim=-1)
        return self.linear_fc2(self.act_fn(self.linear_fc1(fused)))


def install_channel_concat_merger(backbone,phoenix_width=1024):
    visual = backbone.model.visual
    cfg = backbone.config.vision_config
    if cfg.patch_size != 16 or cfg.spatial_merge_size != 2:
        raise ValueError('448 fusion requires Qwen patch16 with spatial merge2')
    visual.merger = ChannelConcatMerger(visual.merger, phoenix_width=phoenix_width, grid_size=28, merge_size=2)
    return visual.merger


def prepare_channel_concat(backbone, encoder, inputs):
    prepared = dict(inputs)
    pixels = prepared.pop('phoenix_pixels')
    if 'phoenix_token_mask' in prepared:
        raise ValueError('Channel fusion must not add Phoenix sequence placeholders')
    grid = prepared['image_grid_thw']
    if grid.shape != (pixels.shape[0],3) or not torch.all(grid == grid.new_tensor([1,28,28])):
        raise ValueError('Require one 448px / 28x28 Qwen grid per sample')
    count = ((prepared['input_ids'] == backbone.config.image_token_id)
             & prepared['attention_mask'].bool()).sum(-1)
    if not torch.all(count == 196):
        raise ValueError('Expected exactly 196 visual tokens per sample')
    return prepared, encoder(pixels)
