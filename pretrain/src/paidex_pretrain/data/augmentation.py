"""OpenPI PyTorch image transforms for 448px Video32 training batches.

Reference: Physical-Intelligence/openpi, models_pytorch/preprocessing_pytorch.py
One set of draws per local batch and camera. Isolate from the model RNG.
"""
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F


RECIPE = dict(enabled=True, recipe="pi05_pytorch", crop_fraction=0.95,
              rotation_degrees=5.0, brightness=0.3, contrast=0.4, saturation=0.5)


class OpenPIAugmentation:
    def __init__(self, config, seed=42):
        self.config = config
        self.seed = seed
        if config.get("enabled") and any(config.get(k) != v for k, v in RECIPE.items()):
            raise ValueError("Unexpected PI05 image augmentation configuration")

    def batch_seed(self, samples, epoch):
        ids = [(str(s.get("package", "")), str(s.get("timestamp", "")),
                str(s.get("observation_row", "")), s["instruction"]) for s in samples]
        key = json.dumps([self.seed, epoch, ids], ensure_ascii=False).encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")

    def _parameters(self, key, h, w, generator):
        cfg = self.config
        rect = grid = None
        if "wrist" not in key:
            ch, cw = int(h * cfg["crop_fraction"]), int(w * cfg["crop_fraction"])
            y = int(torch.randint(h - ch + 1, (1,), generator=generator))
            x = int(torch.randint(w - cw + 1, (1,), generator=generator))
            rect = (slice(y, y+ch), slice(x, x+cw))
            degrees = cfg["rotation_degrees"]
            angle = torch.rand(1, generator=generator) * (2 * degrees) - degrees
            if abs(angle.item()) > 0.1:
                theta = angle * torch.pi / 180
                c, s = theta.cos(), theta.sin()
                yy, xx = torch.meshgrid(torch.linspace(-1, 1, h),
                                        torch.linspace(-1, 1, w), indexing="ij")
                grid = torch.stack((xx*c-yy*s, xx*s+yy*c), dim=-1)
        def factor(name):
            v = cfg[name]
            return 1 - v + torch.rand(1, generator=generator) * (2*v)
        return rect, grid, factor("brightness"), factor("contrast"), factor("saturation")

    @staticmethod
    def _apply(rgb, params):
        # float32 NHWC, [0,1]. Keep intermediate values unclipped.
        rect, grid, brightness, contrast, saturation = params
        if rect is not None:
            pixels = rgb[:, rect[0], rect[1]].permute(0, 3, 1, 2)
            pixels = F.interpolate(pixels, size=rgb.shape[1:3], mode="bilinear", align_corners=False)
            if grid is not None:
                pixels = F.grid_sample(pixels, grid.expand(len(rgb), -1, -1, -1),
                                       mode="bilinear", padding_mode="zeros", align_corners=False)
            rgb = pixels.permute(0, 2, 3, 1)
        rgb = rgb * brightness
        center = rgb.mean((1, 2, 3), keepdim=True)
        rgb = (rgb - center) * contrast + center
        gray = rgb.mean(-1, keepdim=True)
        return (gray + (rgb-gray)*saturation).clamp_(0, 1)

    def batch(self, samples, epoch):
        if not self.config.get("enabled", False) or not samples:
            return samples
        keys = self.config["camera_keys"]
        if not keys or any(len(s["images"]) != len(keys) for s in samples):
            raise ValueError("Camera keys do not match the input views")
        rng = torch.Generator().manual_seed(self.batch_seed(samples, epoch))
        out = [dict(s, images=[]) for s in samples]
        for k, camera in enumerate(keys):
            params = self._parameters(camera, 448, 448, rng)
            # Bound temporary buffers in each DataLoader worker without resampling.
            for start in range(0, len(samples), 4):
                images = [np.asarray(s["images"][k]) for s in samples[start:start+4]]
                if any(x.shape != (448,448,3) or x.dtype != np.uint8 for x in images):
                    raise ValueError("Expected 448x448 uint8 RGB images")
                rgb = torch.from_numpy(np.stack(images)).float().div_(255.)
                # Qwen's processor applies its normal rescale and normalization.
                result = self._apply(rgb, params).mul_(255.).permute(0, 3, 1, 2)
                for j, image in enumerate(result):
                    out[start+j]["images"].append(image)
        return out

    def __call__(self, sample, epoch):
        return self.batch([sample], epoch)[0]

