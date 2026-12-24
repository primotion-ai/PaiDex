"""Online PIL augmentation matching RLinf OpenPI's explicit-RNG recipe."""

import hashlib
import json
import random

from PIL import Image, ImageEnhance


class OpenPIAugmentation:
    def __init__(self, config, seed=42):
        self.config = config
        self.seed = seed
        if not 0 < config.get("crop_fraction", 0.95) <= 1:
            raise ValueError("crop_fraction must be in (0,1]")
        for name in ("rotation_degrees", "brightness", "contrast", "saturation"):
            if config.get(name, 0) < 0:
                raise ValueError(f"{name} must be nonnegative")

    def __call__(self, sample, epoch):
        if not self.config.get("enabled", False):
            return sample
        key = json.dumps(
            [
                "image_augmentation",
                self.seed,
                epoch,
                str(sample.get("package", "")),
                sample.get("timestamp", 0),
                sample["instruction"],
            ],
            ensure_ascii=False,
        )
        rng = random.Random(
            int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
        )
        keys = self.config.get("camera_keys", [])
        if keys and len(keys) != len(sample["images"]):
            raise ValueError("Augmentation camera keys must match image order")
        images = []
        for index, image in enumerate(sample["images"]):
            image = image.copy()
            camera = keys[index] if keys else f"view_{index}"
            if "wrist" not in camera:
                width, height = image.size
                fraction = self.config.get("crop_fraction", 0.95)
                cw, ch = max(1, int(width * fraction)), max(1, int(height * fraction))
                top, left = rng.randint(0, height - ch), rng.randint(0, width - cw)
                image = image.crop((left, top, left + cw, top + ch)).resize(
                    (width, height), Image.Resampling.BILINEAR
                )
                degrees = self.config.get("rotation_degrees", 5.0)
                image = image.rotate(
                    rng.uniform(-degrees, degrees),
                    resample=Image.Resampling.NEAREST,
                    fillcolor=0,
                )
            # RLinf's explicit-RNG implementation uses positive-only factors,
            # rather than torchvision ColorJitter's symmetric ranges.
            for name, enhancer, default in (
                ("brightness", ImageEnhance.Brightness, 0.3),
                ("contrast", ImageEnhance.Contrast, 0.4),
                ("saturation", ImageEnhance.Color, 0.5),
            ):
                image = enhancer(image).enhance(
                    1 + rng.random() * self.config.get(name, default)
                )
            images.append(image)
        return {**sample, "images": images}
