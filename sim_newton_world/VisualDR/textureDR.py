"""Procedural texture/color sampler for Newton models."""

from __future__ import annotations

import cv2
import numpy as np


class TextureDR:
    PATTERNS = ("checkers", "gradient", "noise", "plain")

    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.last_cfg = None

    def sample_procedural_texture(self, patterns=None, texture_size=128):
        patterns = tuple(patterns or self.PATTERNS)
        unknown = set(patterns) - set(self.PATTERNS)
        if unknown:
            raise ValueError(f"Unknown texture patterns: {sorted(unknown)}")
        size = int(texture_size)
        pattern = str(self.rng.choice(patterns))
        color0, color1 = self.rng.uniform(0.05, 0.95, size=(2, 3)).astype(np.float32)
        yy, xx = np.indices((size, size))
        if pattern == "checkers":
            tile = max(1, size // int(self.rng.integers(4, 14)))
            mix = ((xx // tile + yy // tile) % 2).astype(np.float32)
        elif pattern == "gradient":
            mix = xx.astype(np.float32) / max(size - 1, 1)
        elif pattern == "noise":
            low = self.rng.random((16, 16), dtype=np.float32)
            mix = cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC)
        else:
            mix = np.zeros((size, size), dtype=np.float32)
        image = (1.0 - mix[..., None]) * color0 + mix[..., None] * color1
        self.last_cfg = {
            "pattern": pattern,
            "texture_size": size,
            "color0": color0.tolist(),
            "color1": color1.tolist(),
            "image": (255.0 * np.clip(image, 0.0, 1.0)).astype(np.uint8),
        }
        return self.last_cfg

    def sample_shape_colors(self, count, patterns=None, texture_size=128, per_shape=True):
        cfg = self.sample_procedural_texture(patterns, texture_size)
        if per_shape:
            colors = self.rng.uniform(0.1, 0.95, size=(int(count), 3)).astype(np.float32)
        else:
            colors = np.repeat(np.asarray(cfg["color0"], dtype=np.float32)[None], int(count), axis=0)
        cfg["shape_colors"] = colors
        return cfg

    def reset(self, **_compat):
        self.last_cfg = None
