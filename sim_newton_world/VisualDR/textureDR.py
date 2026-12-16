"""Procedural and AmbientCG RGB texture sampling for Newton meshes.

This module returns real RGB texture images.  A solid ``shape_color`` is not a
texture and cannot reproduce checker/gradient/noise domain randomization.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


class TextureDR:
    PATTERNS = ("checkers", "gradient", "noise", "plain")
    AMBIENTCG_CATEGORIES = ("material", "hdri", "plain-image", "terrain", "decal", "atlas")
    _pixel_grid_cache = {}
    _normalized_grid_cache = {}

    def __init__(
        self, seed: int = 42, ambientcg_path="/mnt/storage/ambientCG",
        ambientcg_prob=0.5, **_compat,
    ):
        self.ambientcg_path = str(Path(ambientcg_path).expanduser()) if ambientcg_path else None
        self.ambientcg_prob = float(ambientcg_prob)
        if not 0.0 <= self.ambientcg_prob <= 1.0:
            raise ValueError("ambientcg_prob must be in [0, 1]")
        self.rng = np.random.default_rng(int(seed))
        self.last_cfg = None

    @staticmethod
    @lru_cache(maxsize=32)
    def _ambientcg_files(root):
        if root is None:
            return ()
        rgb = Path(root) / "ambientcg_dr" / "rgb"
        return tuple(sorted(
            path for category in TextureDR.AMBIENTCG_CATEGORIES
            for path in (rgb / category).glob("*")
            if path.suffix.lower() in (".jpg", ".jpeg", ".png")
        ))

    @staticmethod
    @lru_cache(maxsize=64)
    def _load_ambientcg(path, size):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read AmbientCG texture: {path}")
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.setflags(write=False)
        return image

    def sample_texture(self, patterns=None, texture_size=512):
        """Mix procedural textures with the shared six-category AmbientCG RGB pool.

        Missing assets fall back to procedural sampling. Cached images are read-only
        and shared across worlds; normal/roughness maps are never used as RGB.
        """
        patterns = self._normalize_patterns(patterns)
        size = int(texture_size)
        if size <= 0:
            raise ValueError("texture_size must be positive")
        files = self._ambientcg_files(self.ambientcg_path)
        if files and self.ambientcg_prob > 0 and self.rng.random() < self.ambientcg_prob:
            path = files[int(self.rng.integers(len(files)))]
            self.last_cfg = {
                "pattern": "ambientcg",
                "texture_size": size,
                "path": str(path),
                "image": self._load_ambientcg(path, size),
            }
            return self.last_cfg
        return self.sample_procedural_texture(patterns, size)

    def _normalize_patterns(self, patterns):
        patterns = tuple(str(value).lower().strip() for value in (patterns or self.PATTERNS))
        unknown = set(patterns) - set(self.PATTERNS)
        if unknown:
            raise ValueError(f"Unknown texture patterns: {sorted(unknown)}")
        if not patterns:
            raise ValueError("patterns must contain at least one pattern")
        return patterns

    def _sample_color_pair(self, min_distance=0.30):
        color0 = self.rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        color1 = self.rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        for _ in range(32):
            if np.linalg.norm(color0 - color1) >= float(min_distance):
                break
            color1 = self.rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        return color0, color1

    @classmethod
    def _pixel_grid(cls, size):
        grid = cls._pixel_grid_cache.get(size)
        if grid is None:
            grid = np.indices((size, size))
            cls._pixel_grid_cache[size] = grid
        return grid

    @classmethod
    def _normalized_grid(cls, size):
        grid = cls._normalized_grid_cache.get(size)
        if grid is None:
            axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
            grid = np.meshgrid(axis, axis)
            cls._normalized_grid_cache[size] = grid
        return grid

    def sample_procedural_texture(self, patterns=None, texture_size=128):
        patterns = self._normalize_patterns(patterns)
        size = int(texture_size)
        if size <= 0:
            raise ValueError("texture_size must be positive")
        pattern = str(self.rng.choice(patterns))
        color0, color1 = self._sample_color_pair()
        extra = {}
        if pattern == "checkers":
            yy, xx = self._pixel_grid(size)
            num_tiles = int(self.rng.integers(4, 14))
            tile = max(1, size // num_tiles)
            mix = ((xx // tile + yy // tile) % 2).astype(np.float32)
            extra["num_tiles"] = num_tiles
        elif pattern == "gradient":
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            grid_x, grid_y = self._normalized_grid(size)
            mix = grid_x * np.cos(angle) + grid_y * np.sin(angle)
            mix = (mix - mix.min()) / max(float(mix.max() - mix.min()), 1.0e-8)
            extra["angle_rad"] = angle
        elif pattern == "noise":
            low_res_size = int(self.rng.integers(8, 33))
            low = self.rng.random((low_res_size, low_res_size), dtype=np.float32)
            mix = np.clip(cv2.resize(low, (size, size), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
            extra["low_res_size"] = low_res_size
        else:
            mix = np.zeros((size, size), dtype=np.float32)
        image = (1.0 - mix[..., None]) * color0 + mix[..., None] * color1
        self.last_cfg = {
            "pattern": pattern,
            "texture_size": size,
            "color0": color0.tolist(),
            "color1": color1.tolist(),
            "image": (255.0 * np.clip(image, 0.0, 1.0)).round().astype(np.uint8),
            **extra,
        }
        return self.last_cfg

    def sample_robot_textures(
        self,
        link_indices,
        *,
        patterns=None,
        texture_size=128,
        per_link=True,
        specular_range=(0.02, 0.25),
        original_texture_prob=0.10,
    ):
        """Sample original or randomized robot materials."""
        links = tuple(sorted({int(index) for index in link_indices}))
        patterns = self._normalize_patterns(patterns)
        original_texture_prob = float(np.clip(original_texture_prob, 0.0, 1.0))
        if self.rng.random() < original_texture_prob:
            cfg = {
                "mode": "original",
                "applied": False,
                "patterns": list(patterns),
                "texture_size": int(texture_size),
                "per_link": bool(per_link),
                "original_texture_prob": original_texture_prob,
                "link_textures": {},
            }
            self.last_cfg = cfg
            return cfg

        specular = None
        if specular_range is not None:
            lo, hi = map(float, specular_range)
            specular = float(self.rng.uniform(lo, hi))
        shared = None if per_link else self.sample_texture(patterns, texture_size)
        link_textures = {
            link: (self.sample_texture(patterns, texture_size) if shared is None else shared)
            for link in links
        }
        cfg = {
            "mode": "randomized",
            "applied": True,
            "patterns": list(patterns),
            "texture_size": int(texture_size),
            "per_link": bool(per_link),
            "original_texture_prob": original_texture_prob,
            "specular": specular,
            "link_textures": link_textures,
        }
        if link_textures:
            first = link_textures[links[0]]
            cfg.update({key: first[key] for key in ("pattern", "color0", "color1") if key in first})
        self.last_cfg = cfg
        return cfg

    def sample_shape_colors(self, count, patterns=None, texture_size=128, per_shape=True):
        """Compatibility helper; new scene code uses ``sample_robot_textures``."""
        cfg = self.sample_procedural_texture(patterns, texture_size)
        if per_shape:
            colors = self.rng.uniform(0.1, 0.95, size=(int(count), 3)).astype(np.float32)
        else:
            colors = np.repeat(np.asarray(cfg["color0"], dtype=np.float32)[None], int(count), axis=0)
        cfg["shape_colors"] = colors
        return cfg

    def reset(self, **_compat):
        self.last_cfg = None
