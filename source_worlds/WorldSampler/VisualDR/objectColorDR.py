"""Newton shape-color randomization without a renderer-specific client."""

from __future__ import annotations

import colorsys
import numpy as np
import warp as wp


class ObjectColorDR:
    DEFAULT_RECOLOR_PALETTE = {
        "red": (0.90, 0.08, 0.06),
        "orange": (0.95, 0.38, 0.05),
        "yellow": (0.92, 0.75, 0.08),
        "green": (0.10, 0.65, 0.16),
        "blue": (0.08, 0.22, 0.90),
        "cyan": (0.05, 0.65, 0.80),
        "purple": (0.55, 0.12, 0.80),
        "pink": (0.95, 0.35, 0.55),
        "gray": (0.45, 0.45, 0.45),
        "white": (0.90, 0.90, 0.90),
    }

    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.last_cfg = None

    @staticmethod
    def _clip(rgb):
        return np.clip(np.asarray(rgb, dtype=float).reshape(3), 0.0, 1.0)

    def _parse_color(self, color):
        if isinstance(color, str):
            try:
                return np.asarray(self.DEFAULT_RECOLOR_PALETTE[color.lower().strip()], dtype=float)
            except KeyError as exc:
                raise ValueError(f"Unknown color {color!r}") from exc
        return self._clip(color)

    def sample_color(self, base_color=(0.25, 0.7, 0.3), mode="bounded", strength=0.35,
                     recolor_palette=None, recolor_target_color=None):
        base = self._clip(base_color)
        mode = str(mode).lower().strip()
        if mode in {"recolor", "palette", "global_recolor", "color_swap"}:
            if recolor_target_color is None:
                palette = recolor_palette or tuple(self.DEFAULT_RECOLOR_PALETTE)
                recolor_target_color = palette[int(self.rng.integers(len(palette)))]
            color = self._parse_color(recolor_target_color)
        elif mode in {"bounded", "jitter", "bounded_jitter"}:
            h, s, v = colorsys.rgb_to_hsv(*base)
            strength = float(np.clip(strength, 0.0, 1.0))
            h = (h + self.rng.uniform(-30.0, 30.0) * strength / 360.0) % 1.0
            s = np.clip(s + self.rng.uniform(-0.35, 0.35) * strength, 0.05, 1.0)
            v = np.clip(v * self.rng.uniform(1.0 - 0.5 * strength, 1.0 + 0.5 * strength), 0.05, 1.0)
            color = np.asarray(colorsys.hsv_to_rgb(h, s, v), dtype=float)
        else:
            raise ValueError("mode must be 'bounded' or 'recolor'")
        self.last_cfg = {"mode": mode, "base_color": base.tolist(), "sampled_color_rgb": color.tolist()}
        return color.astype(np.float32)

    def apply(self, model, shape_indices, color):
        color = wp.vec3(*map(float, color))
        for index in shape_indices:
            model.shape_color[int(index) : int(index) + 1].fill_(color)

    def reset(self):
        self.last_cfg = None
