"""Camera intrinsic domain randomization."""

from __future__ import annotations

import numpy as np


class IntrinsicDR:
    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.base_K = None

    def sample_intrinsic_randomization(
        self,
        K=None,
        focal_scale_range=(1.0, 1.0),
        principal_jit_px=0.0,
        width=None,
        height=None,
    ):
        if K is None:
            raise ValueError("Base intrinsic K is not provided")
        self.base_K = np.asarray(K, dtype=np.float64)
        result = self.base_K.copy()
        scale = self.rng.uniform(*map(float, focal_scale_range))
        result[0, 0] *= scale
        result[1, 1] *= scale
        jitter = float(principal_jit_px)
        if jitter > 0.0:
            result[0, 2] += self.rng.uniform(-jitter, jitter)
            result[1, 2] += self.rng.uniform(-jitter, jitter)
        if width is not None:
            result[0, 2] = np.clip(result[0, 2], 0.0, float(width) - 1.0)
        if height is not None:
            result[1, 2] = np.clip(result[1, 2], 0.0, float(height) - 1.0)
        return result
