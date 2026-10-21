"""Lighting parameter randomization consumed by Newton SensorCamera."""

from __future__ import annotations

import numpy as np


class LightingDR:
    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.light_cfg = self.default_light_cfg()

    @staticmethod
    def default_light_cfg():
        return {
            "num_lights": 1,
            "lightDirection": [0.0, -1.0, 0.8],
            "enable_shadows": True,
        }

    def reset_to_default(self):
        self.light_cfg = self.default_light_cfg()
        return self.light_cfg

    def sample_lighting_randomization(self):
        azimuth = self.rng.uniform(0.0, 2.0 * np.pi)
        elevation = self.rng.uniform(np.deg2rad(25.0), np.deg2rad(75.0))
        direction = np.asarray(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ],
            dtype=np.float32,
        )
        self.light_cfg = {
            "num_lights": 1,
            "lightDirection": direction.tolist(),
            "enable_shadows": True,
        }
        return self.light_cfg
