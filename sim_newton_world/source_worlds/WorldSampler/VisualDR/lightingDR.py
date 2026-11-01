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
            "lightColor": [1.0, 1.0, 1.0],
            "lightDistance": 0.8,
            "lightAmbientCoeff": 0.55,
            "lightDiffuseCoeff": 0.75,
            "lightSpecularCoeff": 0.25,
            "shadow": 1,
            "enable_shadows": True,
        }

    def reset_to_default(self):
        self.light_cfg = self.default_light_cfg()
        return self.light_cfg

    def sample_lighting_randomization(self):
        num_lights = int(self.rng.integers(1, 4))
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
            # PyBullet also rendered one directional light; num_lights was
            # retained as episode metadata in the original implementation.
            "num_lights": num_lights,
            "lightDirection": direction.tolist(),
            "lightColor": self.rng.uniform(0.45, 1.0, size=3).tolist(),
            "lightDistance": float(self.rng.uniform(0.8, 4.0)),
            "lightAmbientCoeff": float(self.rng.uniform(0.25, 0.65)),
            "lightDiffuseCoeff": float(self.rng.uniform(0.45, 1.0)),
            "lightSpecularCoeff": float(self.rng.uniform(0.05, 0.6)),
            "shadow": 1,
            "enable_shadows": True,
        }
        return self.light_cfg
