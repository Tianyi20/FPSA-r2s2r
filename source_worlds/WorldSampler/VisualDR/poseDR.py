"""Backend-independent pose domain randomization for Newton scenes."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


class PoseDR:
    """Sample position and local-frame quaternion perturbations."""

    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.base_pos = None
        self.base_orn = None

    def sample_pos_randomization(
        self,
        pos=None,
        x_jitter_range=None,
        y_jitter_range=None,
        z_jitter_range=None,
    ):
        if pos is None:
            raise ValueError("Base pos is not provided")
        self.base_pos = np.asarray(pos, dtype=np.float32)
        ranges = (x_jitter_range, y_jitter_range, z_jitter_range)
        jitter = np.asarray(
            [self.rng.uniform(-r, r) if r is not None else 0.0 for r in ranges],
            dtype=np.float32,
        )
        return self.base_pos + jitter

    def sample_SE3_randomization(
        self,
        pos=None,
        orn=None,
        x_jitter_range=None,
        y_jitter_range=None,
        z_jitter_range=None,
        x_euler_jitter_range=None,
        y_euler_jitter_range=None,
        z_euler_jitter_range=None,
        get_matrix=False,
    ):
        if pos is None or orn is None:
            raise ValueError("Base pos and orientation are required")
        self.base_pos = np.asarray(pos, dtype=np.float32)
        self.base_orn = np.asarray(orn, dtype=np.float32)
        pos_dr = self.sample_pos_randomization(
            self.base_pos,
            x_jitter_range,
            y_jitter_range,
            z_jitter_range,
        )
        ranges = (x_euler_jitter_range, y_euler_jitter_range, z_euler_jitter_range)
        euler_jitter = np.asarray(
            [self.rng.uniform(-r, r) if r is not None else 0.0 for r in ranges],
            dtype=np.float32,
        )
        rotation = Rotation.from_quat(self.base_orn) * Rotation.from_euler("xyz", euler_jitter)
        if get_matrix:
            result = np.eye(4, dtype=np.float32)
            result[:3, :3] = rotation.as_matrix().astype(np.float32)
            result[:3, 3] = pos_dr
            return result
        return pos_dr, rotation.as_quat().astype(np.float32)
