"""pyRibs emitter which refines globally allocated settled physics poses."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from ribs.archives import ArchiveBase
from ribs.emitters import EmitterBase

from .PhysicsFeedbackManager import PhysicsFeedbackManager


class PhysicsFeedbackEmitter(EmitterBase):
    """Replay allocated settled seeds and independently mutate the same seeds."""

    BATCH_SIZE = 32
    DIRECT_SEED_COUNT = BATCH_SIZE // 2

    def __init__(
        self,
        archive: ArchiveBase,
        *,
        manager: PhysicsFeedbackManager,
        bounds: Collection[tuple[float, float]],
        sigma: float = 0.05,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            archive,
            solution_dim=manager.solution_dim,
            bounds=bounds,
            lower_bounds=None,
            upper_bounds=None,
        )
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be finite and positive")
        if not (
            np.all(np.isfinite(self.lower_bounds))
            and np.all(np.isfinite(self.upper_bounds))
        ):
            raise ValueError("PhysicsFeedbackEmitter requires finite bounds")

        self._manager = manager
        self._sigma = float(sigma)
        self._rng = np.random.default_rng(seed)

    @property
    def batch_size(self) -> int:
        return self.BATCH_SIZE

    def ask(self) -> np.ndarray:
        dtype = self.archive.dtypes["solution"]
        mutation_pool = self._manager.mutation_pool
        if not len(mutation_pool):
            return self._rng.uniform(
                self.lower_bounds,
                self.upper_bounds,
                size=(self.batch_size, self.solution_dim),
            ).astype(dtype, copy=False)

        direct_seeds = self._manager.allocate_seeds(self.DIRECT_SEED_COUNT)
        direct_count = len(direct_seeds)
        mutation_count = self.batch_size - direct_count
        mutation_centers = np.empty(
            (mutation_count, self.solution_dim), dtype=np.float64
        )

        # Every directly replayed seed also produces one independent mutation.
        mutation_centers[:direct_count] = direct_seeds
        extra_count = mutation_count - direct_count
        if extra_count:
            indices = self._rng.integers(0, len(mutation_pool), size=extra_count)
            mutation_centers[direct_count:] = mutation_pool[indices]

        candidates = np.empty(
            (self.batch_size, self.solution_dim), dtype=np.float64
        )
        candidates[:direct_count] = direct_seeds
        for index, center in enumerate(mutation_centers, start=direct_count):
            candidates[index] = self._mutate_with_rejection(center)
        return candidates.astype(dtype, copy=False)

    def _mutate_with_rejection(self, seed: np.ndarray) -> np.ndarray:
        # Rejection sampling keeps candidates in bounds without clipping mass onto
        # the boundary. The fallback remains valid even in extremely tight bounds.
        for _ in range(10_000):
            candidate = seed + self._rng.normal(
                loc=0.0, scale=self._sigma, size=self.solution_dim
            )
            if np.all(candidate >= self.lower_bounds) and np.all(
                candidate <= self.upper_bounds
            ):
                return candidate
        return self._rng.uniform(self.lower_bounds, self.upper_bounds)
