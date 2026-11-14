"""pyRibs emitter which refines globally allocated settled physics poses."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from ribs.archives import ArchiveBase
from ribs.emitters import EmitterBase

from .PhysicsFeedbackManager import PhysicsFeedbackManager


class PhysicsFeedbackEmitter(EmitterBase):
    """Turn ranked settled seeds into bounded replay or mutation candidates."""

    BATCH_SIZE = 32
    DIRECT_SEED_COUNT = BATCH_SIZE // 2
    MUTATION_ATTEMPTS_PER_SCALE = 128
    MAX_SIGMA_EXPANSIONS = 6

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
        objective_by_seed = {
            tuple(seed): float(objective)
            for seed, objective in zip(mutation_pool, self._manager.objectives)
        }
        direct_objectives = np.asarray(
            [objective_by_seed[tuple(seed)] for seed in direct_seeds],
            dtype=np.float64,
        )
        mutation_count = self.batch_size - direct_count
        mutation_centers = np.empty(
            (mutation_count, self.solution_dim), dtype=np.float64
        )
        mutation_objectives = np.empty(mutation_count, dtype=np.float64)

        # Every directly replayed seed also produces one independent mutation.
        mutation_centers[:direct_count] = direct_seeds
        mutation_objectives[:direct_count] = direct_objectives
        extra_count = mutation_count - direct_count
        if extra_count:
            indices = self._rng.integers(0, len(mutation_pool), size=extra_count)
            mutation_centers[direct_count:] = mutation_pool[indices]
            mutation_objectives[direct_count:] = self._manager.objectives[indices]

        candidates = np.empty(
            (self.batch_size, self.solution_dim), dtype=np.float64
        )
        for index, (seed, objective) in enumerate(
            zip(direct_seeds, direct_objectives)
        ):
            candidates[index] = (
                seed
                if self._is_in_bounds(seed)
                else self._mutate_with_rejection(seed, objective)
            )
        for index, (center, objective) in enumerate(
            zip(mutation_centers, mutation_objectives), start=direct_count
        ):
            candidates[index] = self._mutate_with_rejection(center, objective)
        candidates = candidates.astype(dtype, copy=False)
        if not all(self._is_in_bounds(candidate) for candidate in candidates):
            raise RuntimeError("PhysicsFeedbackEmitter produced an invalid candidate")
        return candidates

    def _is_in_bounds(self, candidate: np.ndarray) -> bool:
        return bool(
            np.all(candidate >= self.lower_bounds)
            and np.all(candidate <= self.upper_bounds)
        )

    def _mutate_with_rejection(
        self, seed: np.ndarray, objective: float
    ) -> np.ndarray:
        # Zero-quality seeds do not justify spending the rejection budget.
        if objective == 0.0:
            return self._uniform_candidate()

        # Start locally, then widen sigma after repeated misses. For an out-of-bounds
        # center, the first expansion reaches at least the nearest feasible boundary.
        sigma = self._sigma
        outside_distance = np.maximum(
            np.maximum(self.lower_bounds - seed, seed - self.upper_bounds), 0.0
        )
        boundary_sigma = float(np.max(outside_distance))
        for _ in range(self.MAX_SIGMA_EXPANSIONS):
            for _ in range(self.MUTATION_ATTEMPTS_PER_SCALE):
                candidate = seed + self._rng.normal(
                    loc=0.0, scale=sigma, size=self.solution_dim
                )
                if self._is_in_bounds(candidate):
                    return candidate
            sigma = max(sigma * 2.0, boundary_sigma)

        # This remains valid for very distant centers or extremely tight bounds.
        return self._uniform_candidate()

    def _uniform_candidate(self) -> np.ndarray:
        return self._rng.uniform(self.lower_bounds, self.upper_bounds)
