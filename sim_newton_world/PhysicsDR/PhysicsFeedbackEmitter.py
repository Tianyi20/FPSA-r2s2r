"""pyRibs emitter which refines settled physics poses."""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from ribs.archives import ArchiveBase
from ribs.emitters import EmitterBase


class PhysicsFeedbackEmitter(EmitterBase):
    """Generate bounded candidates from physics-settled solutions.

    Feedback is admitted by the caller after it has checked rollout metrics. The
    emitter keeps a bounded FIFO pool, returns a configurable fraction of seeds
    unchanged, and rejection-samples Gaussian mutations for the remaining batch.
    """

    def __init__(
        self,
        archive: ArchiveBase,
        *,
        solution_dim: int,
        bounds: Collection[tuple[float, float]],
        batch_size: int = 32,
        sigma: float = 0.05,
        direct_seed_fraction: float = 0.25,
        max_pool_size: int = 2048,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            archive,
            solution_dim=solution_dim,
            bounds=bounds,
            lower_bounds=None,
            upper_bounds=None,
        )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be finite and positive")
        if not np.isfinite(direct_seed_fraction) or not (
            0.0 <= direct_seed_fraction <= 1.0
        ):
            raise ValueError("direct_seed_fraction must be in [0, 1]")
        if max_pool_size < 1:
            raise ValueError("max_pool_size must be positive")
        if not (
            np.all(np.isfinite(self.lower_bounds))
            and np.all(np.isfinite(self.upper_bounds))
        ):
            raise ValueError("PhysicsFeedbackEmitter requires finite bounds")

        self._batch_size = int(batch_size)
        self._sigma = float(sigma)
        self._direct_seed_fraction = float(direct_seed_fraction)
        self._max_pool_size = int(max_pool_size)
        self._rng = np.random.default_rng(seed)
        self._pool = np.empty((0, solution_dim), dtype=np.float64)
        self._objectives = np.empty(0, dtype=np.float64)
        self._preferred = np.empty((0, solution_dim), dtype=np.float64)

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def pool_size(self) -> int:
        return len(self._pool)

    def add_feedback(
        self,
        solutions: np.ndarray,
        objectives: np.ndarray | None = None,
        *,
        prefer_top: bool = False,
    ) -> int:
        """Add already-filtered settled solutions to the bounded pool.

        Args:
            solutions: Settled solutions with shape ``(n, solution_dim)``.
            objectives: Optional objectives used only to rank the latest batch.
                No objective threshold is applied.
            prefer_top: Prefer objective-ranked seeds from this batch on the next
                and subsequent calls to :meth:`ask` (until the next feedback batch).

        Returns:
            Number of valid solutions added to the pool.
        """
        values = np.asarray(solutions, dtype=np.float64)
        if values.size == 0:
            values = np.empty((0, self.solution_dim), dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (self.solution_dim,):
            raise ValueError(
                f"Expected feedback shape (n, {self.solution_dim}), got {values.shape}"
            )

        if objectives is None:
            scores = np.zeros(len(values), dtype=np.float64)
        else:
            scores = np.asarray(objectives, dtype=np.float64)
            if scores.shape != (len(values),):
                raise ValueError(
                    f"Expected objectives shape {(len(values),)}, got {scores.shape}"
                )

        valid = (
            np.all(np.isfinite(values), axis=1)
            & np.all(values >= self.lower_bounds, axis=1)
            & np.all(values <= self.upper_bounds, axis=1)
        )
        values = values[valid]
        scores = scores[valid]
        if not len(values):
            self._preferred = np.empty(
                (0, self.solution_dim), dtype=np.float64
            )
            return 0

        self._pool = np.concatenate((self._pool, values), axis=0)[
            -self._max_pool_size :
        ]
        self._objectives = np.concatenate((self._objectives, scores), axis=0)[
            -self._max_pool_size :
        ]
        if prefer_top:
            latest_count = min(len(values), self._max_pool_size)
            latest_values = self._pool[-latest_count:]
            latest_scores = self._objectives[-latest_count:]
            ranking_scores = np.where(
                np.isfinite(latest_scores), latest_scores, -np.inf
            )
            order = np.argsort(ranking_scores, kind="stable")[::-1]
            self._preferred = latest_values[order].copy()
        else:
            self._preferred = np.empty(
                (0, self.solution_dim), dtype=np.float64
            )
        return len(values)

    def ask(self) -> np.ndarray:
        dtype = self.archive.dtypes["solution"]
        if not self.pool_size:
            return self._rng.uniform(
                self.lower_bounds,
                self.upper_bounds,
                size=(self.batch_size, self.solution_dim),
            ).astype(dtype, copy=False)

        direct_count = int(round(self.batch_size * self._direct_seed_fraction))
        seeds = self._sample_seeds(self.batch_size)
        candidates = np.empty(
            (self.batch_size, self.solution_dim), dtype=np.float64
        )
        candidates[:direct_count] = seeds[:direct_count]
        for index in range(direct_count, self.batch_size):
            candidates[index] = self._mutate_with_rejection(seeds[index])
        return candidates.astype(dtype, copy=False)

    def _sample_seeds(self, count: int) -> np.ndarray:
        source = self._preferred if len(self._preferred) else self._pool
        if len(self._preferred):
            # Preserve the objective ordering while cycling through top hypotheses.
            indices = np.arange(count) % len(source)
        else:
            indices = self._rng.integers(0, len(source), size=count)
        return source[indices]

    def _mutate_with_rejection(self, seed: np.ndarray) -> np.ndarray:
        # Gaussian rejection sampling obeys bounds without accumulating mass at
        # the boundary as clipping would. The uniform fallback is also in-bounds.
        for _ in range(10_000):
            candidate = seed + self._rng.normal(
                loc=0.0, scale=self._sigma, size=self.solution_dim
            )
            if np.all(candidate >= self.lower_bounds) and np.all(
                candidate <= self.upper_bounds
            ):
                return candidate
        return self._rng.uniform(self.lower_bounds, self.upper_bounds)
