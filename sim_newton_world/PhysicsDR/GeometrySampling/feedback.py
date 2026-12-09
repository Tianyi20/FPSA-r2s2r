"""Strict positive-objective physics feedback for geometry branches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class EmptyPositiveSeedPool(RuntimeError):
    """Raised when DGE is requested without a physically admissible seed."""


@dataclass
class PositiveSeedPool:
    solution_dim: int
    max_size: int = 256

    def __post_init__(self) -> None:
        if self.solution_dim < 1 or self.max_size < 1:
            raise ValueError("solution_dim and max_size must be positive")
        self.solutions = np.empty((0, self.solution_dim), dtype=np.float64)
        self.objectives = np.empty(0, dtype=np.float64)

    def update(self, solutions: np.ndarray, objectives: np.ndarray) -> int:
        """Replace with current positive feedback, retaining the pool on failure."""
        values = np.asarray(solutions, dtype=np.float64)
        scores = np.asarray(objectives, dtype=np.float64)
        if values.size == 0:
            values = np.empty((0, self.solution_dim), dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.solution_dim:
            raise ValueError(
                f"Expected solutions shape (n, {self.solution_dim}), got {values.shape}"
            )
        if scores.shape != (len(values),):
            raise ValueError(
                f"Expected objectives shape {(len(values),)}, got {scores.shape}"
            )
        keep = (
            np.all(np.isfinite(values), axis=1) & np.isfinite(scores) & (scores > 0.0)
        )
        # Latest settled poses drive refinement; failed rounds keep the last pool.
        if not np.any(keep):
            return len(self.solutions)
        values, scores = values[keep], scores[keep]
        order = np.argsort(-scores, kind="stable")
        unique_solutions = []
        unique_scores = []
        seen: set[bytes] = set()
        for index in order:
            key = np.ascontiguousarray(values[index]).tobytes()
            if key in seen:
                continue
            seen.add(key)
            unique_solutions.append(values[index])
            unique_scores.append(scores[index])
            if len(unique_solutions) >= self.max_size:
                break
        self.solutions = np.asarray(unique_solutions, dtype=np.float64).reshape(
            -1, self.solution_dim
        )
        self.objectives = np.asarray(unique_scores, dtype=np.float64)
        return len(self.solutions)

    @property
    def best_objective(self) -> float:
        return 0.0 if not len(self.objectives) else float(self.objectives[0])

    def top_k_sum(self, top_k: int) -> float:
        return float(np.sum(self.objectives[:top_k], dtype=np.float64))


class SeededPhysicsFeedbackEmitter:
    """Replay and locally mutate positive seeds without uniform fallback."""

    def __init__(
        self,
        pool: PositiveSeedPool,
        *,
        batch_size: int = 32,
        sigma: float | np.ndarray,
        direct_seed_count: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.pool = pool
        self.sigma = np.broadcast_to(
            np.asarray(sigma, dtype=np.float64), (pool.solution_dim,)
        )
        if batch_size < 2 or not np.all(np.isfinite(self.sigma) & (self.sigma > 0)):
            raise ValueError(
                "batch_size must be at least 2 and sigma must be finite and positive"
            )
        self.batch_size = int(batch_size)
        self.direct_seed_count = (
            self.batch_size // 2
            if direct_seed_count is None
            else int(direct_seed_count)
        )
        if not 1 <= self.direct_seed_count < self.batch_size:
            raise ValueError("direct_seed_count must be in [1, batch_size)")
        self.rng = np.random.default_rng(seed)

    def ask(self) -> np.ndarray:
        if not len(self.pool.solutions):
            raise EmptyPositiveSeedPool(
                "Physics refinement requires at least one objective-positive seed"
            )
        direct_indices = np.arange(self.direct_seed_count) % len(self.pool.solutions)
        direct = self.pool.solutions[direct_indices]
        mutation_count = self.batch_size - self.direct_seed_count
        center_indices = self.rng.choice(
            len(self.pool.solutions),
            size=mutation_count,
            replace=len(self.pool.solutions) < mutation_count,
            p=self.pool.objectives / np.sum(self.pool.objectives),
        )
        mutated = self.pool.solutions[center_indices] + self.rng.normal(
            0.0, self.sigma, (mutation_count, self.pool.solution_dim)
        )
        return np.concatenate((direct, mutated), axis=0)
