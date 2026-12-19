"""Global seed ranking and allocation for physics-feedback emitters."""

from __future__ import annotations

import numpy as np


class PhysicsFeedbackManager:
    """Rank, deduplicate, and distribute the latest physics feedback seeds."""

    def __init__(self, solution_dim: int) -> None:
        if solution_dim < 1:
            raise ValueError("solution_dim must be positive")
        self._solution_dim = int(solution_dim)
        self._solutions = np.empty((0, solution_dim), dtype=np.float64)
        self._objectives = np.empty(0, dtype=np.float64)
        self._next_seed = 0

    @property
    def solution_dim(self) -> int:
        return self._solution_dim

    @property
    def pool_size(self) -> int:
        return len(self._solutions)

    @property
    def mutation_pool(self) -> np.ndarray:
        """The ranked pool from which emitters may borrow mutation centers."""
        return self._solutions

    @property
    def objectives(self) -> np.ndarray:
        return self._objectives

    def update_feedback(
        self,
        solutions: np.ndarray,
        objectives: np.ndarray,
        *,
        priorities: np.ndarray | None = None,
    ) -> int:
        """Replace the pool with the latest feedback, ranked and deduplicated."""
        values = np.asarray(solutions, dtype=np.float64)
        if values.size == 0:
            values = np.empty((0, self.solution_dim), dtype=np.float64)
        if values.ndim != 2 or values.shape[1:] != (self.solution_dim,):
            raise ValueError(
                f"Expected feedback shape (n, {self.solution_dim}), got {values.shape}"
            )

        scores = np.asarray(objectives, dtype=np.float64)
        if scores.shape != (len(values),):
            raise ValueError(
                f"Expected objectives shape {(len(values),)}, got {scores.shape}"
            )

        ranking_scores = scores if priorities is None else np.asarray(priorities, dtype=np.float64)
        if ranking_scores.shape != scores.shape:
            raise ValueError("Feedback priorities must match objectives")
        finite_solutions = np.all(np.isfinite(values), axis=1)
        ranking_scores = ranking_scores[finite_solutions]
        values = values[finite_solutions]
        scores = scores[finite_solutions]
        ranking_scores = np.where(np.isfinite(ranking_scores), ranking_scores, -np.inf)
        order = np.argsort(-ranking_scores, kind="stable")

        unique_indices = []
        seen = set()
        for index in order:
            key = tuple(values[index])
            if key not in seen:
                seen.add(key)
                unique_indices.append(index)

        self._solutions = values[unique_indices].copy()
        self._objectives = scores[unique_indices].copy()
        self._solutions.flags.writeable = False
        self._objectives.flags.writeable = False
        self._next_seed = 0
        return self.pool_size

    def allocate_seeds(self, count: int) -> np.ndarray:
        """Allocate the next ranked seeds without reusing them this round."""
        if count < 0:
            raise ValueError("count must be non-negative")
        end = min(self._next_seed + count, self.pool_size)
        seeds = self._solutions[self._next_seed : end]
        self._next_seed = end
        return seeds
