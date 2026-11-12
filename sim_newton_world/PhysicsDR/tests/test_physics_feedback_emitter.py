from __future__ import annotations

import unittest

import numpy as np
from ribs.archives import GridArchive
from ribs.schedulers import BanditScheduler

from sim_newton_world.PhysicsDR.PhysicsFeedbackEmitter import (
    PhysicsFeedbackEmitter,
)
from sim_newton_world.PhysicsDR.PhysicsFeedbackManager import (
    PhysicsFeedbackManager,
)


class PhysicsFeedbackTests(unittest.TestCase):
    def _archive(self, solution_dim: int = 6) -> GridArchive:
        return GridArchive(
            solution_dim=solution_dim,
            dims=(4,),
            ranges=[(-1.0, 1.0)],
            seed=3,
        )

    def _emitter(
        self,
        manager: PhysicsFeedbackManager | None = None,
        *,
        seed: int = 17,
    ) -> PhysicsFeedbackEmitter:
        manager = manager or PhysicsFeedbackManager(6)
        return PhysicsFeedbackEmitter(
            self._archive(),
            manager=manager,
            bounds=[(-1.0, 1.0)] * 6,
            sigma=0.05,
            seed=seed,
        )

    def test_manager_ranks_deduplicates_and_keeps_best_objective(self) -> None:
        manager = PhysicsFeedbackManager(2)
        solutions = np.asarray(
            [[0.1, 0.2], [0.3, 0.4], [0.1, 0.2], [0.5, 0.6]]
        )

        unique_count = manager.update_feedback(
            solutions,
            np.asarray([0.2, 0.4, 0.9, 0.1]),
        )

        self.assertEqual(unique_count, 3)
        np.testing.assert_array_equal(
            manager.mutation_pool,
            np.asarray([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        )
        np.testing.assert_array_equal(manager.objectives, [0.9, 0.4, 0.1])

    def test_manager_allocates_ranked_seeds_without_cross_emitter_reuse(self) -> None:
        manager = PhysicsFeedbackManager(2)
        solutions = np.arange(80, dtype=np.float64).reshape(40, 2) / 100.0
        manager.update_feedback(solutions, np.arange(40, dtype=np.float64))

        first = manager.allocate_seeds(16)
        second = manager.allocate_seeds(16)

        self.assertEqual(len(first), 16)
        self.assertEqual(len(second), 16)
        self.assertFalse({tuple(row) for row in first} & {tuple(row) for row in second})
        np.testing.assert_array_equal(first, solutions[::-1][:16])
        np.testing.assert_array_equal(second, solutions[::-1][16:32])

    def test_empty_pool_uses_reproducible_bounded_random_candidates(self) -> None:
        first = self._emitter(seed=5).ask()
        second = self._emitter(seed=5).ask()

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (32, 6))
        self.assertTrue(np.all(first >= -1.0))
        self.assertTrue(np.all(first <= 1.0))

    def test_full_allocation_returns_16_direct_and_16_paired_mutations(self) -> None:
        manager = PhysicsFeedbackManager(6)
        feedback = np.arange(120, dtype=np.float64).reshape(20, 6) / 100.0 - 0.6
        manager.update_feedback(feedback, np.arange(20, dtype=np.float64))
        emitter = self._emitter(manager)
        emitter._mutate_with_rejection = lambda center: center + 0.001

        candidates = emitter.ask()
        expected_direct = feedback[::-1][:16]

        np.testing.assert_array_equal(candidates[:16], expected_direct)
        np.testing.assert_allclose(candidates[16:], expected_direct + 0.001)

    def test_seed_shortage_uses_unique_directs_then_fills_with_mutations(self) -> None:
        manager = PhysicsFeedbackManager(6)
        feedback = np.asarray([[-0.5] * 6, [0.0] * 6, [0.5] * 6])
        manager.update_feedback(feedback, np.asarray([1.0, 3.0, 2.0]))
        emitter = self._emitter(manager)
        emitter._mutate_with_rejection = lambda center: center + 0.001

        candidates = emitter.ask()
        expected_direct = feedback[[1, 2, 0]]

        self.assertEqual(candidates.shape, (32, 6))
        np.testing.assert_array_equal(candidates[:3], expected_direct)
        np.testing.assert_allclose(candidates[3:6], expected_direct + 0.001)
        self.assertFalse(
            any(
                np.array_equal(candidate, seed)
                for candidate in candidates[6:]
                for seed in expected_direct
            )
        )

    def test_emitter_without_allocation_borrows_only_mutation_centers(self) -> None:
        manager = PhysicsFeedbackManager(6)
        feedback = np.linspace(-0.8, 0.8, 96).reshape(16, 6)
        manager.update_feedback(feedback, np.arange(16, dtype=np.float64))
        first = self._emitter(manager, seed=1)
        second = self._emitter(manager, seed=2)
        first._mutate_with_rejection = lambda center: center + 0.001
        second._mutate_with_rejection = lambda center: center + 0.001

        first_candidates = first.ask()
        second_candidates = second.ask()

        np.testing.assert_array_equal(first_candidates[:16], feedback[::-1])
        self.assertEqual(second_candidates.shape, (32, 6))
        self.assertFalse(
            any(
                np.array_equal(candidate, seed)
                for candidate in second_candidates
                for seed in feedback
            )
        )

    def test_feedback_mutation_is_reproducible_and_bounded(self) -> None:
        feedback = np.asarray([[-0.9] * 6, [0.1] * 6, [0.95] * 6])
        first_manager = PhysicsFeedbackManager(6)
        second_manager = PhysicsFeedbackManager(6)
        objectives = np.arange(3, dtype=np.float64)
        first_manager.update_feedback(feedback, objectives)
        second_manager.update_feedback(feedback, objectives)
        first = self._emitter(first_manager, seed=23)
        second = self._emitter(second_manager, seed=23)

        first_candidates = first.ask()
        second_candidates = second.ask()

        np.testing.assert_array_equal(first_candidates, second_candidates)
        self.assertTrue(np.all(first_candidates >= -1.0))
        self.assertTrue(np.all(first_candidates <= 1.0))

    def test_supports_pose_dimensions(self) -> None:
        for solution_dim in (6, 12, 18):
            with self.subTest(solution_dim=solution_dim):
                emitter = PhysicsFeedbackEmitter(
                    self._archive(solution_dim),
                    manager=PhysicsFeedbackManager(solution_dim),
                    bounds=[(-1.0, 1.0)] * solution_dim,
                    seed=7,
                )
                self.assertEqual(emitter.ask().shape, (32, solution_dim))

    def test_participates_in_standard_scheduler_ask_tell(self) -> None:
        emitter = self._emitter()
        scheduler = BanditScheduler(
            emitter.archive,
            [emitter],
            num_active=1,
            reselect="all",
        )

        solutions = scheduler.ask()
        scheduler.tell(
            np.linspace(0.0, 1.0, len(solutions)),
            solutions[:, :1],
        )

        self.assertEqual(solutions.shape, (emitter.batch_size, 6))
        self.assertGreater(len(emitter.archive), 0)

    def test_scheduler_emitters_share_global_ranked_allocation(self) -> None:
        archive = self._archive()
        manager = PhysicsFeedbackManager(6)
        feedback = np.arange(240, dtype=np.float64).reshape(40, 6) / 240.0
        manager.update_feedback(feedback, np.arange(40, dtype=np.float64))
        emitters = [
            PhysicsFeedbackEmitter(
                archive,
                manager=manager,
                bounds=[(-1.0, 1.0)] * 6,
                seed=seed,
            )
            for seed in (1, 2)
        ]
        scheduler = BanditScheduler(
            archive,
            emitters,
            num_active=2,
            reselect="all",
        )

        candidates = scheduler.ask()

        np.testing.assert_array_equal(candidates[:16], feedback[::-1][:16])
        np.testing.assert_array_equal(candidates[32:48], feedback[::-1][16:32])


if __name__ == "__main__":
    unittest.main()
