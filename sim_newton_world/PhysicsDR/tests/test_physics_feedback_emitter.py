from __future__ import annotations

import unittest

import numpy as np
from ribs.archives import GridArchive
from ribs.schedulers import BanditScheduler

from sim_newton_world.PhysicsDR.PhysicsFeedbackEmitter import (
    PhysicsFeedbackEmitter,
)


class PhysicsFeedbackEmitterTests(unittest.TestCase):
    def _emitter(self, *, seed: int = 17) -> PhysicsFeedbackEmitter:
        archive = GridArchive(
            solution_dim=6,
            dims=(4,),
            ranges=[(-1.0, 1.0)],
            seed=3,
        )
        return PhysicsFeedbackEmitter(
            archive,
            solution_dim=6,
            bounds=[(-1.0, 1.0)] * 6,
            batch_size=8,
            sigma=0.05,
            direct_seed_fraction=0.25,
            max_pool_size=3,
            seed=seed,
        )

    def test_empty_pool_uses_reproducible_bounded_random_candidates(self) -> None:
        first = self._emitter(seed=5).ask()
        second = self._emitter(seed=5).ask()

        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(first >= -1.0))
        self.assertTrue(np.all(first <= 1.0))

    def test_supports_pose_dimensions(self) -> None:
        for solution_dim in (6, 12, 18):
            with self.subTest(solution_dim=solution_dim):
                archive = GridArchive(
                    solution_dim=solution_dim,
                    dims=(4,),
                    ranges=[(-1.0, 1.0)],
                    seed=3,
                )
                emitter = PhysicsFeedbackEmitter(
                    archive,
                    solution_dim=solution_dim,
                    bounds=[(-1.0, 1.0)] * solution_dim,
                    batch_size=4,
                    seed=7,
                )
                self.assertEqual(emitter.ask().shape, (4, solution_dim))

    def test_feedback_pool_is_bounded_and_mutations_stay_in_bounds(self) -> None:
        emitter = self._emitter()
        feedback = np.linspace(-0.9, 0.9, 30).reshape(5, 6)

        added = emitter.add_feedback(feedback, np.arange(5.0))
        candidates = emitter.ask()

        self.assertEqual(added, 5)
        self.assertEqual(emitter.pool_size, 3)
        self.assertTrue(np.all(candidates >= -1.0))
        self.assertTrue(np.all(candidates <= 1.0))

    def test_feedback_mutation_is_reproducible(self) -> None:
        feedback = np.asarray([[-0.9] * 6, [0.1] * 6, [0.95] * 6])
        first = self._emitter(seed=23)
        second = self._emitter(seed=23)
        first.add_feedback(feedback)
        second.add_feedback(feedback)

        np.testing.assert_array_equal(first.ask(), second.ask())

    def test_direct_candidates_prefer_top_objective_from_latest_batch(self) -> None:
        emitter = self._emitter()
        feedback = np.asarray(
            [
                [-0.5] * 6,
                [0.25] * 6,
                [0.75] * 6,
            ]
        )
        emitter.add_feedback(
            feedback,
            np.asarray([0.1, 0.9, 0.2]),
            prefer_top=True,
        )

        candidates = emitter.ask()

        np.testing.assert_array_equal(candidates[0], feedback[1])
        np.testing.assert_array_equal(candidates[1], feedback[2])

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


if __name__ == "__main__":
    unittest.main()
