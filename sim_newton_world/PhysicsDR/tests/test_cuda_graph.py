from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.QD_Sampling import QD_Sampling
from sim_newton_world.PhysicsDR.core import WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.src.config import load_config


REPOSITORY = Path(__file__).resolve().parents[3]
CONFIG = REPOSITORY / "sim_newton_world/PhysicsDR/Config_InitialArchive.yaml"


class _FakeCapture:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.graph = None

    def __enter__(self):
        if self.fail:
            raise RuntimeError("capture unavailable")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.graph = object()


@unittest.skipUnless(wp.get_cuda_device_count() > 0, "CUDA is required")
class PhysicsCudaGraphConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config = load_config(CONFIG)
        config["simulation"]["duration"] = 1.0 / config["simulation"]["fps"]
        cls.sampler = QD_Sampling(config, repository=REPOSITORY)
        cls.hypothesis = WorldHypothesis(
            poses={
                name: asset.nominal_pose.copy()
                for name, asset in cls.sampler.assets.items()
            },
            com_offsets={name: np.zeros(3) for name in cls.sampler.assets},
        )

    @classmethod
    def evaluator(cls, use_cuda_graph: bool) -> NewtonBatchEvaluator:
        return NewtonBatchEvaluator(
            cls.sampler.assets,
            cls.sampler.shape_config,
            cls.sampler.solver_config,
            cls.sampler.objective_config,
            device=cls.sampler.device,
            use_cuda_graph=use_cuda_graph,
        )

    def test_graph_requires_even_sim_substeps(self) -> None:
        solver_config = replace(self.sampler.solver_config, sim_substeps=3)
        with self.assertRaises(ValueError):
            NewtonBatchEvaluator(
                self.sampler.assets,
                self.sampler.shape_config,
                solver_config,
                self.sampler.objective_config,
                device=self.sampler.device,
            )

    def test_disabled_graph_never_captures(self) -> None:
        evaluator = self.evaluator(False)
        batch = SimpleNamespace(state_in=object(), state_out=object())
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.ScopedCapture"
        ) as scoped_capture:
            self.assertIsNone(evaluator.capture_sim(batch))
        scoped_capture.assert_not_called()

    def test_capture_failure_falls_back_to_eager(self) -> None:
        evaluator = self.evaluator(True)
        batch = SimpleNamespace(state_in=object(), state_out=object())
        with (
            mock.patch(
                "sim_newton_world.PhysicsDR.simulation.wp.ScopedCapture",
                side_effect=lambda **_: _FakeCapture(fail=True),
            ),
            self.assertWarns(RuntimeWarning),
        ):
            self.assertIsNone(evaluator.capture_sim(batch))

    def test_disabled_and_non_cuda_modes_use_eager_execution(self) -> None:
        self.assertFalse(self.evaluator(False)._cuda_graph_enabled)
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            self.sampler.objective_config,
            device=wp.get_device("cpu"),
            use_cuda_graph=True,
        )
        self.assertFalse(evaluator._cuda_graph_enabled)

    def test_batch_build_does_not_create_newton_collision_pipeline(self) -> None:
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.newton.CollisionPipeline",
            side_effect=AssertionError("Newton collision pipeline must not be used"),
        ):
            batch = self.evaluator(False)._build_batch(
                [self.hypothesis.copy()], ("mug_tree",)
            )
        self.assertNotIn("pipeline", batch.__dict__)
        self.assertNotIn("contacts", batch.__dict__)

    def test_evaluate_matches_eager_execution(self) -> None:
        eager = self.evaluator(False).evaluate(
            [self.hypothesis.copy()], ("mug_tree",)
        )
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.capture_launch",
            wraps=wp.capture_launch,
        ) as launch:
            graph = self.evaluator(True).evaluate(
                [self.hypothesis.copy()], ("mug_tree",)
            )
        self.assertGreater(launch.call_count, 0)

        np.testing.assert_allclose(
            eager.qualities, graph.qualities, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.motion_costs, graph.motion_costs, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.linear_terms, graph.linear_terms, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.angular_terms, graph.angular_terms, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.drift_costs, graph.drift_costs, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.max_penetrations,
            graph.max_penetrations,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eager.position_drifts, graph.position_drifts, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.rotation_drifts_deg,
            graph.rotation_drifts_deg,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eager.drift_terms, graph.drift_terms, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            eager.settled_poses[0]["mug_tree"],
            graph.settled_poses[0]["mug_tree"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_quality_includes_pose_drift_and_penetration_gate(self) -> None:
        objective_config = replace(
            self.sampler.objective_config, max_penetration=1.0
        )
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            objective_config,
            device=self.sampler.device,
            use_cuda_graph=False,
        )
        evaluation = evaluator.evaluate(
            [self.hypothesis.copy()], ("mug_tree",), objective_objects=("mug_tree",)
        )

        before = self.hypothesis.poses["mug_tree"]
        after = evaluation.settled_poses[0]["mug_tree"]
        expected_position_drift = np.linalg.norm(after[:3, 3] - before[:3, 3])
        expected_rotation_drift_deg = np.rad2deg(
            Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).magnitude()
        )
        expected_drift = (
            expected_position_drift / objective_config.position_drift_scale
        ) ** 2 + objective_config.drift_rotation_weight * (
            expected_rotation_drift_deg / objective_config.rotation_drift_scale_deg
        ) ** 2
        expected_quality = 1.0 / (
            1.0
            + evaluation.motion_costs[0]
            + objective_config.drift_weight * expected_drift
        )

        np.testing.assert_allclose(
            evaluation.position_drifts[0, 0], expected_position_drift, atol=1e-6
        )
        np.testing.assert_allclose(
            evaluation.rotation_drifts_deg[0, 0],
            expected_rotation_drift_deg,
            atol=1e-4,
        )
        np.testing.assert_allclose(evaluation.drift_costs[0], expected_drift, rtol=1e-4)
        np.testing.assert_allclose(evaluation.qualities[0], expected_quality, rtol=1e-5)

        gated_evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            replace(objective_config, max_penetration=0.0),
            device=self.sampler.device,
            use_cuda_graph=False,
        )
        gated = gated_evaluator.evaluate(
            [self.hypothesis.copy()], ("mug_tree",), objective_objects=("mug_tree",)
        )
        self.assertGreater(gated.max_penetrations[0], 0.0)
        self.assertEqual(gated.qualities[0], 0.0)

    def test_validate_matches_eager_execution(self) -> None:
        config = replace(
            self.sampler.validation_config,
            duration=1.0 / self.sampler.solver_config.fps,
            tail_duration=1.0 / self.sampler.solver_config.fps,
            sample_stride=10,
        )
        eager_results, eager_poses = self.evaluator(False).validate(
            [self.hypothesis.copy()], ("mug_tree",), (), config
        )
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.capture_launch",
            wraps=wp.capture_launch,
        ) as launch:
            graph_results, graph_poses = self.evaluator(True).validate(
                [self.hypothesis.copy()], ("mug_tree",), (), config
            )
        self.assertGreater(launch.call_count, 0)

        eager = eager_results[0]
        graph = graph_results[0]
        self.assertEqual(eager.passed, graph.passed)
        self.assertEqual(eager.non_finite_state, graph.non_finite_state)
        self.assertEqual(eager.contact_persistence, graph.contact_persistence)
        self.assertEqual(eager.failure_reasons, graph.failure_reasons)
        np.testing.assert_allclose(
            [
                eager.max_penetration,
                eager.max_linear_speed,
                eager.max_angular_speed,
                eager.max_position_drift,
                eager.max_rotation_drift_deg,
            ],
            [
                graph.max_penetration,
                graph.max_linear_speed,
                graph.max_angular_speed,
                graph.max_position_drift,
                graph.max_rotation_drift_deg,
            ],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eager_poses[0]["mug_tree"],
            graph_poses[0]["mug_tree"],
            rtol=1e-5,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
