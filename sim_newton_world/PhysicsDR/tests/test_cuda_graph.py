from __future__ import annotations

import math
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.QD_Sampling import QD_Sampling
from sim_newton_world.PhysicsDR.core import ObjectGeometry, PLANE, WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import (
    NewtonBatchEvaluator,
    ValidationResult,
    accumulate_max_penetration,
    sample_terminal_contacts,
)
from sim_newton_world.src.config import load_config


REPOSITORY = Path(__file__).resolve().parents[3]
CONFIG = REPOSITORY / "sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml"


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

    def test_coacd_geoms_enable_and_forward_rotational_friction(self) -> None:
        batch = self.evaluator(False)._build_batch(
            [self.hypothesis.copy()], ("mug_tree",)
        )
        shape_ids = np.asarray(batch.shape_ids[0]["mug_tree"], dtype=np.int32)

        np.testing.assert_array_equal(
            batch.model.shape_material_friction_mode.numpy()[shape_ids],
            np.full(
                len(shape_ids),
                newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
                dtype=np.int32,
            ),
        )
        np.testing.assert_allclose(
            batch.model.shape_material_mu_torsional.numpy()[shape_ids],
            self.sampler.shape_config.mu_torsional,
        )
        np.testing.assert_allclose(
            batch.model.shape_material_mu_rolling.numpy()[shape_ids],
            self.sampler.shape_config.mu_rolling,
        )

        geom_to_shape = batch.solver.mjc_geom_to_newton_shape.numpy()[0]
        geom_mask = np.isin(geom_to_shape, shape_ids)
        np.testing.assert_array_equal(
            batch.solver.mjw_model.geom_condim.numpy()[geom_mask],
            np.full(np.count_nonzero(geom_mask), 6, dtype=np.int32),
        )
        np.testing.assert_allclose(
            batch.solver.mjw_model.geom_friction.numpy()[0, geom_mask, 1],
            self.sampler.shape_config.mu_torsional,
        )
        np.testing.assert_allclose(
            batch.solver.mjw_model.geom_friction.numpy()[0, geom_mask, 2],
            self.sampler.shape_config.mu_rolling,
        )

    def test_evaluate_matches_eager_execution(self) -> None:
        hypothesis = self.hypothesis.copy()
        hypothesis.poses["mug_tree"][2, 3] += 0.1
        eager = self.evaluator(False).evaluate([hypothesis.copy()], ("mug_tree",))
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.capture_launch",
            wraps=wp.capture_launch,
        ) as launch:
            graph = self.evaluator(True).evaluate([hypothesis.copy()], ("mug_tree",))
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
        np.testing.assert_array_equal(
            eager.terminal_required_contacts, graph.terminal_required_contacts
        )
        np.testing.assert_array_equal(
            eager.forbidden_contact_detected, graph.forbidden_contact_detected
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
        objective_config = replace(self.sampler.objective_config, max_penetration=1.0)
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
            [self.hypothesis.copy()],
            ("mug_tree",),
            objective_objects=("mug_tree",),
        )
        self.assertGreater(gated.max_penetrations[0], 0.0)
        self.assertEqual(gated.qualities[0], 0.0)
        self.assertGreater(gated_evaluator.sim_time, 0.0)

    def test_missing_final_parent_contact_sets_quality_to_zero(self) -> None:
        objective_config = replace(self.sampler.objective_config, max_penetration=1.0)
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            objective_config,
            device=self.sampler.device,
            use_cuda_graph=False,
        )
        contacting = self.hypothesis.copy()
        floating = self.hypothesis.copy()
        floating.poses["mug_tree"][2, 3] += 0.1

        evaluation = evaluator.evaluate(
            [contacting, floating],
            ("mug_tree",),
            objective_objects=("mug_tree",),
            required_contact_pairs=(("mug_tree", PLANE),),
        )

        np.testing.assert_array_equal(
            evaluation.terminal_required_contacts[:, 0], (True, False)
        )
        self.assertGreater(evaluation.qualities[0], 0.0)
        self.assertEqual(evaluation.qualities[1], 0.0)

    def test_every_optimized_object_requires_its_parent_contact(self) -> None:
        hypothesis = self.hypothesis.copy()
        hypothesis.poses["manipulated_cup"] = hypothesis.poses["mug_tree"].copy()
        hypothesis.poses["static_cup"][2, 3] += 2.0
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            replace(self.sampler.objective_config, max_penetration=1.0),
            device=self.sampler.device,
            use_cuda_graph=False,
        )

        evaluation = evaluator.evaluate(
            [hypothesis],
            ("mug_tree", "manipulated_cup", "static_cup"),
            objective_objects=("manipulated_cup", "static_cup"),
            kinematic_objects=("mug_tree",),
            required_contact_pairs=(
                ("manipulated_cup", "mug_tree"),
                ("static_cup", "mug_tree"),
            ),
        )

        np.testing.assert_array_equal(
            evaluation.terminal_required_contacts[0], (True, False)
        )
        expected_motion = np.mean(
            evaluation.linear_terms[0]
            + self.sampler.objective_config.rotation_weight
            * evaluation.angular_terms[0]
        )
        expected_drift = np.mean(evaluation.drift_terms[0])
        np.testing.assert_allclose(evaluation.motion_costs[0], expected_motion)
        np.testing.assert_allclose(evaluation.drift_costs[0], expected_drift)
        self.assertEqual(evaluation.qualities[0], 0.0)

    def test_forbidden_terminal_contact_sets_quality_to_zero(self) -> None:
        def evaluate(use_cuda_graph: bool):
            evaluator = NewtonBatchEvaluator(
                self.sampler.assets,
                self.sampler.shape_config,
                self.sampler.solver_config,
                replace(self.sampler.objective_config, max_penetration=1.0),
                device=self.sampler.device,
                use_cuda_graph=use_cuda_graph,
            )
            return evaluator.evaluate(
                [self.hypothesis.copy()],
                ("mug_tree",),
                objective_objects=("mug_tree",),
                forbidden_contact_pairs=(("mug_tree", PLANE),),
            )

        evaluation = evaluate(False)
        graph_evaluation = evaluate(True)

        np.testing.assert_array_equal(evaluation.forbidden_contact_detected, (True,))
        np.testing.assert_array_equal(
            graph_evaluation.forbidden_contact_detected,
            evaluation.forbidden_contact_detected,
        )
        np.testing.assert_allclose(graph_evaluation.qualities, evaluation.qualities)
        np.testing.assert_allclose(
            graph_evaluation.max_penetrations,
            evaluation.max_penetrations,
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertEqual(evaluation.qualities[0], 0.0)

    def test_contact_mapping_includes_every_collision_object_and_plane(self) -> None:
        evaluator = self.evaluator(False)
        batch = evaluator._build_batch([self.hypothesis.copy()], ("mug_tree",))

        geom_object_ids, _, _ = evaluator._contact_ids(
            batch, (("mug_tree", PLANE),), ()
        )
        geom_to_shape = batch.solver.mjc_geom_to_newton_shape.numpy()[0]
        for object_id, (name, shape_ids) in enumerate(batch.shape_ids[0].items()):
            geom_mask = np.isin(geom_to_shape, shape_ids)
            self.assertTrue(np.any(geom_mask), msg=name)
            np.testing.assert_array_equal(geom_object_ids[0, geom_mask], object_id)

    def test_penetration_is_accumulated_only_for_initial_window(self) -> None:
        evaluator = self.evaluator(False)
        duration = 0.2
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.launch",
            wraps=wp.launch,
        ) as launch:
            evaluator.evaluate(
                [self.hypothesis.copy()],
                ("mug_tree",),
                duration=duration,
            )

        penetration_launches = [
            call
            for call in launch.call_args_list
            if call.args and call.args[0] is accumulate_max_penetration
        ]
        frame_duration = (
            self.sampler.solver_config.sim_substeps
            * self.sampler.solver_config.dt
        )
        expected_steps = (
            math.ceil(
                self.sampler.objective_config.initial_penetration_window
                / frame_duration
            )
            * self.sampler.solver_config.sim_substeps
        )
        rollout_steps = math.ceil(duration / self.sampler.solver_config.dt)
        self.assertEqual(len(penetration_launches), expected_steps)
        self.assertLess(len(penetration_launches), rollout_steps)

    def test_contacts_are_sampled_only_for_terminal_window(self) -> None:
        evaluator = self.evaluator(False)
        duration = 0.2
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.launch",
            wraps=wp.launch,
        ) as launch:
            evaluator.evaluate(
                [self.hypothesis.copy()],
                ("mug_tree",),
                forbidden_contact_pairs=(("mug_tree", PLANE),),
                duration=duration,
            )

        contact_launches = [
            call
            for call in launch.call_args_list
            if call.args and call.args[0] is sample_terminal_contacts
        ]
        frame_duration = (
            self.sampler.solver_config.sim_substeps
            * self.sampler.solver_config.dt
        )
        expected_steps = (
            math.ceil(
                self.sampler.objective_config.terminal_contact_window
                / frame_duration
            )
            * self.sampler.solver_config.sim_substeps
        )
        rollout_steps = math.ceil(duration / self.sampler.solver_config.dt)
        self.assertEqual(len(contact_launches), expected_steps)
        self.assertLess(len(contact_launches), rollout_steps)

    def test_contact_rollout_captures_initial_rollout_and_terminal_graphs(self) -> None:
        evaluator = self.evaluator(True)
        with mock.patch.object(
            evaluator,
            "capture_sim",
            wraps=evaluator.capture_sim,
        ) as capture:
            evaluator.evaluate(
                [self.hypothesis.copy()],
                ("mug_tree",),
                forbidden_contact_pairs=(("mug_tree", PLANE),),
                duration=0.2,
            )

        self.assertEqual(capture.call_count, 3)

    def test_penetration_gates_mixed_batch_after_rollout(self) -> None:
        penetrating = self.hypothesis.copy()
        feasible = self.hypothesis.copy()
        feasible.poses["mug_tree"][2, 3] += 0.1
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            replace(self.sampler.objective_config, max_penetration=0.0),
            device=self.sampler.device,
            use_cuda_graph=False,
        )

        with mock.patch.object(
            evaluator, "_device_step", wraps=evaluator._device_step
        ) as step:
            evaluation = evaluator.evaluate(
                [penetrating, feasible], ("mug_tree",), objective_objects=("mug_tree",)
            )

        self.assertEqual(evaluation.qualities[0], 0.0)
        self.assertGreater(evaluation.qualities[1], 0.0)
        self.assertGreater(evaluation.max_penetrations[0], 0.0)
        self.assertEqual(evaluation.max_penetrations[1], 0.0)
        self.assertTrue(step.called)
        self.assertTrue(
            all(call.args[0].model.world_count == 2 for call in step.call_args_list)
        )

    def test_penetration_ignores_fixed_fixed_contacts(self) -> None:
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            replace(self.sampler.objective_config, max_penetration=0.0),
            device=self.sampler.device,
            use_cuda_graph=False,
        )

        evaluation = evaluator.evaluate(
            [self.hypothesis.copy()],
            ("mug_tree",),
            objective_objects=("mug_tree",),
            kinematic_objects=("mug_tree",),
        )

        self.assertEqual(evaluation.max_penetrations[0], 0.0)
        self.assertGreater(evaluation.qualities[0], 0.0)
        self.assertGreater(evaluator.sim_time, 0.0)

    def test_penetration_keeps_dynamic_fixed_contacts(self) -> None:
        hypothesis = self.hypothesis.copy()
        hypothesis.poses["manipulated_cup"] = hypothesis.poses["mug_tree"].copy()
        evaluator = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            self.sampler.solver_config,
            replace(self.sampler.objective_config, max_penetration=0.0),
            device=self.sampler.device,
            use_cuda_graph=False,
        )

        evaluation = evaluator.evaluate(
            [hypothesis],
            ("mug_tree", "manipulated_cup"),
            objective_objects=("manipulated_cup",),
            kinematic_objects=("mug_tree",),
        )

        self.assertGreater(evaluation.max_penetrations[0], 0.0)
        self.assertEqual(evaluation.qualities[0], 0.0)
        self.assertGreater(evaluator.sim_time, 0.0)

    def test_post_hoc_evaluation_matches_eager_execution(self) -> None:
        duration = 1.0 / self.sampler.solver_config.fps
        eager_evaluation = self.evaluator(False).evaluate(
            [self.hypothesis.copy()], ("mug_tree",), duration=duration
        )
        with mock.patch(
            "sim_newton_world.PhysicsDR.simulation.wp.capture_launch",
            wraps=wp.capture_launch,
        ) as launch:
            graph_evaluation = self.evaluator(True).evaluate(
                [self.hypothesis.copy()], ("mug_tree",), duration=duration
            )
        self.assertGreater(launch.call_count, 0)

        threshold = self.sampler.validation_config.quality_threshold
        eager = ValidationResult.from_evaluation(eager_evaluation, 0, threshold)
        graph = ValidationResult.from_evaluation(graph_evaluation, 0, threshold)
        self.assertEqual(eager.passed, graph.passed)
        self.assertEqual(eager.failure_reasons, graph.failure_reasons)
        np.testing.assert_allclose(
            [
                eager.quality,
                eager.motion_cost,
                eager.drift_cost,
                eager.max_penetration,
            ],
            [
                graph.quality,
                graph.motion_cost,
                graph.drift_cost,
                graph.max_penetration,
            ],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eager_evaluation.settled_poses[0]["mug_tree"],
            graph_evaluation.settled_poses[0]["mug_tree"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_geometry_signature_covers_ordered_parts_and_inertial_values(self) -> None:
        geometry = self.sampler.assets["mug_tree"].geometry
        identical = ObjectGeometry(
            mesh=geometry.mesh,
            convex_parts=geometry.convex_parts,
            mass=geometry.mass,
            com=geometry.com,
            inertia=geometry.inertia,
            extents=geometry.extents,
            render_collision_proxies=geometry.render_collision_proxies,
        )
        reordered = ObjectGeometry(
            mesh=geometry.mesh,
            convex_parts=tuple(reversed(geometry.convex_parts)),
            mass=geometry.mass,
            com=geometry.com,
            inertia=geometry.inertia,
            extents=geometry.extents,
            render_collision_proxies=geometry.render_collision_proxies,
        )
        heavier = ObjectGeometry(
            mesh=geometry.mesh,
            convex_parts=geometry.convex_parts,
            mass=geometry.mass * 1.01,
            com=geometry.com,
            inertia=geometry.inertia,
            extents=geometry.extents,
            render_collision_proxies=geometry.render_collision_proxies,
        )
        self.assertEqual(geometry.signature, identical.signature)
        self.assertNotEqual(geometry.signature, reordered.signature)
        self.assertNotEqual(geometry.signature, heavier.signature)

    def test_heterogeneous_cache_reuses_topology_after_world_reorder(self) -> None:
        names = ("mug_tree",)
        first = WorldHypothesis(
            poses={"mug_tree": self.sampler.assets["mug_tree"].nominal_pose.copy()}
        )
        second_pose = first.poses["mug_tree"].copy()
        second_pose[0, 3] += 0.04
        second = WorldHypothesis(
            poses={"mug_tree": second_pose},
            geometries={
                "mug_tree": self.sampler.assets["manipulated_cup"].geometry
            },
        )
        evaluator = self.evaluator(False)

        prepared = evaluator.prepare_batch([first, second], names)
        reordered = evaluator.prepare_batch([second, first], names)

        self.assertIs(prepared.batch, reordered.batch)
        np.testing.assert_array_equal(reordered.input_to_slot, [1, 0])
        part_counts = [
            len(prepared.batch.shape_ids[prepared.input_to_slot[index]]["mug_tree"])
            for index in range(2)
        ]
        self.assertEqual(
            part_counts,
            [
                len(self.sampler.assets["mug_tree"].convex_parts),
                len(self.sampler.assets["manipulated_cup"].convex_parts),
            ],
        )
        body_q = reordered.batch.state_in.body_q.numpy()
        for input_index, hypothesis in enumerate((second, first)):
            slot = reordered.input_to_slot[input_index]
            body_id = reordered.batch.body_ids[slot, 0]
            np.testing.assert_allclose(
                body_q[body_id, :3], hypothesis.poses["mug_tree"][:3, 3]
            )

    def test_heterogeneous_rollout_results_follow_input_order(self) -> None:
        names = ("mug_tree",)
        first = WorldHypothesis(
            poses={"mug_tree": self.sampler.assets["mug_tree"].nominal_pose.copy()}
        )
        second = WorldHypothesis(
            poses={
                "mug_tree": self.sampler.assets[
                    "manipulated_cup"
                ].nominal_pose.copy()
            },
            geometries={
                "mug_tree": self.sampler.assets["manipulated_cup"].geometry
            },
        )
        evaluator = self.evaluator(False)
        duration = 1.0 / self.sampler.solver_config.fps

        forward = evaluator.evaluate([first, second], names, duration=duration)
        reverse = evaluator.evaluate([second, first], names, duration=duration)

        for field in (
            "qualities",
            "motion_costs",
            "drift_costs",
            "max_penetrations",
            "linear_terms",
            "angular_terms",
            "terminal_required_contacts",
            "forbidden_contact_detected",
            "position_drifts",
            "rotation_drifts_deg",
            "drift_terms",
        ):
            np.testing.assert_allclose(
                getattr(reverse, field),
                getattr(forward, field)[::-1],
                rtol=1e-5,
                atol=1e-6,
            )
        for input_index in range(2):
            np.testing.assert_allclose(
                reverse.settled_poses[input_index]["mug_tree"],
                forward.settled_poses[1 - input_index]["mug_tree"],
                rtol=1e-5,
                atol=1e-6,
            )

    def test_cache_hit_after_rollout_matches_forced_fresh_build(self) -> None:
        names = ("mug_tree",)
        duration = 1.0 / self.sampler.solver_config.fps
        cached = self.evaluator(False)
        cached.evaluate([self.hypothesis.copy()], names, duration=duration)
        hit = cached.evaluate([self.hypothesis.copy()], names, duration=duration)
        fresh = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            replace(self.sampler.solver_config, batch_cache_max_entries=0),
            self.sampler.objective_config,
            device=self.sampler.device,
            use_cuda_graph=False,
        ).evaluate([self.hypothesis.copy()], names, duration=duration)

        for field in (
            "qualities",
            "motion_costs",
            "drift_costs",
            "max_penetrations",
            "linear_terms",
            "angular_terms",
            "terminal_required_contacts",
            "forbidden_contact_detected",
            "position_drifts",
            "rotation_drifts_deg",
            "drift_terms",
        ):
            np.testing.assert_allclose(
                getattr(hit, field), getattr(fresh, field), rtol=1e-5, atol=1e-6
            )
        np.testing.assert_allclose(
            hit.settled_poses[0]["mug_tree"],
            fresh.settled_poses[0]["mug_tree"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_lru_capacity_and_disabled_mode(self) -> None:
        names = ("mug_tree",)
        hypothesis = self.hypothesis.copy()
        evaluator = self.evaluator(False)
        first = evaluator.prepare_batch([hypothesis], names).batch
        evaluator.prepare_batch([hypothesis, hypothesis.copy()], names)
        self.assertEqual(len(evaluator._batch_cache), 1)
        self.assertIsNot(first, next(iter(evaluator._batch_cache.values())).batch)

        disabled = NewtonBatchEvaluator(
            self.sampler.assets,
            self.sampler.shape_config,
            replace(self.sampler.solver_config, batch_cache_max_entries=0),
            self.sampler.objective_config,
            device=self.sampler.device,
            use_cuda_graph=False,
        )
        one = disabled.prepare_batch([hypothesis], names).batch
        two = disabled.prepare_batch([hypothesis], names).batch
        self.assertIsNot(one, two)
        self.assertFalse(disabled._batch_cache)


if __name__ == "__main__":
    unittest.main()
