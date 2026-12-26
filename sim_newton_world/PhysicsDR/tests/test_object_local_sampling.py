from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.QD_Sampling import QD_Sampling
from sim_newton_world.PhysicsDR.core import (
    PLANE,
    ContactConstraints,
    UNTEXTURED_MESH_COLOR,
    DescriptorEntry,
    DiversityConfig,
    HypothesisCodec,
    MeshCatalog,
    MeshConfig,
    MotionObjectiveConfig,
    PoseDescriptor,
    QDConfig,
    SceneGraphPlan,
    SearchBounds,
    SolverConfig,
    StagePlan,
    ValidationConfig,
    WorldHypothesis,
    _collision_proxy_debug_color,
    newton_world_pose,
    sam3d_local_vertices,
    sam3d_camera_pose_to_newton_world,
)
from sim_newton_world.PhysicsDR.simulation import confirmed_terminal_contacts


REPOSITORY = Path(__file__).resolve().parents[3]
DATASET = REPOSITORY / "source_worlds/WorldSampler/dataset/ExtractCupOnRack"
RECONSTRUCTION = DATASET / "MV_SAM3D"
SCENE_OBJECT_IDS = SceneGraphPlan(
    DATASET / "scene_graph_artifacts/optimization_plan.json"
).object_names


class Sam3DAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assets = MeshCatalog(MeshConfig(reconstruction_dir=RECONSTRUCTION)).load(
            SCENE_OBJECT_IDS
        )

    def test_inertial_properties_use_watertight_coacd_parts(self) -> None:
        for asset in self.assets.values():
            self.assertGreater(asset.mass, 0.0)
            self.assertTrue(np.all(np.isfinite(asset.com)))
            self.assertTrue(np.all(np.linalg.eigvalsh(asset.inertia) > 0.0))

    def test_cup_textures_keep_their_object_identity(self) -> None:
        white_cup = self.assets["manipulated_cup"].mesh
        red_cup = self.assets["static_cup"].mesh

        self.assertIsNotNone(white_cup.uvs)
        self.assertIsNotNone(red_cup.uvs)
        self.assertIsNotNone(white_cup.texture)
        self.assertIsNotNone(red_cup.texture)
        self.assertNotEqual(white_cup.texture_hash, red_cup.texture_hash)

        white_mean = np.asarray(white_cup.texture).mean(axis=(0, 1))
        red_mean = np.asarray(red_cup.texture).mean(axis=(0, 1))
        self.assertLess(float(np.ptp(white_mean)), 15.0)
        self.assertGreater(float(red_mean[0]), 5.0 * float(red_mean[1]))

    def test_render_fallback_and_collision_proxy_colors_are_not_semantic(self) -> None:
        self.assertEqual(UNTEXTURED_MESH_COLOR, (0.6, 0.6, 0.6))
        expected = [
            _collision_proxy_debug_color("manipulated_cup", part_index)
            for part_index in range(len(self.assets["manipulated_cup"].convex_parts))
        ]
        actual = [
            tuple(part.color) for part in self.assets["manipulated_cup"].convex_parts
        ]
        np.testing.assert_allclose(actual, expected)
        self.assertGreater(len(set(actual)), 1)

    def test_canonical_assets_reconstruct_world_meshes(self) -> None:
        for name in SCENE_OBJECT_IDS:
            object_dir = RECONSTRUCTION / name
            canonical = trimesh.load(
                object_dir / "result.obj", force="mesh", process=False
            )
            world = trimesh.load(
                object_dir / "mesh_World_frame/object_world.obj",
                force="mesh",
                process=False,
            )
            with np.load(object_dir / "params.npz", allow_pickle=False) as params:
                local = sam3d_local_vertices(
                    canonical.vertices, np.asarray(params["scale"]).reshape(3)
                )
                pose = newton_world_pose(
                    np.asarray(params["translation"]).reshape(3),
                    np.asarray(params["rotation"]).reshape(4),
                )
            reconstructed = local @ pose[:3, :3].T + pose[:3, 3]
            error = np.max(
                np.linalg.norm(reconstructed - np.asarray(world.vertices), axis=1)
            )
            self.assertLess(error, 1.0e-6, msg=f"{name}: {error}")


class ObjectLocalSamplingTests(unittest.TestCase):
    def test_scene_graph_expands_joint_conditioning_into_mesh_objects(self) -> None:
        steps = [
            {"unit": ["B", "A"], "conditioned_on": [PLANE]},
            {"unit": ["C"], "conditioned_on": ["joint:A+B"]},
        ]
        relations = [
            {"source": PLANE, "target": "A", "relation": "stack"},
            {"source": PLANE, "target": "B", "relation": "stack"},
            {"source": "A", "target": "C", "relation": "stack"},
            {"source": "B", "target": "C", "relation": "touch"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / "plan.json"
            relations_path = Path(directory) / "relations.json"
            plan_path.write_text(json.dumps({"steps": steps}))
            relations_path.write_text(json.dumps({"relations": relations}))
            plan = SceneGraphPlan(plan_path, relations_path=relations_path)
        self.assertEqual(plan.object_names, ("B", "A", "C"))
        self.assertEqual(plan.stages[1].conditioned_on, ("B", "A"))
        self.assertEqual(plan.stages[1].required_contact_pairs, (("C", "A"),))
        self.assertEqual(plan.stages[1].allowed_contact_pairs, (("C", "B"),))

    def setUp(self) -> None:
        nominal = np.eye(4)
        nominal[:3, :3] = Rotation.from_euler(
            "xyz", (20.0, -15.0, 35.0), degrees=True
        ).as_matrix()
        nominal[:3, 3] = (0.3, -0.1, 0.2)
        self.nominal = nominal
        self.assets = {
            "object": SimpleNamespace(
                nominal_pose=nominal,
                extents=np.asarray((0.2, 0.3, 0.4)),
            )
        }
        self.bounds = {
            "object": SearchBounds(
                translation=np.asarray((0.02, 0.03, 0.04)),
                rotation=np.deg2rad((10.0, 12.0, 14.0)),
            )
        }
        self.plan = StagePlan(
            index=0,
            unit=("object",),
            conditioned_on=(PLANE,),
        )

    def test_identity_solution_returns_nominal_pose(self) -> None:
        hypothesis = HypothesisCodec(self.plan, self.assets, self.bounds).decode(
            np.zeros(6)
        )
        np.testing.assert_allclose(hypothesis.poses["object"], self.nominal)
        self.assertEqual(hypothesis.geometries, {})

    def test_pose_perturbation_is_right_multiplied(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4))
        hypothesis = HypothesisCodec(self.plan, self.assets, self.bounds).decode(
            solution
        )
        delta = np.eye(4)
        delta[:3, 3] = solution[:3] * self.bounds["object"].translation
        delta[:3, :3] = Rotation.from_rotvec(
            solution[3:6] * self.bounds["object"].rotation
        ).as_matrix()
        np.testing.assert_allclose(
            hypothesis.poses["object"], self.nominal @ delta, atol=1.0e-12
        )

    def test_codec_round_trip_preserves_object_local_solution(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4))
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)

        encoded = codec.encode(codec.decode(solution))

        np.testing.assert_allclose(encoded, solution, atol=1.0e-12)
        np.testing.assert_allclose(
            codec.decode(encoded).poses["object"],
            codec.decode(solution).poses["object"],
            atol=1.0e-12,
        )

    def test_codec_encode_does_not_clip_out_of_bounds_pose(self) -> None:
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)
        hypothesis = codec.decode(np.zeros(6))
        local_delta = np.eye(4)
        local_delta[0, 3] = 1.25 * self.bounds["object"].translation[0]
        hypothesis.poses["object"] = self.nominal @ local_delta

        encoded = codec.encode(hypothesis)

        self.assertAlmostEqual(encoded[0], 1.25)

    def test_codec_decodes_coordinates_beyond_nominal_bounds(self) -> None:
        solution = np.full(6, 1.05)
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)

        replayed = codec.decode(solution)

        np.testing.assert_allclose(codec.encode(replayed), solution, atol=1.0e-12)

    def test_codec_rejects_nonfinite_solution(self) -> None:
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)
        solution = np.zeros(6)
        solution[0] = np.nan

        with self.assertRaisesRegex(ValueError, "finite"):
            codec.decode(solution)

    def test_codec_and_descriptor_use_stage_reference_pose(self) -> None:
        reference = self.nominal.copy()
        reference[:3, 3] += (0.04, -0.02, 0.01)
        references = {"object": reference}
        codec = HypothesisCodec(
            self.plan,
            self.assets,
            self.bounds,
            reference_poses=references,
        )
        descriptor = PoseDescriptor(
            (DescriptorEntry("object"),),
            self.assets,
            self.bounds,
            reference_poses=references,
        )
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4))

        hypothesis = codec.decode(solution)

        np.testing.assert_allclose(codec.decode(np.zeros(6)).poses["object"], reference)
        np.testing.assert_allclose(codec.encode(hypothesis), solution, atol=1.0e-12)
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[:3], atol=1.0e-12
        )

    def test_descriptor_recovers_local_pose_coordinates(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4))
        hypothesis = HypothesisCodec(self.plan, self.assets, self.bounds).decode(
            solution
        )
        descriptor = PoseDescriptor(
            (DescriptorEntry("object"),), self.assets, self.bounds
        )
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[:3], atol=1.0e-12
        )
        self.assertEqual(descriptor.dimension, 3)

    def test_conditioned_parent_is_not_used_for_object_perturbation(self) -> None:
        parent = np.eye(4)
        parent[:3, :3] = Rotation.from_euler("z", 60.0, degrees=True).as_matrix()
        parent[:3, 3] = (0.2, 0.1, 0.05)
        child = self.nominal.copy()
        assets = {
            "parent": SimpleNamespace(nominal_pose=parent, extents=np.ones(3)),
            "object": SimpleNamespace(
                nominal_pose=child,
                extents=self.assets["object"].extents,
            ),
        }
        plan = StagePlan(
            index=1,
            unit=("object",),
            conditioned_on=("parent",),
        )
        solution = np.asarray((0.4, 0.2, -0.3, -0.2, 0.1, 0.3))
        hypothesis = HypothesisCodec(plan, assets, self.bounds).decode(solution)
        descriptor = PoseDescriptor((DescriptorEntry("object"),), assets, self.bounds)
        expected_delta = np.eye(4)
        expected_delta[:3, 3] = solution[:3] * self.bounds["object"].translation
        expected_delta[:3, :3] = Rotation.from_rotvec(
            solution[3:6] * self.bounds["object"].rotation
        ).as_matrix()
        np.testing.assert_allclose(
            hypothesis.poses["object"], child @ expected_delta, atol=1.0e-12
        )
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[:3], atol=1.0e-12
        )

    def test_rotation_is_only_included_when_configured(self) -> None:
        solution = np.asarray((0.5, -0.25, 0.75, 0.2, -0.3, 0.4))
        hypothesis = HypothesisCodec(self.plan, self.assets, self.bounds).decode(
            solution
        )
        descriptor = PoseDescriptor(
            (DescriptorEntry("object"),),
            self.assets,
            self.bounds,
            DiversityConfig.from_mapping(
                {"translation": ["x", "z"], "rotation": ["y"]}
            ),
        )
        np.testing.assert_allclose(
            descriptor.measure(hypothesis), solution[[0, 2, 4]], atol=1.0e-12
        )

    def test_descriptor_dimension_scales_with_all_optimized_objects(self) -> None:
        second_nominal = self.nominal.copy()
        second_nominal[:3, 3] += (0.1, 0.0, 0.0)
        assets = {
            **self.assets,
            "second": SimpleNamespace(
                nominal_pose=second_nominal,
                extents=np.asarray((0.2, 0.3, 0.4)),
            ),
        }
        bounds = {**self.bounds, "second": self.bounds["object"]}
        descriptor = PoseDescriptor(
            (
                DescriptorEntry("object"),
                DescriptorEntry("second"),
            ),
            assets,
            bounds,
        )
        self.assertEqual(descriptor.dimension, 2 * 3)

    def test_joint_stage_descriptor_uses_first_optimized_object(self) -> None:
        plan = StagePlan(
            index=1,
            unit=("first", "second"),
            conditioned_on=("parent",),
        )
        entries = QD_Sampling._descriptor_for_stage(plan)
        self.assertEqual([entry.object_name for entry in entries], ["first"])

    def test_joint_stage_diversity_is_xyz_translation_only(self) -> None:
        plan = StagePlan(
            index=1,
            unit=("first", "second"),
            conditioned_on=("parent",),
        )
        configured = DiversityConfig.from_mapping(
            {"translation": ["x"], "rotation": ["y", "z"]}
        )
        diversity = QD_Sampling._diversity_for_stage(plan, configured)
        self.assertEqual(diversity.translation_axes, (0, 1, 2))
        self.assertEqual(diversity.rotation_axes, ())
        self.assertEqual(diversity.dimensions_per_object, 3)

    def test_stage_contact_pairs_expand_all_optimized_objects(self) -> None:
        plan = StagePlan(
            index=1,
            unit=("manipulated_cup", "static_cup"),
            conditioned_on=("mug_tree",),
        )
        self.assertEqual(
            plan.required_contact_pairs,
            (
                ("manipulated_cup", "mug_tree"),
                ("static_cup", "mug_tree"),
            ),
        )
        constraints = plan.contact_constraints(
            ("mug_tree", "manipulated_cup", "static_cup", PLANE)
        )
        self.assertEqual(
            constraints.allowed,
            (("manipulated_cup", "static_cup"),),
        )
        self.assertEqual(
            constraints.forbidden,
            (
                ("manipulated_cup", PLANE),
                ("static_cup", PLANE),
            ),
        )

    def test_terminal_contact_confirmation_filters_one_step_jitter(self) -> None:
        samples = np.zeros((3, 10, 1), dtype=np.int32)
        samples[0, -1, 0] = 1
        samples[1, -2:, 0] = 1
        samples[2, (-3, -1), 0] = 1

        confirmed = confirmed_terminal_contacts(samples, 1, 10)

        np.testing.assert_array_equal(confirmed[:, 0], (False, True, False))

    def test_optimization_plan_derives_full_scene_contact_constraints(self) -> None:
        scene_graph = SceneGraphPlan(
            DATASET / "scene_graph_artifacts/optimization_plan.json"
        )

        self.assertEqual(
            scene_graph.object_names,
            ("mug_tree", "manipulated_cup", "static_cup"),
        )
        constraints = scene_graph.contact_constraints(
            (*scene_graph.object_names, PLANE)
        )

        self.assertEqual(
            constraints.required,
            (
                ("mug_tree", PLANE),
                ("manipulated_cup", "mug_tree"),
                ("static_cup", "mug_tree"),
            ),
        )
        self.assertEqual(
            constraints.allowed,
            (("manipulated_cup", "static_cup"),),
        )
        self.assertEqual(
            constraints.forbidden,
            (
                ("manipulated_cup", PLANE),
                ("static_cup", PLANE),
            ),
        )

    def test_single_object_stage_keeps_configured_diversity(self) -> None:
        configured = DiversityConfig.from_mapping(
            {"translation": ["x"], "rotation": ["z"]}
        )
        diversity = QD_Sampling._diversity_for_stage(self.plan, configured)
        self.assertIs(diversity, configured)
        entries = QD_Sampling._descriptor_for_stage(self.plan)
        self.assertEqual([entry.object_name for entry in entries], ["object"])

    def test_diversity_source_is_not_configurable(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            DiversityConfig.from_mapping(
                {
                    "source": "settled_pose",
                    "translation": ["x", "y", "z"],
                    "rotation": [],
                }
            )

    def test_qd_early_stop_config(self) -> None:
        config = QDConfig.from_mapping(
            {
                "single_object_emitters": 128,
                "multi_object_emitters": 64,
                "early_stop": {
                    "enabled": True,
                    "top_k": 16,
                    "min_iterations": 30,
                    "patience": 5,
                    "min_delta": 0.05,
                    "min_best_quality": 0.8,
                },
            }
        )
        self.assertEqual(config.single_object_emitters, 128)
        self.assertEqual(config.multi_object_emitters, 64)
        self.assertTrue(config.early_stop.enabled)
        self.assertEqual(config.early_stop.top_k, 16)
        self.assertEqual(config.early_stop.min_iterations, 30)
        self.assertEqual(config.early_stop.patience, 5)
        self.assertEqual(config.early_stop.min_delta, 0.05)
        self.assertEqual(config.early_stop.min_best_quality, 0.8)

    def test_historical_batch_limit_does_not_affect_qd_config(self) -> None:
        # Saved run_config.json files must remain readable after removing QD splitting.
        self.assertEqual(QDConfig.from_mapping({"max_worlds_per_batch": 128}), QDConfig.from_mapping({}))

    def test_qd_physics_feedback_config(self) -> None:
        config = QDConfig.from_mapping(
            {
                "single_object_emitters": 5,
                "multi_object_emitters": 5,
                "physics_feedback": {
                    "enabled": True,
                    "sigma": 0.04,
                },
            }
        )
        self.assertTrue(config.physics_feedback.enabled)
        self.assertEqual(config.physics_feedback.sigma, 0.04)
        self.assertEqual(config.physics_feedback.bound_slack, 0.0)

    def test_feedback_admission_and_physics_priority(
        self,
    ) -> None:
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)
        sampler = object.__new__(QD_Sampling)
        sampler.objective_config = MotionObjectiveConfig(max_penetration=0.002)
        hypotheses = [codec.decode(np.zeros(6)) for _ in range(8)]
        settled = []
        normalized_x = (0.2, 0.2, 0.2, 1.2, 0.2, 0.2, 0.2, 0.2)
        for value in normalized_x:
            pose = self.nominal.copy()
            pose[:3, 3] += self.nominal[:3, :3] @ np.asarray(
                (value * self.bounds["object"].translation[0], 0.0, 0.0)
            )
            settled.append({"object": pose})
        settled[4]["object"] = np.full((4, 4), np.nan)
        evaluation = SimpleNamespace(
            qualities=np.asarray(
                [0.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, np.inf]
            ),
            terminal_required_contacts=np.asarray(
                [[True], [True], [True], [True], [True], [False], [True], [True]]
            ),
            forbidden_contact_detected=np.asarray(
                [False, False, False, False, False, False, True, False]
            ),
            terminal_forbidden_contacts=np.asarray([[False], [False], [False], [False], [False], [False], [True], [False]]),
            max_penetrations=np.full(8, 0.001),
            motion_costs=np.zeros(8),
            drift_costs=np.zeros(8),
            settled_poses=tuple(settled),
        )

        solutions, objectives, priorities, stats = sampler._collect_physics_feedback(
            codec, self.plan, hypotheses, evaluation
        )

        self.assertEqual(
            stats,
            {
                "collected": 8,
                "accepted": 6,
                "rejected_nonfinite": 2,
            },
        )
        np.testing.assert_allclose(solutions[::2, 0], (0.2, 0.2, 0.2, 1.2, 0.2, 0.2))
        np.testing.assert_allclose(solutions[1::2], 0.0, atol=1.0e-12)
        np.testing.assert_allclose(solutions[:, 1:], 0.0, atol=1.0e-12)
        np.testing.assert_array_equal(
            objectives, np.repeat([0.0, 0.9, 0.8, 0.7, 0.5, 0.4], 2)
        )
        self.assertEqual(priorities[0], 0.0)
        self.assertGreater(priorities[2], priorities[0])

    def test_objective_diagnostics_report_shapes_and_physical_ranges(self) -> None:
        sampler = object.__new__(QD_Sampling)
        sampler.objective_config = SimpleNamespace(
            drift_weight=2.0,
            linear_scale=lambda _name: 0.05,
            angular_scale=lambda _name: 0.5,
        )
        evaluation = SimpleNamespace(
            motion_costs=np.asarray([1.0, 3.0]),
            drift_costs=np.asarray([0.5, 1.0]),
            linear_terms=np.asarray([[1.0], [3.0]]),
            angular_terms=np.asarray([[1.0], [3.0]]),
            position_drifts=np.asarray([[0.01], [0.03]]),
            rotation_drifts_deg=np.asarray([[2.0], [6.0]]),
            drift_terms=np.asarray([[0.5], [1.0]]),
        )

        with mock.patch("builtins.print") as print_mock:
            sampler._print_objective_diagnostics(evaluation, ("object",))

        loss_line, motion_line, drift_line = [
            call.args[0] for call in print_mock.call_args_list
        ]
        self.assertIn("[objective_loss]", loss_line)
        self.assertIn("shape=2", loss_line)
        self.assertIn("range=[2,5]", loss_line)
        self.assertIn("mean_linear_m_s(shape=2x1", motion_line)
        self.assertIn("range=[0.05,0.15]", motion_line)
        self.assertIn("mean_angular_rad_s(shape=2x1", motion_line)
        self.assertIn("range=[0.5,1.5]", motion_line)
        self.assertIn("[objective_pose_drift]", drift_line)
        self.assertIn("position_m(shape=2x1", drift_line)
        self.assertIn("rotation_deg(shape=2x1", drift_line)

    def test_qd_config_rejects_legacy_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "centroids"):
            QDConfig.from_mapping({"centroids": 256})

    def test_validation_uses_one_quality_threshold(self) -> None:
        config = ValidationConfig.from_mapping(
            {
                "duration": 1.5,
                "batch_size": 32,
                "top_k_per_stage": 8,
                "quality_threshold": 0.75,
            }
        )
        self.assertEqual(config.duration, 1.5)
        self.assertEqual(config.quality_threshold, 0.75)

    def test_motion_objective_accepts_positive_constraint_windows(self) -> None:
        config = MotionObjectiveConfig.from_mapping(
            {
                "initial_penetration_window": 0.1,
                "terminal_contact_window": 0.2,
            }
        )
        self.assertEqual(config.initial_penetration_window, 0.1)
        self.assertEqual(config.terminal_contact_window, 0.2)
        with self.assertRaisesRegex(ValueError, "initial_penetration_window"):
            MotionObjectiveConfig.from_mapping({"initial_penetration_window": 0.0})
        with self.assertRaisesRegex(ValueError, "terminal_contact_window"):
            MotionObjectiveConfig.from_mapping({"terminal_contact_window": -1.0})

    def test_solver_config_accepts_nonnegative_dof_damping(self) -> None:
        config = SolverConfig.from_mapping({"dof_damping": 2000.0})
        self.assertEqual(config.dof_damping, 2000.0)
        with self.assertRaisesRegex(ValueError, "dof_damping"):
            SolverConfig.from_mapping({"dof_damping": -1.0})

    def test_post_hoc_validation_reuses_full_world_evaluation(self) -> None:
        evaluation = SimpleNamespace(
            qualities=np.asarray([0.8, 0.79]),
            motion_costs=np.asarray([0.1, 0.2]),
            drift_costs=np.asarray([0.05, 0.1]),
            max_penetrations=np.asarray([0.0, 0.003]),
        )
        sampler = object.__new__(QD_Sampling)
        sampler.composites = {
            10: SimpleNamespace(composite_id=10, hypothesis=object()),
            11: SimpleNamespace(composite_id=11, hypothesis=object()),
        }
        sampler.validation_config = ValidationConfig(
            batch_size=16,
            duration=1.0,
            quality_threshold=0.8,
        )
        sampler.evaluator = SimpleNamespace(
            evaluate=mock.Mock(return_value=evaluation),
            geometry_signature=mock.Mock(return_value="same"),
        )
        sampler.scene_graph = SimpleNamespace(
            contact_constraints=mock.Mock(
                return_value=SimpleNamespace(
                    required=(
                        ("mug_tree", PLANE),
                        ("manipulated_cup", "mug_tree"),
                        ("static_cup", "mug_tree"),
                    ),
                    forbidden=(
                        ("manipulated_cup", PLANE),
                        ("static_cup", PLANE),
                    ),
                )
            )
        )
        sampler.object_names = SCENE_OBJECT_IDS
        sampler.validation_results = {}
        sampler.validated_composite_ids = []
        sampler.stage_results = (
            SimpleNamespace(
                plan=StagePlan(
                    1,
                    ("manipulated_cup", "static_cup"),
                    ("mug_tree",),
                )
            ),
        )

        sampler._validate_composites()

        sampler.evaluator.evaluate.assert_called_once_with(
            [record.hypothesis for record in sampler.composites.values()],
            simulated_objects=SCENE_OBJECT_IDS,
            objective_objects=("manipulated_cup", "static_cup"),
            required_contact_pairs=(
                ("mug_tree", PLANE),
                ("manipulated_cup", "mug_tree"),
                ("static_cup", "mug_tree"),
            ),
            forbidden_contact_pairs=(
                ("manipulated_cup", PLANE),
                ("static_cup", PLANE),
            ),
            duration=1.0,
        )
        self.assertEqual(sampler.validated_composite_ids, [10])
        self.assertTrue(sampler.validation_results[10].passed)
        self.assertEqual(
            sampler.validation_results[11].failure_reasons,
            ("quality_below_threshold",),
        )

    def test_validation_groups_geometry_and_restores_composite_order(self) -> None:
        hypotheses = [
            SimpleNamespace(signature="A", quality=0.9),
            SimpleNamespace(signature="B", quality=0.2),
            SimpleNamespace(signature="A", quality=0.8),
        ]

        def evaluate(batch, **_):
            qualities = np.asarray([item.quality for item in batch])
            return SimpleNamespace(
                qualities=qualities,
                motion_costs=np.zeros(len(batch)),
                drift_costs=np.zeros(len(batch)),
                max_penetrations=np.zeros(len(batch)),
            )

        sampler = object.__new__(QD_Sampling)
        sampler.composites = {
            index: SimpleNamespace(composite_id=index, hypothesis=hypothesis)
            for index, hypothesis in enumerate(hypotheses)
        }
        sampler.validation_config = ValidationConfig(
            batch_size=2, duration=1.0, quality_threshold=0.5
        )
        sampler.evaluator = SimpleNamespace(
            geometry_signature=lambda hypothesis, _: hypothesis.signature,
            evaluate=mock.Mock(side_effect=evaluate),
        )
        sampler.scene_graph = SimpleNamespace(
            contact_constraints=lambda _: SimpleNamespace(required=(), forbidden=())
        )
        sampler.object_names = ("object",)
        sampler.stage_results = (
            SimpleNamespace(plan=StagePlan(0, ("object",), (PLANE,))),
        )
        sampler.validation_results = {}
        sampler.validated_composite_ids = []

        sampler._validate_composites()

        self.assertEqual(list(sampler.validation_results), [0, 1, 2])
        self.assertEqual(sampler.validated_composite_ids, [0, 2])
        calls = sampler.evaluator.evaluate.call_args_list
        self.assertEqual([item.signature for item in calls[0].args[0]], ["A", "A"])
        self.assertEqual([item.signature for item in calls[1].args[0]], ["B"])

    def test_codec_is_fixed_to_six_pose_dimensions(self) -> None:
        codec = HypothesisCodec(self.plan, self.assets, self.bounds)
        self.assertEqual(codec.solution_dim, 6)
        with self.assertRaises(ValueError):
            codec.decode(np.zeros(9))

    def test_stage_composition_transports_child_with_parent(self) -> None:
        parent_nominal = np.eye(4)
        child_nominal = np.eye(4)
        child_nominal[:3, 3] = (0.1, 0.2, 0.3)
        reference_parent = parent_nominal.copy()
        reference_parent[:3, :3] = Rotation.from_euler(
            "z", 15.0, degrees=True
        ).as_matrix()
        reference_parent[:3, 3] = (0.02, -0.01, 0.005)
        parent_settled = parent_nominal.copy()
        parent_settled[:3, :3] = Rotation.from_euler(
            "z", 30.0, degrees=True
        ).as_matrix()
        parent_settled[:3, 3] = (0.05, -0.02, 0.01)
        child_settled = child_nominal.copy()
        child_settled[:3, 3] += (0.0, 0.01, -0.02)

        def hypothesis(parent_pose, child_pose):
            return WorldHypothesis(
                poses={"parent": parent_pose.copy(), "child": child_pose.copy()},
            )

        parent_sampled = reference_parent.copy()
        parent_sampled[:3, 3] += (0.01, 0.02, -0.005)
        first_record = SimpleNamespace(
            record_id=1,
            sampled_hypothesis=hypothesis(parent_sampled, child_nominal),
            settled_hypothesis=lambda: hypothesis(parent_settled, child_nominal),
        )
        second_record = SimpleNamespace(
            record_id=2,
            sampled_hypothesis=hypothesis(reference_parent, child_nominal),
            settled_hypothesis=lambda: hypothesis(reference_parent, child_settled),
        )
        first_archive = object()
        second_archive = object()
        sampler = object.__new__(QD_Sampling)
        sampler.stage_results = (
            SimpleNamespace(
                plan=StagePlan(0, ("parent",), (PLANE,)), archive=first_archive
            ),
            SimpleNamespace(
                plan=StagePlan(1, ("child",), ("parent",)),
                archive=second_archive,
                reference_poses={
                    "parent": reference_parent,
                    "child": child_nominal,
                },
            ),
        )
        sampler.validation_config = ValidationConfig(top_k_per_stage=1)
        sampler.assets = {
            "parent": SimpleNamespace(nominal_pose=parent_nominal),
            "child": SimpleNamespace(nominal_pose=child_nominal),
        }
        sampler.composites = {}
        sampler._elite_records = lambda archive: (
            [first_record] if archive is first_archive else [second_record]
        )

        sampler._compose_stage_elites()

        self.assertEqual(len(sampler.composites), 1)
        composite = sampler.composites[0].hypothesis
        np.testing.assert_allclose(composite.poses["parent"], parent_sampled)
        np.testing.assert_allclose(
            composite.poses["child"],
            parent_sampled @ np.linalg.inv(reference_parent) @ child_nominal,
            atol=1e-12,
        )

    def test_four_stage_composition_and_nonadjacent_parent_reference(self) -> None:
        sampler = object.__new__(QD_Sampling)
        names = ("shelf", "floor", "top", "leaning")
        sampler.assets = {name: SimpleNamespace(nominal_pose=np.eye(4)) for name in names}
        sampler.stage_results = []
        sampler.composites = {}
        sampler.validation_config = ValidationConfig(top_k_per_stage=2, max_composites=3)
        sampler.qd_config = QDConfig(seed=42)
        sampler._elite_records = lambda archive: archive
        for index, (name, parent) in enumerate(zip(names, (PLANE, PLANE, "floor", "shelf"))):
            plan = StagePlan(index, (name,), (parent,))
            references, reference_record_id = sampler._stage_reference_poses(plan)
            if index == 3:
                self.assertEqual(reference_record_id, 0)
                np.testing.assert_allclose(references["shelf"][:3, 3], (1, 0, 0))
            records = []
            for candidate in range(2):
                hypothesis = WorldHypothesis({key: pose.copy() for key, pose in references.items()})
                hypothesis.poses[name][0, 3] += 1 + candidate
                records.append(SimpleNamespace(record_id=2 * index + candidate, quality=0.9,
                                               sampled_hypothesis=hypothesis.copy(),
                                               settled_hypothesis=hypothesis.copy))
            sampler.stage_results.append(SimpleNamespace(plan=plan, archive=records,
                                                         reference_poses=references))
        sampler._compose_stage_elites()
        self.assertEqual(len(sampler.composites), 3)
        best = sampler.composites[0]
        self.assertEqual(best.stage_record_ids, (0, 2, 4, 6))
        np.testing.assert_allclose([best.hypothesis.poses[name][0, 3] for name in names], (1, 1, 2, 2))
        self.assertEqual(best.to_dict()["stage_4_record_id"], 6)

    def test_grouped_validation_merges_and_compresses_joint_nodes(self) -> None:
        sampler = object.__new__(QD_Sampling)
        sampler.config = {"archive_compression": {"size_budget": 100, "distance_threshold": 0.0}}
        sampler.validation_config = ValidationConfig(
            top_k_per_stage=2, batch_size=16, duration=10.0,
            composition_strategy="grouped", objective_all_objects=True
        )
        sampler.object_names = ("a", "b", "c", "d")
        sampler.stage_results = []
        sampler.composites = {}
        sampler.validation_results = {}
        sampler.validated_composite_ids = []
        sampler.grouped_validation = []
        sampler._elite_records = lambda archive: archive
        plans = (
            StagePlan(0, ("a",), (PLANE,)),
            StagePlan(1, ("b", "c"), ("a",)),
            StagePlan(2, ("d",), ("b",)),
        )
        for index, plan in enumerate(plans):
            records = []
            references = {name: np.eye(4) for name in sampler.object_names}
            for rank in range(2):
                poses = {name: np.eye(4) for name in plan.unit}
                for pose in poses.values():
                    pose[0, 3] = (rank + 1) * 0.1
                records.append(SimpleNamespace(
                    record_id=2 * index + rank,
                    sampled_hypothesis=WorldHypothesis(poses),
                    settled_hypothesis=mock.Mock(side_effect=AssertionError("settled pose used")),
                ))
            sampler.stage_results.append(SimpleNamespace(
                plan=plan, archive=records, reference_poses=references,
            ))
        sampler.scene_graph = SimpleNamespace(
            contact_constraints=lambda _objects: ContactConstraints(
                required=(("a", PLANE), ("b", "a"), ("d", "b")),
                allowed=(("b", "c"),),
                forbidden=(("a", "d"), ("a", "c")),
            )
        )
        calls = []
        def evaluate(hypotheses, **kwargs):
            calls.append((hypotheses, kwargs))
            count = len(hypotheses)
            qualities = np.full(count, 0.9)
            if len(calls) == 1:
                qualities[-1] = 0.0
            return SimpleNamespace(
                qualities=qualities, motion_costs=np.zeros(count),
                drift_costs=np.zeros(count), max_penetrations=np.zeros(count),
            )
        sampler.evaluator = SimpleNamespace(
            geometry_signature=lambda _hypothesis, _objects: "same",
            evaluate=evaluate, release_gpu_memory=mock.Mock(),
        )
        sampler._validate_grouped_composites()
        self.assertEqual([len(hypotheses) for hypotheses, _ in calls], [4, 4])
        self.assertEqual(calls[0][1]["simulated_objects"], ("a", "b", "c"))
        self.assertEqual(calls[0][1]["required_contact_pairs"], (("a", PLANE), ("b", "a")))
        self.assertEqual(calls[0][1]["forbidden_contact_pairs"], (("a", "c"),))
        self.assertEqual(calls[1][1]["simulated_objects"], sampler.object_names)
        self.assertIn(("d", "b"), calls[1][1]["required_contact_pairs"])
        self.assertEqual([group["validated_count"] for group in sampler.grouped_validation], [3, 4])
        self.assertEqual([group["retained_count"] for group in sampler.grouped_validation], [2, 4])
        self.assertEqual(len(sampler.validated_composite_ids), 4)
        for record in sampler.composites.values():
            self.assertEqual(len(record.stage_record_ids), 3)
            self.assertEqual(set(record.hypothesis.poses), set(sampler.object_names))
            self.assertNotEqual(record.stage_record_ids[:2], (1, 3))

    def test_raw_and_optimized_sam3d_initialization_pose(self) -> None:
        reconstruction = DATASET.parent / "KitchenStack/MV_SAM3D"
        object_dir = reconstruction / "spoon"
        with np.load(object_dir / "params.npz", allow_pickle=False) as raw:
            expected_raw = newton_world_pose(raw["translation"].reshape(3), raw["rotation"].reshape(4))
            converted_raw = sam3d_camera_pose_to_newton_world(
                raw["camera_to_world"], raw["sam3d_translation"].reshape(3), raw["sam3d_rotation_wxyz"].reshape(4)
            )
            np.testing.assert_allclose(converted_raw, expected_raw, atol=1e-6)
            with np.load(object_dir / "pose_optimization/optimized_params.npz", allow_pickle=False) as optimized:
                expected_optimized = sam3d_camera_pose_to_newton_world(
                    raw["camera_to_world"], optimized["translation"].reshape(3), optimized["rotation"].reshape(4)
                )
                optimized_scale = optimized["scale"].reshape(3)
        for source, expected in (("raw", expected_raw), ("optimized", expected_optimized)):
            config = MeshConfig.from_mapping({"reconstruction_dir": str(reconstruction), "pose_source": source}, repository=REPOSITORY)
            catalog = MeshCatalog(config)
            with mock.patch.object(catalog, "_build_asset") as build:
                catalog.load(["spoon"])
            args = build.call_args.kwargs
            np.testing.assert_allclose(newton_world_pose(args["translation"], args["rotation_wxyz"]), expected, atol=1e-6)
            if source == "optimized":
                self.assertEqual(args["parameter_path"].name, "optimized_params.npz")
                np.testing.assert_allclose(args["scale"], optimized_scale)
            else:
                self.assertEqual(args["parameter_path"].name, "params.npz")
        angular_delta = Rotation.from_matrix(expected_raw[:3, :3].T @ expected_optimized[:3, :3]).magnitude()
        self.assertGreater(np.rad2deg(angular_delta), 40.0)
        with self.assertRaisesRegex(ValueError, "meshes.pose_source"):
            MeshConfig.from_mapping({"reconstruction_dir": str(reconstruction), "pose_source": "unknown"}, repository=REPOSITORY)

    def test_bookshelf_contact_pairs_follow_object_relations(self) -> None:
        graph_dir = DATASET.parent / "BookshelfStack/scene_graph_artifacts_codex"
        graph = SceneGraphPlan(graph_dir / "optimization_plan.json",
                               relations_path=graph_dir / "scene_graph_vlm.json")
        stage = graph.stages[2]
        self.assertIn(("floor_leaning", PLANE), stage.required_contact_pairs)
        self.assertIn(("floor_stack_top", "floor_stack_bottom"), stage.required_contact_pairs)
        self.assertNotIn(("floor_stack_top", PLANE), stage.required_contact_pairs)
        self.assertNotIn(("floor_leaning", "floor_stack_bottom"), stage.required_contact_pairs)

    def test_kitchen_touch_policy_and_required_containment_contact(self) -> None:
        graph_dir = DATASET.parent / "KitchenStack/scene_graph_artifacts_codex"
        plan, relations = (graph_dir / "optimization_plan.json", graph_dir / "scene_graph_vlm.json")
        default = SceneGraphPlan(plan, relations_path=relations)
        spoon_mug = frozenset(("spoon", "tall_mug"))
        spoon_bowl = frozenset(("spoon", "top_bowl"))
        self.assertTrue({spoon_mug, spoon_bowl} <= {frozenset(pair) for pair in default.stages[3].allowed_contact_pairs})
        strict = SceneGraphPlan(plan, relations_path=relations, touch_policy="required",
                                required_contact_pairs=[("spoon", "top_bowl")])
        for constraints in (strict.stages[3].contact_constraints((*strict.stages[3].unit, *strict.stages[3].conditioned_on)),
                            strict.contact_constraints((*strict.object_names, PLANE))):
            self.assertTrue({spoon_mug, spoon_bowl} <= {frozenset(pair) for pair in constraints.required})
            self.assertFalse({spoon_mug, spoon_bowl} & {frozenset(pair) for pair in constraints.allowed})
        with self.assertRaisesRegex(ValueError, "missing from scene graph"):
            SceneGraphPlan(plan, relations_path=relations, required_contact_pairs=[("spoon", "sponge")])
        bookshelf = DATASET.parent / "BookshelfStack/scene_graph_artifacts_codex"
        allowed = SceneGraphPlan(bookshelf / "optimization_plan.json", relations_path=bookshelf / "scene_graph_vlm.json",
                                 touch_policy="allowed")
        # A pair that also has an independent lean relation remains required.
        self.assertIn(("floor_leaning", "floor_stack_top"), allowed.stages[2].required_contact_pairs)

    def test_next_stage_references_previous_best_settled_parent(self) -> None:
        parent_nominal = np.eye(4)
        child_nominal = np.eye(4)
        child_nominal[:3, 3] = (0.1, 0.2, 0.3)
        parent_settled = parent_nominal.copy()
        parent_settled[:3, :3] = Rotation.from_euler(
            "xyz", (2.0, -3.0, 20.0), degrees=True
        ).as_matrix()
        parent_settled[:3, 3] = (0.03, -0.02, 0.01)
        archive = object()
        source = SimpleNamespace(
            record_id=7,
            quality=0.9,
            settled_hypothesis=lambda: WorldHypothesis(
                poses={"parent": parent_settled, "child": child_nominal},
            ),
        )
        sampler = object.__new__(QD_Sampling)
        sampler.assets = {
            "parent": SimpleNamespace(nominal_pose=parent_nominal),
            "child": SimpleNamespace(nominal_pose=child_nominal),
        }
        sampler.stage_results = (
            SimpleNamespace(
                plan=StagePlan(0, ("parent",), (PLANE,)), archive=archive
            ),
        )
        sampler._elite_records = lambda value: [source]

        references, record_id = sampler._stage_reference_poses(
            StagePlan(1, ("child",), ("parent",))
        )

        transport = parent_settled @ np.linalg.inv(parent_nominal)
        self.assertEqual(record_id, 7)
        np.testing.assert_allclose(references["parent"], parent_settled)
        np.testing.assert_allclose(references["child"], transport @ child_nominal)



if __name__ == "__main__":
    unittest.main()
