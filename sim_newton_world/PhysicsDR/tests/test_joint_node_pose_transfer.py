from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from sim_newton_world.GeometrySampling.contact_cache import (
    SourceContactCache,
    SourceContactEntry,
)
from sim_newton_world.PhysicsDR.core import SceneGraphPlan, StagePlan, WorldHypothesis
from sim_newton_world.PhysicsDR.tests import (
    test_physics_contact_simplification as support_tests,
)
from sim_newton_world.PoseTransfer import optimizer as opt
from sim_newton_world.PoseTransfer.pipeline import _physics_validate


class JointNodePoseTransferTest(unittest.TestCase):
    def fixtures(self):
        base, child_collision, tree_collision = (
            support_tests.PhysicsContactSimplificationTest().target(mesh_parent=True)
        )

        def target(
            index, counterpart, child_point, parent_point, child_normal, mandatory
        ):
            child_point = np.array(child_point, dtype=float)
            parent_point = np.array(parent_point, dtype=float)
            child_normal = np.array(child_normal, dtype=float)
            parent_normal = -child_normal
            child = opt.PatchSamples(
                child_point[None],
                child_normal[None],
                np.zeros(1),
                np.zeros(1, dtype=int),
            )
            parent = opt.PatchSamples(
                parent_point[None],
                parent_normal[None],
                np.zeros(1),
                np.zeros(1, dtype=int),
            )
            return replace(
                base,
                mandatory=mandatory,
                cluster=replace(
                    base.cluster,
                    cluster_id=index,
                    parent=counterpart,
                    contact_positions=None,
                    contact_normals=None,
                ),
                child=child,
                child_global=child,
                parent=parent,
                parent_global=parent,
                child_anchor=replace(
                    base.child_anchor,
                    local_point=child_point,
                    local_normal=child_normal,
                ),
                parent_anchor=replace(
                    base.parent_anchor,
                    object_name=counterpart,
                    local_point=parent_point,
                    local_normal=parent_normal,
                ),
            )

        a = target(0, "tree", [-0.04, 0, -0.05], [-0.04, 0, 0.05], [0, 0, -1], True)
        b = target(1, "tree", [0.04, 0, -0.05], [0.04, 0, 0.05], [0, 0, -1], True)
        # Deliberately reuse pair-local id 0: optimizer/report ids must not collide.
        c = target(0, "peer", [0.05, 0, 0], [-0.05, 0, 0], [1, 0, 0], False)
        peer_pose = np.eye(4)
        peer_pose[:3, 3] = [0.1, 0, 0.1]
        fixed = {
            "tree": opt.FixedObject(np.eye(4), tree_collision),
            "peer": opt.FixedObject(peer_pose, child_collision),
            "Plane": opt.FixedObject(None, None),
        }
        reference = np.eye(4)
        reference[2, 3] = 0.1
        config = opt.OptimizerConfig(
            hypothesis_count=8,
            max_refinement_candidates=8,
            global_region_scales=(1.0,),
            global_samples_per_contact=1,
            multi_combination_limit=8,
            max_nfev=4,
            outer_iterations=1,
        )
        return [a, b, c], fixed, reference, child_collision, config

    def test_ab_and_abc_are_proactive_and_share_one_budget(self):
        targets, fixed, reference, child, config = self.fixtures()
        diagnostics = []
        calls = []

        def generate(mode, ref, poses, collision, environment, cfg):
            calls.append(
                (
                    tuple(t.cluster.parent for t in mode),
                    cfg.hypothesis_count,
                    cfg.max_refinement_candidates,
                    set(environment),
                )
            )
            return []  # Both modes must run even if one produces no candidates.

        with patch.object(opt, "_optimize_contact_mode", side_effect=generate):
            opt.optimize_pose_hypotheses(
                targets,
                reference,
                child_collision=child,
                config=replace(config, hypothesis_count=9, max_refinement_candidates=7),
                fixed_objects=fixed,
                mode_diagnostics=diagnostics,
            )
        self.assertEqual(
            [call[0] for call in calls], [("tree", "tree"), ("tree", "tree", "peer")]
        )
        self.assertEqual([call[1] for call in calls], [4, 3])
        self.assertEqual(sum(call[2] for call in calls), 7)
        self.assertTrue(all(call[3] == set(fixed) for call in calls))
        self.assertEqual([len(item["anchors"]) for item in diagnostics], [2, 3])

    def test_both_modes_solve_with_six_variables_and_leave_fixed_poses_unchanged(self):
        targets, fixed, reference, child, config = self.fixtures()
        before = {
            name: value.pose.copy()
            for name, value in fixed.items()
            if value.pose is not None
        }
        dimensions = []

        def solve(fun, x0, **kwargs):
            dimensions.append((len(x0), len(fun(x0))))
            return least_squares(fun, x0, **kwargs)

        # Keep the exact point correspondences; exercise the real descriptor,
        # pose fitting, collision loss, 6DoF SciPy solve, and hard gates.
        with (
            patch.object(opt, "_scaled_global_targets", side_effect=lambda ts, *_: ts),
            patch.object(opt, "_localized_targets", side_effect=lambda ts, *_: ts),
            patch.object(opt, "least_squares", side_effect=solve),
        ):
            values = opt.optimize_pose_hypotheses(
                targets,
                reference,
                child_collision=child,
                fixed_objects=fixed,
                config=config,
            )
        self.assertEqual(
            {v.contact_relation_mode for v in values},
            {"parent_only", "parent_plus_intra_node"},
        )
        self.assertTrue(all(v.contact_feasible for v in values))
        self.assertEqual({v.contact_subset for v in values}, {(0, 1), (0, 1, 2)})
        self.assertTrue(
            all(
                v.anchor_subset[:2] == ("child->tree:0", "child->tree:1")
                for v in values
            )
        )
        self.assertEqual({size for size, _ in dimensions}, {6})
        self.assertEqual({count for _, count in dimensions}, {2 * 6 + 3, 3 * 6 + 3})
        for value in values:
            np.testing.assert_allclose(value.pose, reference, atol=1.0e-9)
            self.assertEqual(set(value.collision_objects), set(fixed))
        for name, pose in before.items():
            np.testing.assert_array_equal(fixed[name].pose, pose)

    def test_parent_only_still_detects_penetration_into_unselected_peer(self):
        targets, fixed, reference, child, config = self.fixtures()
        peer_pose = fixed["peer"].pose.copy()
        peer_pose[:3, 3] = [0.02, 0.01, 0.11]
        fixed["peer"] = replace(fixed["peer"], pose=peer_pose)
        depths = opt.collision_penetrations(reference, child, None, fixed)
        self.assertAlmostEqual(depths[0], 0.0)
        self.assertGreater(
            depths[1], config.collision_allowance + config.collision_scale
        )
        self.assertAlmostEqual(depths[2], 0.0)
        with (
            patch.object(opt, "_scaled_global_targets", side_effect=lambda ts, *_: ts),
            patch.object(opt, "_localized_targets", side_effect=lambda ts, *_: ts),
        ):
            values = opt.optimize_pose_hypotheses(
                targets[:2],
                reference,
                child_collision=child,
                fixed_objects=fixed,
                config=replace(config, max_nfev=1),
            )
        self.assertTrue(values)
        self.assertTrue(all(not value.contact_feasible for value in values))
        self.assertEqual(opt.filter_and_deduplicate(values, config), [])

    def test_failed_mandatory_ab_never_falls_back_to_a_or_b(self):
        targets, fixed, reference, child, config = self.fixtures()
        with (
            patch.object(opt, "_scaled_global_targets", side_effect=lambda ts, *_: ts),
            patch.object(opt, "_multi_contact_seeds", return_value=[]),
            patch.object(opt, "_single_contact_seeds") as single,
        ):
            values = opt.optimize_pose_hypotheses(
                targets[:2],
                reference,
                child_collision=child,
                fixed_objects=fixed,
                config=config,
            )
        self.assertEqual(values, [])
        single.assert_not_called()

    def test_planar_shortcut_cannot_collapse_different_selected_counterparts(self):
        targets, fixed, reference, child, config = self.fixtures()
        poses = {name: value.pose for name, value in fixed.items()}
        with (
            patch.object(opt, "detect_planar_support", return_value=object()),
            patch.object(opt, "_planar_support_candidate") as planar,
            patch.object(opt, "_scaled_global_targets", side_effect=lambda ts, *_: ts),
            patch.object(opt, "_multi_contact_seeds", return_value=[]),
        ):
            opt._optimize_contact_mode(targets, reference, poses, child, fixed, config)
        planar.assert_not_called()

    def test_different_fixed_object_frames_produce_the_same_contact_geometry(self):
        targets, fixed, reference, _, _ = self.fixtures()
        peer = targets[2]
        pose = fixed["peer"].pose.copy()
        pose[:3, :3] = Rotation.from_euler("z", 60, degrees=True).as_matrix()
        world_point = opt.transform_points(fixed["peer"].pose, peer.parent.points)
        world_normal = opt.transform_directions(fixed["peer"].pose, peer.parent.normals)
        local = replace(
            peer.parent,
            points=opt.transform_points(np.linalg.inv(pose), world_point),
            normals=opt.transform_directions(np.linalg.inv(pose), world_normal),
        )
        rotated_targets = targets[:2] + [
            replace(peer, parent=local, parent_global=local)
        ]
        poses = {name: value.pose for name, value in fixed.items()}
        poses["peer"] = pose
        child_descriptor = opt._correspondence_descriptor(
            rotated_targets, (0, 0, 0), child=True, scale=0.004
        )
        parent_descriptor = opt._correspondence_descriptor(
            rotated_targets, (0, 0, 0), child=False, scale=0.004, parent_pose=poses
        )
        np.testing.assert_allclose(child_descriptor, parent_descriptor, atol=1.0e-12)
        fitted = opt._multi_contact_pose(rotated_targets, ((0, 0),) * 3, poses)
        np.testing.assert_allclose(fitted, reference, atol=1.0e-12)

    def test_optional_subset_enumeration_is_bounded_and_preserves_mandatory_set(self):
        targets, *_ = self.fixtures()
        targets += [
            replace(targets[2], cluster=replace(targets[2].cluster, cluster_id=i))
            for i in range(1, 30)
        ]
        modes = opt.contact_target_modes(targets, limit=5)
        self.assertEqual(len(modes), 5)
        self.assertEqual(len(modes[0]), 2)
        self.assertEqual(len(modes[1]), len(targets))
        self.assertTrue(
            all(mode[0] is targets[0] and mode[1] is targets[1] for mode in modes)
        )

    def test_incomplete_fixed_environment_and_insufficient_budget_are_rejected(self):
        targets, fixed, reference, child, config = self.fixtures()
        with self.assertRaisesRegex(ValueError, "Missing fixed objects"):
            opt.optimize_pose_hypotheses(
                targets,
                reference,
                child_collision=child,
                fixed_objects={"tree": fixed["tree"]},
                config=config,
            )
        with self.assertRaisesRegex(ValueError, "both contact modes"):
            opt.optimize_pose_hypotheses(
                targets,
                reference,
                child_collision=child,
                fixed_objects=fixed,
                config=replace(config, hypothesis_count=1),
            )

    def test_validation_includes_joint_node_peer_without_requiring_or_forbidding_touch(
        self,
    ):
        path = (
            Path(__file__).resolve().parents[3]
            / "source_worlds/WorldSampler/dataset/ExtractCupOnRack/scene_graph_artifacts/optimization_plan.json"
        )
        graph = SceneGraphPlan(path)
        evaluator = SimpleNamespace(evaluate=Mock(side_effect=RuntimeError("capture validation request")))
        sampler = SimpleNamespace(scene_graph=graph, evaluator=evaluator)
        # Empty batches intentionally skip physics. Use one scene to inspect the
        # graph constraints submitted at the evaluator boundary.
        with self.assertRaisesRegex(RuntimeError, "capture validation request"):
            _physics_validate(
                sampler, [SimpleNamespace(hypothesis=WorldHypothesis({}))],
                duration=1.0, quality_threshold=0.8,
            )
        kwargs = evaluator.evaluate.call_args.kwargs
        self.assertIn("static_cup", kwargs["simulated_objects"])
        intra = frozenset(("manipulated_cup", "static_cup"))
        self.assertNotIn(
            intra, {frozenset(pair) for pair in kwargs["required_contact_pairs"]}
        )
        self.assertNotIn(
            intra, {frozenset(pair) for pair in kwargs["forbidden_contact_pairs"]}
        )

    def test_cache_roundtrip_and_reverse_intra_node_contacts(self):
        base, *_ = support_tests.PhysicsContactSimplificationTest().target(
            mesh_parent=True
        )
        entry = SourceContactEntry(
            1, {"child": np.eye(4)}, {"child->parent": (base.cluster,)}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = SourceContactCache("joint-test", {1: entry}).save(
                Path(directory) / "cache.json"
            )
            restored = SourceContactCache.load(path, expected_key="joint-test")[1]
        reverse = restored.pair("parent", "child")[0]
        self.assertEqual((reverse.child, reverse.parent), ("parent", "child"))
        np.testing.assert_array_equal(
            reverse.contact_normals, -base.cluster.contact_normals
        )
        np.testing.assert_array_equal(
            reverse.contact_positions, base.cluster.contact_positions
        )
        self.assertEqual(
            reverse.child_anchor.object_name, base.cluster.parent_anchor.object_name
        )

    def test_geometry_dataset_moves_all_joint_members_and_uses_twelve_dimensional_codec(
        self,
    ):
        from sim_newton_world.GeometrySampling import pipeline as dataset

        targets, fixed, reference, child, config = self.fixtures()
        stage = StagePlan(1, ("child", "peer"), ("tree",))
        poses = {
            "child": reference,
            "tree": fixed["tree"].pose,
            "peer": fixed["peer"].pose,
        }
        worker = object.__new__(dataset.GeometryDatasetPipeline)
        worker.runtime = SimpleNamespace(
            batch=SimpleNamespace(hypotheses_per_pairing=2),
        )
        worker.optimizer_config = config
        worker.scene_graph = SimpleNamespace(object_names=tuple(poses))
        worker.assets = {
            name: SimpleNamespace(nominal_pose=pose) for name, pose in poses.items()
        }
        worker.source_meshes = {}
        targets += [replace(targets[0], cluster=replace(
            targets[0].cluster, child="peer", cluster_id=2,
        ))]
        source = SimpleNamespace(
            source_poses=poses,
            pair=lambda name, counterpart: tuple(
                target.cluster for target in targets
                if target.cluster.child == name and target.cluster.parent == counterpart
            ),
        )
        worker.contact_cache = {1: source}
        loaded = {
            name: SimpleNamespace(topology_mesh=None, collision=child) for name in poses
        }
        worker._loaded_geometries = Mock(return_value=loaded)
        worker._collision = lambda value: value.collision
        worker._geometry_hypothesis = lambda hypothesis, _: hypothesis
        pairing = dataset.GeometryPairing(
            "pair",
            stage,
            SimpleNamespace(seed_id=1),
            WorldHypothesis(poses=poses),
            {name: SimpleNamespace(key=name) for name in poses},
            "coverage",
        )
        moved = reference.copy()
        moved[0, 3] += 0.001
        peer_moved = poses["peer"].copy()
        peer_moved[1, 3] += 0.002
        candidate = SimpleNamespace(candidate_id=3, poses={"child": moved, "peer": peer_moved})

        def build(clusters, *args, mandatory=True):
            return [replace(target, mandatory=mandatory) for target in targets
                    if any(target.cluster is cluster for cluster in clusters)]

        with (
            patch.object(dataset, "build_contact_targets", side_effect=build),
            patch.object(
                dataset, "optimize_joint_pose_hypotheses", return_value=[candidate]
            ) as optimize,
            patch.object(
                dataset, "filter_and_deduplicate_joint", side_effect=lambda values, _: values
            ),
        ):
            generated = worker._generate_pairing(pairing)
        self.assertEqual(generated.codec.solution_dim, 12)
        self.assertEqual(generated.codec.plan.unit, ("child", "peer"))
        for hypothesis in (
            *generated.hypotheses,
            generated.codec.decode(np.ones(12) * 0.1),
        ):
            self.assertFalse(np.array_equal(hypothesis.poses["peer"], poses["peer"]))
            np.testing.assert_array_equal(hypothesis.poses["tree"], poses["tree"])
        for hypothesis in generated.hypotheses:
            restored = generated.codec.decode(generated.codec.encode(hypothesis))
            for name in stage.unit:
                np.testing.assert_allclose(restored.poses[name], hypothesis.poses[name])
        call = optimize.call_args
        self.assertEqual(
            [target.mandatory for target in call.args[0]], [True, True, True, False]
        )
        self.assertEqual(set(call.kwargs["fixed_objects"]), {"tree", "Plane"})
        self.assertEqual(set(call.kwargs["collisions"]), {"child", "peer"})
        for lineage in generated.lineages:
            self.assertEqual(lineage.optimizer_candidate_ids, {"child": 3, "peer": 3})


class JointNodeCheckpointTest(unittest.TestCase):
    def test_single_target_checkpoints_cannot_mix_with_joint_run(self):
        import json
        from sim_newton_world.GeometrySampling.pipeline import GeometryDatasetPipeline

        worker = object.__new__(GeometryDatasetPipeline)
        worker.runtime = SimpleNamespace()
        with tempfile.TemporaryDirectory() as directory:
            worker.output = Path(directory)
            path = worker.output / "checkpoint.json"
            path.write_text(json.dumps({"version": 1}))
            with self.assertRaisesRegex(ValueError, "new output directory"):
                worker._restore_checkpoint()
            path.write_text(json.dumps({"version": 2, "pose_transfer_object": "peer"}))
            with self.assertRaisesRegex(ValueError, "new output directory"):
                worker._restore_checkpoint()


if __name__ == "__main__":
    unittest.main()
