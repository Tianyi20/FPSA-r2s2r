from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.PoseTransfer.contact_cache import (
    SourceContactCache,
    SourceContactEntry,
)
from sim_newton_world.PhysicsDR.core import SceneGraphPlan, StagePlan, WorldHypothesis
from sim_newton_world.PhysicsDR.tests import (
    test_physics_contact_simplification as support_tests,
)
from sim_newton_world.PhysicsDR.PoseTransfer import optimizer as opt
from sim_newton_world.PhysicsDR.PoseTransfer.engine import _physics_validate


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
        child_descriptor = support_tests._correspondence_descriptor(
            rotated_targets, (0, 0, 0), child=True, scale=0.004
        )
        parent_descriptor = support_tests._correspondence_descriptor(
            rotated_targets, (0, 0, 0), child=False, scale=0.004, parent_pose=poses
        )
        np.testing.assert_allclose(child_descriptor, parent_descriptor, atol=1.0e-12)
        fitted = support_tests._multi_contact_pose(rotated_targets, ((0, 0),) * 3, poses)
        np.testing.assert_allclose(fitted, reference, atol=1.0e-12)

    def test_contact_modes_are_bounded_and_keep_a_parent_anchor_per_child(self):
        targets, *_ = self.fixtures()
        targets += [
            replace(targets[2], cluster=replace(targets[2].cluster, cluster_id=i))
            for i in range(1, 30)
        ]
        modes = opt.contact_target_modes(targets, limit=5)
        self.assertEqual(len(modes), 5)
        self.assertEqual(len(modes[0]), 2)
        self.assertEqual(len(modes[1]), len(targets))
        required = {(t.cluster.child, t.cluster.parent) for t in targets if t.mandatory}
        for mode in modes:
            self.assertEqual(
                {(t.cluster.child, t.cluster.parent) for t in mode if t.mandatory},
                required,
            )
        self.assertEqual(len(modes[2]), 1)

    def test_deformed_contacts_include_single_and_multiple_anchor_subsets(self):
        targets, *_ = self.fixtures()
        parent = targets[:2]
        parent += [replace(t, cluster=replace(t.cluster, child="second")) for t in parent]
        modes = opt.contact_target_modes(parent, limit=16)
        self.assertEqual([len(mode) for mode in modes], [4, 2, 2, 2, 2, 3, 3, 3, 3])
        self.assertEqual(
            [[id(t) for t in mode] for mode in modes],
            [[id(t) for t in mode] for mode in opt.contact_target_modes(parent, limit=16)],
        )
        for mode in modes[1:]:
            self.assertEqual({t.cluster.child for t in mode}, {"child", "second"})
        self.assertEqual(len(opt.contact_target_modes(parent, limit=1)), 1)

    def test_optional_and_parent_clusters_are_enumerated_together(self):
        targets, *_ = self.fixtures()
        targets.append(replace(targets[2], cluster=replace(targets[2].cluster, cluster_id=5)))
        modes = opt.contact_target_modes(targets, limit=32)
        indices = {id(t): i for i, t in enumerate(targets)}
        subsets = {frozenset(indices[id(t)] for t in mode) for mode in modes}
        self.assertEqual(len(modes), 12)  # 3 nonempty parent subsets * 4 optional subsets
        self.assertEqual(len(subsets), len(modes))
        self.assertIn(frozenset((0, 2)), subsets)
        self.assertIn(frozenset((1, 3)), subsets)
        self.assertNotIn(frozenset((2, 3)), subsets)  # no fixed-parent seed anchor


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

    def test_in_memory_cache_and_reverse_intra_node_contacts(self):
        base, *_ = support_tests.PhysicsContactSimplificationTest().target(
            mesh_parent=True
        )
        entry = SourceContactEntry(
            1, {"child": np.eye(4)}, {"child->parent": (base.cluster,)}
        )
        restored = SourceContactCache({1: entry})[1]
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
        from sim_newton_world.PhysicsDR.GeometrySampling import pipeline as dataset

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
        )
        moved = reference.copy()
        moved[0, 3] += 0.001
        peer_moved = poses["peer"].copy()
        peer_moved[1, 3] += 0.002
        candidate = SimpleNamespace(candidate_id=3, poses={"child": moved, "peer": peer_moved})

        def build(clusters, *args, mandatory=True):
            return [replace(target, mandatory=mandatory) for target in targets
                    if any(target.cluster is cluster for cluster in clusters)]

        generated = worker._generated_pairing(pairing, [candidate], poses)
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
        for lineage in generated.lineages:
            self.assertEqual(lineage.generation_method, "pose_transfer")



if __name__ == "__main__":
    unittest.main()
