from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_newton_world.GeometrySampling.contact_cache import _cluster_from_dict
from sim_newton_world.PoseTransfer.contact_trace import NativeContactSample
from sim_newton_world.PoseTransfer.contacts import (
    SurfaceAnchor,
    TopologyMesh,
    cluster_contacts,
    detect_planar_support,
)
from sim_newton_world.PoseTransfer.optimizer import (
    ContactTarget,
    ConvexCollisionModel,
    OptimizerConfig,
    PatchSamples,
    optimize_pose_hypotheses,
)


class PhysicsContactSimplificationTest(unittest.TestCase):
    def clusters(self, points=None, normals=None, parent="Plane"):
        if points is None:
            points = np.array(
                [[-0.04, -0.04, 0], [-0.04, 0.04, 0], [0.04, -0.04, 0], [0.04, 0.04, 0]]
            )
        if normals is None:
            normals = np.tile([0.0, 0.0, 1.0], (len(points), 1))
        samples = [
            NativeContactSample(
                0,
                step,
                step * 0.01,
                parent,
                "child",
                np.array(point),
                np.array(normal),
                -0.0001,
                1.0,
                0.01,
            )
            for step in range(10)
            for point, normal in zip(points, normals)
        ]
        return cluster_contacts(
            samples, child="child", parent=parent, sampled_steps=10, radius=0.2
        ), samples

    def target(self, *, mesh_parent=False):
        clusters, _ = self.clusters(parent="parent" if mesh_parent else "Plane")
        child_box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
        parent_box = trimesh.creation.box(extents=(0.4, 0.4, 0.1))

        def topology(name, mesh):
            return TopologyMesh(
                name,
                Path(name + ".obj"),
                mesh.vertices,
                mesh.faces,
                mesh.face_normals,
                mesh.vertex_normals,
                mesh.face_adjacency,
                mesh.triangles_center,
                np.zeros(len(mesh.faces)),
            )

        child_mesh = topology("child", child_box)
        parent_mesh = topology("parent", parent_box) if mesh_parent else None
        child_points = child_box.vertices[child_box.vertices[:, 2] < 0]
        parent_points = parent_box.vertices[parent_box.vertices[:, 2] > 0].copy()
        if not mesh_parent:
            parent_points[:, 2] = 0

        def anchor(name, points, normal, is_plane):
            return SurfaceAnchor(
                name,
                0,
                np.array([1.0, 0, 0]),
                points[0],
                np.array(normal),
                (0,),
                0.0,
                is_plane=is_plane,
            )

        child_anchor = anchor("child", child_points, [0.0, 0.0, -1.0], False)
        parent_anchor = anchor(
            clusters[0].parent, parent_points, [0.0, 0.0, 1.0], not mesh_parent
        )
        child_patch = PatchSamples(
            child_points,
            np.tile([0.0, 0.0, -1.0], (4, 1)),
            np.zeros(4),
            np.zeros(4, dtype=int),
        )
        top_face = int(np.flatnonzero(parent_box.face_normals[:, 2] > 0.99)[0])
        parent_patch = PatchSamples(
            parent_points,
            np.tile([0.0, 0.0, 1.0], (4, 1)),
            np.zeros(4),
            np.full(4, top_face),
        )
        target = ContactTarget(
            clusters[0].with_anchors(child_anchor, parent_anchor),
            child_patch,
            parent_patch,
            child_patch,
            parent_patch,
            child_anchor,
            parent_anchor,
            child_mesh,
            parent_mesh,
        )
        child_collision = ConvexCollisionModel.from_geometry(
            SimpleNamespace(convex_parts=(child_box,)), vertex_limit=96
        )
        parent_collision = ConvexCollisionModel.from_geometry(
            SimpleNamespace(convex_parts=(parent_box,)), vertex_limit=96
        )
        return target, child_collision, parent_collision

    def test_persistent_plane_is_detected_without_plane_parent(self):
        clusters, _ = self.clusters(parent="ordinary_mesh")
        support = detect_planar_support(clusters)
        self.assertIsNotNone(support)
        np.testing.assert_allclose(support.normal, [0, 0, 1])
        self.assertEqual(support.sample_count, 40)

    def test_non_coplanar_samples_are_not_hidden_by_cluster_centroid(self):
        points = np.array(
            [
                [-0.04, -0.04, 0],
                [-0.04, 0.04, 0],
                [0.04, -0.04, 0.02],
                [0.04, 0.04, 0.02],
            ]
        )
        clusters, _ = self.clusters(points)
        self.assertEqual(len(clusters), 1)
        self.assertIsNone(detect_planar_support(clusters))

    def test_inconsistent_normals_are_not_hidden_by_cluster_average(self):
        normals = np.tile([0.0, 0.0, 1.0], (4, 1))
        normals[0] = [0.6, 0.0, 0.8]
        clusters, _ = self.clusters(normals=normals)
        self.assertEqual(len(clusters), 1)
        self.assertIsNone(detect_planar_support(clusters))

    def test_transient_side_contact_does_not_prevent_simplification(self):
        _, samples = self.clusters()
        samples.append(
            replace(
                samples[0],
                position=np.array([0.4, 0, 0.2]),
                normal_a_to_b=np.array([1.0, 0.0, 0.0]),
            )
        )
        clusters = cluster_contacts(
            samples,
            child="child",
            parent="Plane",
            sampled_steps=10,
            min_persistence_fraction=0.2,
        )
        self.assertIsNotNone(detect_planar_support(clusters))

    def test_weak_persistent_side_contact_prevents_simplification(self):
        _, samples = self.clusters()
        samples.extend(
            [
                replace(
                    samples[step * 4],
                    position=np.array([0.4, 0, 0.2]),
                    normal_a_to_b=np.array([1.0, 0.0, 0.0]),
                    normal_force=1.0e-8,
                )
                for step in range(10)
            ]
        )
        clusters = cluster_contacts(
            samples,
            child="child",
            parent="Plane",
            sampled_steps=10,
            min_persistence_fraction=0.2,
        )
        self.assertIsNone(detect_planar_support(clusters))

    def test_all_parent_node_members_must_share_one_plane(self):
        first, _ = self.clusters(parent="support_a")
        second, _ = self.clusters(parent="support_b")
        self.assertIsNotNone(detect_planar_support(first + second))
        second = [
            replace(
                second[0], contact_positions=second[0].contact_positions + [0, 0, 0.02]
            )
        ]
        self.assertIsNone(detect_planar_support(first + second))

    def test_point_line_and_missing_evidence_are_not_planar_support(self):
        for points in (
            np.zeros((4, 3)),
            np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]]),
        ):
            clusters, _ = self.clusters(points)
            self.assertIsNone(detect_planar_support(clusters))
        clusters, _ = self.clusters()
        self.assertIsNone(
            detect_planar_support([replace(clusters[0], contact_positions=None)])
        )

    def test_contact_cache_roundtrip_preserves_physics_evidence(self):
        target, _, _ = self.target()
        restored = _cluster_from_dict(target.cluster.to_dict())
        np.testing.assert_array_equal(
            restored.contact_positions, target.cluster.contact_positions
        )
        np.testing.assert_array_equal(
            restored.contact_normals, target.cluster.contact_normals
        )
        self.assertIsNotNone(detect_planar_support([restored]))

    def test_plane_flag_alone_does_not_dispatch_planar_generator(self):
        target, child, _ = self.target()
        target = replace(
            target, cluster=replace(target.cluster, contact_positions=None)
        )
        module = "sim_newton_world.PoseTransfer.optimizer."
        with (
            patch(module + "_planar_support_candidate") as planar,
            patch(module + "_scaled_global_targets", return_value=[target]),
            patch(module + "_single_contact_seeds", return_value=[]) as general,
        ):
            optimize_pose_hypotheses(
                [target], np.eye(4), None, child, None, OptimizerConfig()
            )
        planar.assert_not_called()
        general.assert_called()

    def test_physics_contacts_dispatch_ground_support(self):
        target, child, _ = self.target()
        reference = np.eye(4)
        reference[2, 3] = 0.2
        candidates = optimize_pose_hypotheses(
            [target], reference, None, child, None, OptimizerConfig()
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].strategy, "planar_support_alignment")
        self.assertTrue(candidates[0].contact_feasible)
        self.assertAlmostEqual(candidates[0].pose[2, 3], 0.05)

    def test_bent_target_support_falls_back_to_general_solver(self):
        target, child, parent = self.target(mesh_parent=True)
        points = target.parent_global.points.copy()
        points[0, 2] += 0.02
        target = replace(
            target, parent_global=replace(target.parent_global, points=points)
        )
        module = "sim_newton_world.PoseTransfer.optimizer."
        with (
            patch(module + "_scaled_global_targets", return_value=[target]),
            patch(module + "_single_contact_seeds", return_value=[]) as general,
        ):
            candidates = optimize_pose_hypotheses(
                [target], np.eye(4), np.eye(4), child, parent, OptimizerConfig()
            )
        self.assertEqual(candidates, [])
        general.assert_called()

    def test_finite_parent_is_not_extended_to_an_infinite_plane(self):
        target, child, parent = self.target(mesh_parent=True)
        reference = np.eye(4)
        reference[0, 3] = 1.0
        module = "sim_newton_world.PoseTransfer.optimizer."
        with (
            patch(module + "_scaled_global_targets", return_value=[target]),
            patch(module + "_single_contact_seeds", return_value=[]) as general,
        ):
            candidates = optimize_pose_hypotheses(
                [target], reference, np.eye(4), child, parent, OptimizerConfig()
            )
        self.assertEqual(candidates, [])
        general.assert_called()

    def test_tilted_mesh_parent_uses_transferred_plane(self):
        target, child, parent = self.target(mesh_parent=True)
        parent_pose = np.eye(4)
        parent_pose[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
        parent_pose[:3, 3] = [0.0, 0.0, 0.3]
        reference = parent_pose.copy()
        reference[:3, 3] += parent_pose[:3, 2] * 0.2
        candidates = optimize_pose_hypotheses(
            [target], reference, parent_pose, child, parent, OptimizerConfig()
        )
        self.assertEqual(candidates[0].strategy, "planar_support_alignment")
        self.assertTrue(candidates[0].contact_feasible)
        np.testing.assert_allclose(
            candidates[0].pose[:3, 3], parent_pose[:3, 3] + parent_pose[:3, 2] * 0.1
        )


if __name__ == "__main__":
    unittest.main()
