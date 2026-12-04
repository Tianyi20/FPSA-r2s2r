from __future__ import annotations

import unittest
import itertools
import math
from typing import Sequence
from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import ParentPoses, _world_patch, _target_parent_pose, approximate_penetration
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import transform_points, transform_directions
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.PoseTransfer.contact_trace import NativeContactSample
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import (
    SurfaceAnchor,
    TopologyMesh,
    cluster_contacts,
    detect_planar_support,
)
from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import (
    ContactTarget,
    ConvexCollisionModel,
    OptimizerConfig,
    PatchSamples,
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




# Independent NumPy references for CUDA numerical regression only.
def _select_relocations(
    targets: Sequence[ContactTarget],
    pose: np.ndarray,
    parent_pose: ParentPoses,
    config: OptimizerConfig,
    *,
    rank: int = 0,
) -> list[tuple[int, int]]:
    selected = []
    for target in targets:
        child_world = transform_points(pose, target.child.points)
        child_normals = transform_directions(pose, target.child.normals)
        parent_world, parent_normals = _world_patch(
            target.parent, _target_parent_pose(target, parent_pose)
        )
        gaps = np.linalg.norm(
            child_world[:, None, :] - parent_world[None, :, :], axis=2
        )
        normal_residual = np.linalg.norm(
            child_normals[:, None, :] + parent_normals[None, :, :], axis=2
        )
        relocation = (
            target.child.relocation[:, None] ** 2
            + target.parent.relocation[None, :] ** 2
        )
        score = (
            (gaps / config.gap_scale) ** 2
            + config.matching_normal_weight
            * (normal_residual / config.normal_scale) ** 2
            + config.relocation_weight
            * relocation
            / (config.relocation_scale**2)
        )
        order = np.argsort(score, axis=None)
        flat = int(order[min(rank, len(order) - 1)])
        selected.append(tuple(int(value) for value in np.unravel_index(flat, score.shape)))
    return selected


def _contact_residuals(
    pose: np.ndarray,
    parent_pose: ParentPoses,
    targets: Sequence[ContactTarget],
    selected: Sequence[tuple[int, int]],
    config: OptimizerConfig,
) -> list[np.ndarray]:
    residuals = []
    for target, (child_index, parent_index) in zip(targets, selected):
        child_point = transform_points(
            pose, target.child.points[child_index][None]
        )[0]
        child_normal = transform_directions(
            pose, target.child.normals[child_index][None]
        )[0]
        fixed_pose = _target_parent_pose(target, parent_pose)
        if fixed_pose is None:
            parent_point = target.parent.points[parent_index]
            parent_normal = target.parent.normals[parent_index]
        else:
            parent_point = transform_points(
                fixed_pose, target.parent.points[parent_index][None]
            )[0]
            parent_normal = transform_directions(
                fixed_pose, target.parent.normals[parent_index][None]
            )[0]
        weight = math.sqrt(max(target.cluster.importance, 1.0e-6))
        residuals.append(weight * (child_point - parent_point) / config.gap_scale)
        residuals.append(weight * (child_normal + parent_normal) / config.normal_scale)
    return residuals


def _correspondence_descriptor(
    targets: Sequence[ContactTarget],
    selection: Sequence[int],
    *,
    child: bool,
    scale: float,
    parent_pose: ParentPoses = None,
) -> np.ndarray:
    samples = [
        target.child_global if child else target.parent_global for target in targets
    ]
    points = np.asarray(
        [sample.points[index] for sample, index in zip(samples, selection)]
    )
    normals = np.asarray(
        [sample.normals[index] for sample, index in zip(samples, selection)]
    )
    if not child:
        world = [
            _world_patch(sample, _target_parent_pose(target, parent_pose))
            for target, sample in zip(targets, samples)
        ]
        points = np.asarray([value[0][index] for value, index in zip(world, selection)])
        normals = -np.asarray([value[1][index] for value, index in zip(world, selection)])
    values = []
    for first, second in itertools.combinations(range(len(targets)), 2):
        offset = points[second] - points[first]
        distance = float(np.linalg.norm(offset))
        direction = offset / max(distance, 1.0e-9)
        values.extend(
            (
                distance / scale,
                float(np.dot(normals[first], normals[second])),
                float(np.dot(normals[first], direction)),
                float(np.dot(normals[second], direction)),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _multi_contact_pose(
    targets: Sequence[ContactTarget],
    selections: Sequence[tuple[int, int]],
    parent_pose: ParentPoses,
) -> np.ndarray:
    child_points = np.asarray(
        [target.child_global.points[child] for target, (child, _) in zip(targets, selections)]
    )
    child_normals = np.asarray(
        [target.child_global.normals[child] for target, (child, _) in zip(targets, selections)]
    )
    parent_points = []
    desired_normals = []
    for target, (_, parent) in zip(targets, selections):
        points, normals = _world_patch(target.parent_global, _target_parent_pose(target, parent_pose))
        parent_points.append(points[parent])
        desired_normals.append(-normals[parent])
    parent_points = np.asarray(parent_points)
    desired_normals = np.asarray(desired_normals)
    child_center = child_points.mean(axis=0)
    parent_center = parent_points.mean(axis=0)
    child_vectors = child_points - child_center
    parent_vectors = parent_points - parent_center
    child_lengths = np.linalg.norm(child_vectors, axis=1, keepdims=True)
    parent_lengths = np.linalg.norm(parent_vectors, axis=1, keepdims=True)
    child_directions = np.divide(
        child_vectors,
        child_lengths,
        out=np.zeros_like(child_vectors),
        where=child_lengths > 1.0e-9,
    )
    parent_directions = np.divide(
        parent_vectors,
        parent_lengths,
        out=np.zeros_like(parent_vectors),
        where=parent_lengths > 1.0e-9,
    )
    source_vectors = np.concatenate((child_directions, child_normals), axis=0)
    target_vectors = np.concatenate((parent_directions, desired_normals), axis=0)
    weights = np.concatenate(
        (
            np.full(len(targets), 25.0),
            np.ones(len(targets)),
        )
    )
    rotation = Rotation.align_vectors(
        target_vectors, source_vectors, weights=weights
    )[0].as_matrix()
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = parent_center - rotation @ child_center
    return pose


def joint_contact_residuals(targets, selections, poses, fixed_poses, config):
    """Both endpoints of an intra-node constraint use their current variables."""
    world = {**fixed_poses, **poses}
    return [
        residual
        for target, selection in zip(targets, selections)
        for residual in _contact_residuals(
            poses[target.cluster.child],
            world,
            [target],
            [selection],
            config,
        )
    ]


def joint_collision_penetrations(poses, collisions, fixed_objects) -> np.ndarray:
    """Every moving/fixed pair and every unordered moving/moving pair, once."""
    depths = [
        approximate_penetration(pose, collisions[name], fixed.pose, fixed.collision)
        for name, pose in poses.items()
        for fixed in fixed_objects.values()
    ]
    depths.extend(
        approximate_penetration(poses[a], collisions[a], poses[b], collisions[b])
        for a, b in itertools.combinations(poses, 2)
    )
    return np.asarray(depths, dtype=float)


if __name__ == "__main__":
    unittest.main()
