from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from sim_newton_world.PhysicsDR.PoseTransfer.contact_trace import NativeContactSample
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import (
    SurfaceAnchor,
    TopologyMesh,
    cluster_contacts,
    estimate_surface_stretch,
    grow_contact_patch,
)
from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import (
    OptimizerConfig,
    PoseCandidate,
    SelectedContact,
    filter_and_deduplicate,
)
from sim_newton_world.PhysicsDR.PoseTransfer.visualization import (
    PoseTransferVisualizationConfig,
    rank_scenes_by_physics_quality,
)


class ContactPoseTransferTest(unittest.TestCase):
    def test_optimizer_defaults_use_adaptive_256_budget(self) -> None:
        config = OptimizerConfig()
        self.assertEqual(config.hypothesis_count, 256)
        self.assertEqual(config.max_refinement_candidates, 256)
        self.assertEqual(config.global_region_scales, (0.375, 0.625, 1.0))

    def test_rollout_selection_ranks_finite_physics_quality(self) -> None:
        scenes = [
            SimpleNamespace(
                candidate_id=3,
                physics=SimpleNamespace(quality=0.40),
            ),
            SimpleNamespace(
                candidate_id=2,
                physics=SimpleNamespace(quality=float("nan")),
            ),
            SimpleNamespace(
                candidate_id=1,
                physics=SimpleNamespace(quality=0.95),
            ),
            SimpleNamespace(
                candidate_id=0,
                physics=SimpleNamespace(quality=0.95),
            ),
        ]
        ranked = rank_scenes_by_physics_quality(scenes)
        self.assertEqual([scene.candidate_id for scene in ranked], [0, 1, 3, 2])

    def test_region_growth_does_not_cross_thin_shell_side_wall(self) -> None:
        box = trimesh.creation.box(extents=(0.10, 0.10, 0.004))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "thin_box.obj"
            box.export(path)
            mesh = TopologyMesh.load("thin_box", path, (1, 1, 1))

        top_faces = np.flatnonzero(mesh.face_normals[:, 2] > 0.99)
        bottom_faces = set(np.flatnonzero(mesh.face_normals[:, 2] < -0.99))
        patch = grow_contact_patch(
            mesh,
            int(top_faces[0]),
            radius=0.20,
            normal_angle_deg=30.0,
            curvature_weight=1.0,
            curvature_scale_deg=15.0,
        )
        self.assertEqual(set(patch), set(map(int, top_faces)))
        self.assertTrue(set(patch).isdisjoint(bottom_faces))

    def test_region_growth_uses_curvature_as_a_soft_path_cost(self) -> None:
        mesh = TopologyMesh(
            name="synthetic_strip",
            path=Path("synthetic_strip.obj"),
            vertices=np.zeros((3, 3), dtype=np.float64),
            faces=np.zeros((3, 3), dtype=np.int64),
            face_normals=np.tile((0.0, 0.0, 1.0), (3, 1)),
            vertex_normals=np.tile((0.0, 0.0, 1.0), (3, 1)),
            face_adjacency=np.asarray(((0, 1), (1, 2)), dtype=np.int64),
            face_centroids=np.asarray(
                ((0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.02, 0.0, 0.0))
            ),
            face_curvatures=np.deg2rad((0.0, 0.0, 30.0)),
        )
        no_penalty = grow_contact_patch(
            mesh,
            0,
            radius=0.025,
            normal_angle_deg=30.0,
            curvature_weight=0.0,
            curvature_scale_deg=10.0,
        )
        penalized = grow_contact_patch(
            mesh,
            0,
            radius=0.025,
            normal_angle_deg=30.0,
            curvature_weight=2.0,
            curvature_scale_deg=10.0,
        )
        larger_budget = grow_contact_patch(
            mesh,
            0,
            radius=0.10,
            normal_angle_deg=30.0,
            curvature_weight=2.0,
            curvature_scale_deg=10.0,
        )
        self.assertIn(2, no_penalty)
        self.assertNotIn(2, penalized)
        self.assertIn(2, larger_budget)

    def test_region_growth_limits_cumulative_normal_drift_from_seed(self) -> None:
        angles = np.deg2rad((0.0, 25.0, 50.0, 75.0))
        normals = np.column_stack(
            (np.sin(angles), np.zeros(len(angles)), np.cos(angles))
        )
        mesh = TopologyMesh(
            name="curved_strip",
            path=Path("curved_strip.obj"),
            vertices=np.zeros((3, 3), dtype=np.float64),
            faces=np.zeros((4, 3), dtype=np.int64),
            face_normals=normals,
            vertex_normals=np.tile((0.0, 0.0, 1.0), (3, 1)),
            face_adjacency=np.asarray(((0, 1), (1, 2), (2, 3)), dtype=np.int64),
            face_centroids=np.asarray(
                (
                    (0.00, 0.0, 0.0),
                    (0.01, 0.0, 0.0),
                    (0.02, 0.0, 0.0),
                    (0.03, 0.0, 0.0),
                )
            ),
            face_curvatures=np.zeros(4, dtype=np.float64),
        )
        patch = grow_contact_patch(
            mesh,
            0,
            radius=0.10,
            normal_angle_deg=35.0,
            global_normal_angle_deg=60.0,
            curvature_weight=0.0,
        )
        self.assertEqual(patch, (0, 1, 2))

    def test_anchor_transfer_cannot_expand_beyond_source_patch(self) -> None:
        mesh = TopologyMesh(
            name="object",
            path=Path("target.obj"),
            vertices=np.asarray(
                ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
            ),
            faces=np.zeros((4, 3), dtype=np.int64),
            face_normals=np.tile((0.0, 0.0, 1.0), (4, 1)),
            vertex_normals=np.tile((0.0, 0.0, 1.0), (3, 1)),
            face_adjacency=np.asarray(((0, 1), (1, 2), (2, 3)), dtype=np.int64),
            face_centroids=np.asarray(
                (
                    (0.00, 0.0, 0.0),
                    (0.01, 0.0, 0.0),
                    (0.02, 0.0, 0.0),
                    (0.03, 0.0, 0.0),
                )
            ),
            face_curvatures=np.zeros(4, dtype=np.float64),
        )
        anchor = SurfaceAnchor(
            object_name="object",
            face_id=0,
            barycentric=np.asarray((1.0, 0.0, 0.0)),
            local_point=np.zeros(3),
            local_normal=np.asarray((0.0, 0.0, 1.0)),
            patch_face_ids=(0, 1),
            mapping_distance=0.0,
            global_patch_face_ids=(0, 1, 2),
            patch_radius=0.10,
            global_patch_radius=0.10,
        )
        transferred = anchor.transfer(mesh)
        self.assertEqual(transferred.patch_face_ids, (0, 1))
        self.assertEqual(transferred.global_patch_face_ids, (0, 1, 2))

    def test_fpsa_patch_stretch_scales_target_search_radius(self) -> None:
        triangle = trimesh.Trimesh(
            vertices=np.asarray(
                ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0))
            ),
            faces=np.asarray(((0, 1, 2),)),
            process=False,
        )
        stretched = triangle.copy()
        stretched.vertices *= 2.0
        compressed = triangle.copy()
        compressed.vertices *= 0.25
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.obj"
            stretched_path = Path(directory) / "stretched.obj"
            compressed_path = Path(directory) / "compressed.obj"
            triangle.export(source_path)
            stretched.export(stretched_path)
            compressed.export(compressed_path)
            source = TopologyMesh.load("object", source_path, (1, 1, 1))
            target_stretched = TopologyMesh.load(
                "object", stretched_path, (1, 1, 1)
            )
            target_compressed = TopologyMesh.load(
                "object", compressed_path, (1, 1, 1)
            )
        stretch = estimate_surface_stretch(source, target_stretched, (0,))
        self.assertAlmostEqual(stretch.ratio, 2.0)
        anchor = SurfaceAnchor(
            object_name="object",
            face_id=0,
            barycentric=np.asarray((1 / 3, 1 / 3, 1 / 3)),
            local_point=source.point(0, (1 / 3, 1 / 3, 1 / 3)),
            local_normal=source.face_normals[0],
            patch_face_ids=(0,),
            global_patch_face_ids=(0,),
            mapping_distance=0.0,
            patch_radius=0.02,
            global_patch_radius=0.10,
        )
        expanded = anchor.transfer(target_stretched, source)
        self.assertAlmostEqual(expanded.fpsa_local_stretch, 2.0)
        self.assertAlmostEqual(expanded.fpsa_global_stretch, 2.0)
        self.assertAlmostEqual(expanded.patch_radius, 0.04)
        self.assertAlmostEqual(expanded.global_patch_radius, 0.20)

        shrunk = anchor.transfer(target_compressed, source)
        self.assertAlmostEqual(shrunk.fpsa_global_stretch, 0.50)
        self.assertAlmostEqual(shrunk.global_patch_radius, 0.05)

    def test_contact_clustering_preserves_separate_persistent_regions(self) -> None:
        samples = []
        for step in range(10):
            for point, force in (((0.0, 0.0, 0.0), 2.0), ((0.05, 0.0, 0.0), 0.1)):
                samples.append(
                    NativeContactSample(
                        input_index=0,
                        step=step,
                        time=step * 0.01,
                        object_a="parent",
                        object_b="child",
                        position=np.asarray(point, dtype=np.float64),
                        normal_a_to_b=np.asarray((0.0, 0.0, 1.0)),
                        distance=-0.001,
                        normal_force=force,
                        normal_impulse=force * 0.01,
                    )
                )
        clusters = cluster_contacts(
            samples,
            child="child",
            parent="parent",
            sampled_steps=10,
            radius=0.01,
        )
        self.assertEqual(len(clusters), 2)
        self.assertEqual([value.persistence_fraction for value in clusters], [1.0, 1.0])
        self.assertGreater(clusters[0].mean_normal_force, clusters[1].mean_normal_force)
        np.testing.assert_allclose(clusters[0].normal_child_to_parent, (0.0, 0.0, -1.0))

    def test_face_barycentric_anchor_transfers_by_topology(self) -> None:
        source = trimesh.Trimesh(
            vertices=np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=float),
            faces=np.asarray(((0, 1, 2),)),
            process=False,
        )
        target = source.copy()
        target.vertices[2, 2] = 1.0
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "source.obj"
            target_path = Path(directory) / "target.obj"
            source.export(source_path)
            target.export(target_path)
            source_mesh = TopologyMesh.load("object", source_path, (1, 1, 1))
            target_mesh = TopologyMesh.load("object", target_path, (1, 1, 1))
        source_mesh.assert_correspondence(target_mesh)
        anchor = SurfaceAnchor(
            object_name="object",
            face_id=0,
            barycentric=np.asarray((0.2, 0.3, 0.5)),
            local_point=source_mesh.point(0, (0.2, 0.3, 0.5)),
            local_normal=np.asarray((0.0, -1.0, 0.0)),
            patch_face_ids=(0,),
            mapping_distance=0.0,
        )
        transferred = anchor.transfer(target_mesh)
        np.testing.assert_allclose(
            transferred.local_point,
            target_mesh.point(0, anchor.barycentric),
        )

    def test_anchor_transfer_does_not_flip_target_mesh_normal(self) -> None:
        triangle = trimesh.Trimesh(
            vertices=np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0)), dtype=float),
            faces=np.asarray(((0, 1, 2),)),
            process=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "triangle.obj"
            triangle.export(path)
            mesh = TopologyMesh.load("object", path, (1, 1, 1))
        raw_normal = mesh.vertex_normals[mesh.faces[0]].mean(axis=0)
        raw_normal /= np.linalg.norm(raw_normal)
        anchor = SurfaceAnchor(
            object_name="object",
            face_id=0,
            barycentric=np.asarray((1 / 3, 1 / 3, 1 / 3)),
            local_point=mesh.point(0, (1 / 3, 1 / 3, 1 / 3)),
            local_normal=-raw_normal,
            patch_face_ids=(0,),
            mapping_distance=0.0,
        )
        transferred = anchor.transfer(mesh)
        self.assertGreater(float(np.dot(transferred.local_normal, raw_normal)), 0.99)
        self.assertLess(
            float(np.dot(transferred.local_normal, anchor.local_normal)), -0.99
        )

    def test_deduplication_keeps_lowest_cost_feasible_candidate(self) -> None:
        pose = np.eye(4)
        candidate = lambda candidate_id, cost: PoseCandidate(
            candidate_id=candidate_id,
            pose=pose.copy(),
            contact_subset=(0,),
            gap_errors=(0.0,),
            normal_errors_deg=(0.0,),
            relocation_distances=(0.0,),
            max_penetration=0.0,
            pose_translation_delta=0.0,
            pose_rotation_delta_deg=0.0,
            objective_cost=cost,
            optimization_runtime=0.0,
            success=True,
            message="test",
        )
        output = filter_and_deduplicate(
            [candidate(0, 10.0), candidate(1, 0.0)], OptimizerConfig()
        )
        self.assertEqual([value.candidate_id for value in output], [1])

    def test_candidate_filter_enforces_contact_gates(self) -> None:
        pose = np.eye(4)

        def candidate(candidate_id, gap, normal):
            return PoseCandidate(
                candidate_id=candidate_id,
                pose=pose.copy(),
                contact_subset=(0,),
                gap_errors=(gap,),
                normal_errors_deg=(normal,),
                relocation_distances=(0.0,),
                max_penetration=0.0,
                pose_translation_delta=0.0,
                pose_rotation_delta_deg=0.0,
                objective_cost=float(candidate_id),
                optimization_runtime=0.0,
                success=True,
                message="test",
            )

        output = filter_and_deduplicate(
            (
                candidate(0, 0.001, 10.0),
                candidate(1, 0.003, 10.0),
                candidate(2, 0.001, 20.0),
            ),
            OptimizerConfig(),
        )
        self.assertEqual([value.candidate_id for value in output], [0])

    def test_selected_contacts_are_serialized_for_visualization(self) -> None:
        point = np.asarray((0.1, 0.2, 0.3), dtype=np.float64)
        contact = SelectedContact(
            cluster_id=4,
            child_point_world=point,
            parent_point_world=point + 0.001,
            child_normal_world=np.asarray((1.0, 0.0, 0.0)),
            parent_normal_world=np.asarray((-1.0, 0.0, 0.0)),
            child_relocation=0.002,
            parent_relocation=0.003,
        )
        candidate = PoseCandidate(
            candidate_id=1,
            pose=np.eye(4),
            contact_subset=(4,),
            gap_errors=(0.001,),
            normal_errors_deg=(0.0,),
            relocation_distances=(0.0036,),
            max_penetration=0.0,
            pose_translation_delta=0.0,
            pose_rotation_delta_deg=0.0,
            objective_cost=0.0,
            optimization_runtime=0.0,
            success=True,
            message="test",
            selected_contacts=(contact,),
        )
        serialized = candidate.to_dict()["selected_contacts"]
        self.assertEqual(serialized[0]["cluster_id"], 4)
        np.testing.assert_allclose(serialized[0]["child_point_world"], point)

    def test_pose_transfer_visualization_config_validation(self) -> None:
        defaults = PoseTransferVisualizationConfig.from_mapping({})
        self.assertEqual(defaults.rollout_top_k, 10)
        self.assertEqual(defaults.rollout_page_size, 10)
        self.assertEqual(defaults.hypothesis_top_k, 16)
        self.assertEqual(defaults.hypothesis_page_size, 16)
        config = PoseTransferVisualizationConfig.from_mapping(
            {
                "enabled": True,
                "video_fps": 24,
                "rollout_top_k": 512,
                "rollout_page_size": 32,
                "hypothesis_top_k": 512,
                "hypothesis_page_size": 32,
            }
        )
        self.assertTrue(config.enabled)
        self.assertEqual(config.video_fps, 24)
        self.assertEqual(config.rollout_top_k, 512)
        self.assertEqual(config.rollout_page_size, 32)
        self.assertEqual(config.hypothesis_top_k, 512)
        self.assertEqual(config.hypothesis_page_size, 32)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            PoseTransferVisualizationConfig.from_mapping({"unknown": True})


if __name__ == "__main__":
    unittest.main()
