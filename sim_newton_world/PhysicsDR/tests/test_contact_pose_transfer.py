from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from sim_newton_world.PoseTransfer.contact_trace import NativeContactSample
from sim_newton_world.PoseTransfer.contacts import (
    SurfaceAnchor,
    TopologyMesh,
    cluster_contacts,
)
from sim_newton_world.PoseTransfer.optimizer import (
    OptimizerConfig,
    PoseCandidate,
    SelectedContact,
    filter_and_deduplicate,
)
from sim_newton_world.PoseTransfer.visualization import (
    PoseTransferVisualizationConfig,
)


class ContactPoseTransferTest(unittest.TestCase):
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

    def test_deduplication_keeps_reference_baseline(self) -> None:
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
        config = PoseTransferVisualizationConfig.from_mapping(
            {"enabled": True, "video_fps": 24, "rollout_top_k": 8}
        )
        self.assertTrue(config.enabled)
        self.assertEqual(config.video_fps, 24)
        self.assertEqual(config.rollout_top_k, 8)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            PoseTransferVisualizationConfig.from_mapping({"unknown": True})


if __name__ == "__main__":
    unittest.main()
