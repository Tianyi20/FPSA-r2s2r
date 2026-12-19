"""Regression coverage for FPSA annotation selection and coordinate conversion."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from sim_newton_world.PhysicsDR.core import SAM3D_LOCAL_AXIS_ROTATION
from sim_newton_world.dataset_generation.WorldSampler.grasp_geometry import (
    CupGrasp,
    GraspPlanningError,
    clear_cup_grasp,
    load_cup_grasp,
)


class FPSAGraspTests(unittest.TestCase):
    def test_rim_grasp_mirrors_only_to_the_side_away_from_the_other_cup(self):
        rim_center = np.array([0.012, -0.027, 0.02])
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        rim_vertices = rim_center + 0.055 * np.column_stack(
            (np.cos(angles), np.sin(angles), np.zeros_like(angles))
        )
        tcp = np.eye(4)
        tcp[:3, :3] = Rotation.from_euler("xyz", [3.0, 0.2, -0.3]).as_matrix()
        tcp[:3, 3] = rim_center + [0.05, 0, 0]
        grasp = CupGrasp(Path("grasp.yaml"), tcp, "annotation")

        cluster_pose = np.eye(4)
        cluster_pose[:3, :3] = Rotation.from_euler("xyz", [0.5, -0.8, 1.2]).as_matrix()
        cluster_pose[:3, 3] = [0.4, 0.1, 0.2]
        assets = {
            "manipulated_cup": SimpleNamespace(mesh=SimpleNamespace(vertices=rim_vertices)),
            "static_cup": SimpleNamespace(mesh=SimpleNamespace(vertices=np.zeros((1, 3)))),
            "mug_tree": SimpleNamespace(mesh=SimpleNamespace(vertices=np.ones((1, 3)))),
        }
        for static_side in (-1, 1):
            with self.subTest(static_side=static_side):
                static_pose = np.eye(4)
                static_pose[:3, 3] = rim_center + [0.3 * static_side, 0, 0]
                poses = dict(
                    manipulated_cup=cluster_pose, static_cup=cluster_pose @ static_pose,
                    mug_tree=cluster_pose,
                )
                chosen = clear_cup_grasp(grasp, assets, poses)
                self.assertEqual(chosen.mirrored, static_side > 0)
                self.assertEqual(chosen.rim_offset_deg, 0)
                np.testing.assert_allclose(chosen.local_tcp[:3, 3], rim_center - [0.05 * static_side, 0, 0])
                rotation = chosen.local_tcp[:3, :3]
                self.assertAlmostEqual(np.linalg.det(rotation), 1.0)
                stretch = [-static_side, 1, 1]
                np.testing.assert_allclose(rotation[:, 2], tcp[:3, 2] * stretch)
                if static_side < 0:
                    np.testing.assert_allclose(chosen.local_tcp, tcp)

        rack_point = chosen.local_tcp[:3, 3] - 0.07 * chosen.local_tcp[:3, 2]
        assets["mug_tree"].mesh.vertices = rack_point[None, :]
        adjusted = clear_cup_grasp(grasp, assets, poses)
        self.assertNotEqual(adjusted.rim_offset_deg, 0)
        self.assertLessEqual(adjusted.local_tcp[0, 3], rim_center[0] + 1e-10)

    def test_each_mesh_uses_its_tcp_and_ignores_opening_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(2):
                mesh = Path(directory) / f'tool_chain_{i:06d}.obj'
                tcp = np.eye(4)
                tcp[:3, :3] = Rotation.from_euler('xyz', [0.2, -0.3, 0.4]).as_matrix()
                tcp[:3, 3] = [i + 0.1, 0.2, -0.3]
                data = dict(mesh_path=str(mesh), reference_frame='mesh_local_frame',
                            T_mesh_hand=np.eye(4).tolist(), T_mesh_hand_tcp=tcp.tolist(),
                            opening_width_m='ignored', finger_joint_m='ignored',
                            pregrasp_opening_width_m='ignored')
                path = mesh.with_name(mesh.stem + '_grasp.yaml')
                path.write_text(yaml.safe_dump(data))
                grasp = load_cup_grasp(SimpleNamespace(source_path=mesh, scale=np.full(3, 0.2)))
                self.assertEqual(grasp.path, path)
                np.testing.assert_allclose(grasp.local_tcp[:3, 3], SAM3D_LOCAL_AXIS_ROTATION @ (0.2 * tcp[:3, 3]))
                np.testing.assert_allclose(grasp.local_tcp[:3, :3], SAM3D_LOCAL_AXIS_ROTATION @ tcp[:3, :3], atol=1e-12)

    def test_missing_sample_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory) / 'tool_chain_000001.obj'
            (Path(directory) / 'grasp_pose.yaml').write_text('{}')
            with self.assertRaisesRegex(GraspPlanningError, 'Missing grasp'):
                load_cup_grasp(SimpleNamespace(source_path=mesh))
