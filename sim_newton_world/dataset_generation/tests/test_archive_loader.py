"""Archive replay invariants; run in the newton environment."""

import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from sim_newton_world.Archive_Loader import ArchiveLoader
from sim_newton_world.PhysicsDR.core import MeshCatalog, MeshConfig


class ArchiveLoaderTests(unittest.TestCase):
    def test_cluster_transform_preserves_relative_poses(self):
        poses = {}
        for i in range(3):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler(
                "xyz", [0.2 * i, -0.1 * i, 0.5 * i]
            ).as_matrix()
            pose[:3, 3] = [0.4 + 0.03 * i, 0.02 * i, 0.1 * i]
            poses[str(i)] = pose
        transformed, delta = ArchiveLoader.transform_cluster(
            poses, [0.02, -0.01, 0], 0.3, poses["0"][:3, 3]
        )
        for key in poses:
            np.testing.assert_allclose(transformed[key], delta @ poses[key])
            np.testing.assert_allclose(
                np.linalg.inv(transformed["0"]) @ transformed[key],
                np.linalg.inv(poses["0"]) @ poses[key],
                atol=1e-12,
            )

    def test_home_facing_grasp_placement_preserves_cluster(self):
        from sim_newton_world.dataset_generation.WorldSampler.cluster_placement import (
            place_cluster,
        )

        rack = np.eye(4)
        rack[:3, 3] = [0.4, 0.02, 0.1]
        cup = rack.copy()
        cup[:3, :3] = Rotation.from_euler("z", 140, degrees=True).as_matrix()
        cup[:3, 3] += 0.06 * cup[:3, 0]
        poses = {"mug_tree": rack, "manipulated_cup": cup, "static_cup": rack.copy()}
        grasp = np.eye(4)
        grasp[:3, :3] = Rotation.from_euler("xyz", [0.2, 0.7, -0.4]).as_matrix()
        grasp[:3, 3] = [0.034, -0.015, 0.02]
        home_xy = np.array([0.63, -0.16])
        anchor_xy = np.array([0.44, 0.0])
        jitter = np.array([0.02, 0.01])
        for seed in range(20):
            placed, delta = place_cluster(
                poses,
                np.random.default_rng(seed),
                grasp_local_tcp=grasp,
                home_tcp_xy=home_xy,
                grasp_anchor_xy=anchor_xy,
                randomize=True,
                x_jitter=jitter[0],
                y_jitter=jitter[1],
            )
            placed_grasp = placed["manipulated_cup"] @ grasp
            offset = np.random.default_rng(seed).uniform(-jitter, jitter)
            np.testing.assert_allclose(placed_grasp[:2, 3], anchor_xy + offset)
            self.assertAlmostEqual(placed_grasp[2, 3], (cup @ grasp)[2, 3])
            ray = -placed_grasp[:2, 2]
            toward_home = home_xy - placed_grasp[:2, 3]
            np.testing.assert_allclose(
                ray / np.linalg.norm(ray), toward_home / np.linalg.norm(toward_home)
            )
            for name in poses:
                np.testing.assert_allclose(placed[name], delta @ poses[name])
                np.testing.assert_allclose(
                    np.linalg.inv(placed["mug_tree"]) @ placed[name],
                    np.linalg.inv(rack) @ poses[name],
                    atol=1e-12,
                )
        replay, _ = place_cluster(
            poses,
            np.random.default_rng(0),
            grasp_local_tcp=grasp,
            home_tcp_xy=home_xy,
            grasp_anchor_xy=None,
            randomize=True,
            x_jitter=0.02,
            y_jitter=0.02,
        )
        for name in poses:
            np.testing.assert_array_equal(replay[name], poses[name])

    def test_read_only_missing_proxy_does_not_generate(self):
        catalog = MeshCatalog(
            MeshConfig(reconstruction_dir=Path("/nonexistent")), read_only=True
        )
        with patch(
            "sim_newton_world.src.mesh_utils.coacd_convex_decomposition"
        ) as generate:
            with self.assertRaises(FileNotFoundError):
                catalog._build_coacd_meshes(
                    "cup", Path("/nonexistent/cup.obj"), np.ones(3)
                )
            generate.assert_not_called()

    def test_home_facing_grasp_without_randomization_uses_exact_anchor(self):
        from sim_newton_world.dataset_generation.WorldSampler.cluster_placement import (
            place_cluster,
        )

        rack = np.eye(4)
        cup = np.eye(4)
        cup[:3, 3] = [0.3, 0.1, 0.2]
        grasp = np.eye(4)
        grasp[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()
        poses = {"mug_tree": rack, "manipulated_cup": cup}
        placed, _ = place_cluster(
            poses, np.random.default_rng(0), grasp_local_tcp=grasp,
            home_tcp_xy=(0.6, 0), grasp_anchor_xy=(0.44, 0),
            randomize=False, x_jitter=0.02, y_jitter=0.02,
        )
        placed_grasp = placed["manipulated_cup"] @ grasp
        np.testing.assert_allclose(placed_grasp[:3, 3], [0.44, 0, 0.2], atol=1e-12)
        np.testing.assert_allclose(-placed_grasp[:2, 2], [1, 0], atol=1e-12)

    def test_legacy_fpsa_grasp_stays_at_the_calibrated_mouth(self):
        from sim_newton_world.dataset_generation.WorldSampler.grasp_geometry import (
            grasp_retreat_axis,
            load_cup_grasp,
        )

        loader = ArchiveLoader("outputs/geometry_dataset/ExtractCupOnRack")
        _, assets, _ = loader.load(0)
        base = loader.base_assets["manipulated_cup"]
        grasp = load_cup_grasp(assets["manipulated_cup"], base)
        calibrated = load_cup_grasp(base)
        self.assertEqual(grasp.path.name, "tool_chain_000000_grasp.yaml")
        self.assertEqual(grasp.source, "retransferred_world_calibration")
        # This sample shortens the cup. Its contact shifts toward the base
        # along the cup axis, while keeping the calibrated mouth-side approach.
        self.assertLess(grasp.local_tcp[2, 3], calibrated.local_tcp[2, 3])
        self.assertGreater(
            np.dot(grasp.local_tcp[:3, 2], calibrated.local_tcp[:3, 2]), 0.95
        )
        # Cup mesh local +Z points out of its mouth. The Panda wrist and
        # pregrasp both sit behind the fingertips along the TCP's -Z axis.
        self.assertGreater(grasp_retreat_axis(grasp.local_tcp[:3, :3])[2], 0.95)

    def test_archive_replay_is_read_only_and_signature_checked(self):
        loader = ArchiveLoader("outputs/geometry_dataset/ExtractCupOnRack")
        # A replay must not regenerate proxies or write metadata alongside them.
        with (
            patch.object(
                Path, "write_text", side_effect=AssertionError("archive write")
            ),
            patch(
                "sim_newton_world.src.mesh_utils.coacd_convex_decomposition",
                side_effect=AssertionError("proxy regeneration"),
            ),
        ):
            row, assets, poses = loader.load(0)
            self.assertEqual(set(assets), set(poses))
            for name, asset in assets.items():
                self.assertEqual(
                    asset.geometry_signature,
                    row["hypothesis"]["runtime_geometry_signatures"][name],
                )
        loader.by_id[0]["hypothesis"]["runtime_geometry_signatures"]["mug_tree"] = (
            "invalid"
        )
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            loader.load(0)

    def test_robot_signed_group_preserves_self_collision_graph(self):
        from source_worlds.WorldSampler.CupOnRackSim import CupOnRackSim

        sim = CupOnRackSim(verbose=False, randomize_initial_ee_pose=False)
        robot = sim.build_franka()
        excluded = set(
            tuple(sorted(pair)) for pair in robot.shape_collision_filter_pairs
        )
        import newton

        groups = robot.shape_collision_group
        for i in range(robot.shape_count):
            for j in range(i):
                if robot.shape_body[i] == robot.shape_body[j]:
                    continue
                if not all(
                    robot.shape_flags[k] & newton.ShapeFlags.COLLIDE_SHAPES
                    for k in (i, j)
                ):
                    continue
                old_collision = (
                    groups[i] != 0 and groups[j] != 0 and (j, i) not in excluded
                )
                self.assertFalse(
                    old_collision, f"Cannot replace imported pair exclusions: {i}, {j}"
                )


if __name__ == "__main__":
    unittest.main()
