"""Regression coverage for the archive approach and grasp gates."""

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from sim_newton_world.dataset_generation.WorldSampler.Sim_Archive_PickUp import ArchivePickUpSim
from sim_newton_world.dataset_generation.WorldSampler.archive_controller import CLOSE_PHASE, targets
from sim_newton_world.dataset_generation.WorldSampler.archive_motion import ApproachClearance, plan_approach
from sim_newton_world.dataset_generation.WorldSampler.grasp_geometry import PREGRASP_DISTANCE


class ArchiveMotionTests(unittest.TestCase):
    def test_approach_routes_around_an_obstacle_without_changing_the_insertion_ray(self):
        home = np.array([0.63, -0.16, 0.45])
        grasp = np.array([0.44, 0.0, 0.15])
        rotation = Rotation.from_euler("y", -90, degrees=True).as_quat()
        assets = {
            name: SimpleNamespace(mesh=SimpleNamespace(vertices=np.array([point])))
            for name, point in (("mug_tree", [0.61, -0.08, 0.30]), ("static_cup", [2, 2, 2]))
        }
        clearance = ApproachClearance(assets, {name: np.eye(4) for name in assets})
        self.assertLess(clearance.sweep(home, grasp, rotation, rotation, 0.04, 0.04), 0)
        path, score = plan_approach(clearance, home, rotation, grasp, rotation, 0.04)
        self.assertGreater(score, 0.002)
        np.testing.assert_allclose(path[-1], grasp + [PREGRASP_DISTANCE, 0.0, 0.0])

    def test_closed_grasp_requires_both_fingers_and_stops_only_the_failed_world(self):
        sim = ArchivePickUpSim.__new__(ArchivePickUpSim)
        sim.grasp_check_frame = 4
        sim.close_check_frame = sim.episode_steps = 5
        sim.execution_valid = np.ones(2, dtype=bool)
        sim.archive_metadata = [{}, {}]
        sim.task_done = wp.zeros(2, dtype=wp.int32, device="cpu")
        sim._cup_contacts = lambda: (np.array([[True, False], [True, True]]), None)
        sim._check_grasp_transition()
        np.testing.assert_array_equal(sim.execution_valid, [False, True])
        np.testing.assert_array_equal(sim.task_done.numpy(), [1, 0])
        self.assertIn("execution_error", sim.archive_metadata[0])
        self.assertNotIn("execution_error", sim.archive_metadata[1])

        phase = wp.array([CLOSE_PHASE + 1] * 2, dtype=wp.int32, device="cpu")
        phase_steps = wp.zeros(2, dtype=wp.int32, device="cpu")
        durations = wp.array([2] * (CLOSE_PHASE + 2), dtype=wp.int32, device="cpu")
        positions = np.zeros((2, CLOSE_PHASE + 2, 3), dtype=np.float32)
        positions[:, -1, 2] = 0.1
        position_targets = wp.zeros(2, dtype=wp.vec3, device="cpu")
        rotations = wp.array([[0, 0, 0, 1]] * 2, dtype=wp.vec4, device="cpu")
        wp.launch(targets, dim=2, inputs=[
            phase, phase_steps, durations, wp.array(positions, dtype=wp.vec3, device="cpu"),
            rotations, rotations, position_targets, wp.clone(rotations),
            wp.zeros((2, 2), dtype=wp.float32, device="cpu"), sim.task_done,
        ], device="cpu")
        np.testing.assert_allclose(position_targets.numpy()[:, 2], [0, 0.05])

    def test_unreached_grasp_holds_the_actual_tcp_instead_of_pushing(self):
        sim = ArchivePickUpSim.__new__(ArchivePickUpSim)
        sim.world_count = sim.num_bodies_per_world = 1
        sim.ee_index = 0
        sim.grasp_check_frame = sim.episode_steps = 4
        sim.ee_local_transform = wp.transform(wp.vec3(0), wp.quat_identity())
        reached = [0.4, 0.0, 0.2, 0, 0, 0, 1]
        sim.state_0 = SimpleNamespace(body_q=wp.array([reached], dtype=wp.transform, device="cpu"))
        sim.execution_valid = np.ones(1, dtype=bool)
        sim.archive_metadata = [{"grasp_position": [0.45, 0.0, 0.2], "grasp_quaternion": [0, 0, 0, 1]}]
        sim.task_done = wp.zeros(1, dtype=wp.int32, device="cpu")
        sim.ee_pos_target_interpolated = wp.zeros(1, dtype=wp.vec3, device="cpu")
        sim.ee_rot_target_interpolated = wp.zeros(1, dtype=wp.vec4, device="cpu")
        sim._check_grasp_transition()
        np.testing.assert_array_equal(sim.task_done.numpy(), [1])
        np.testing.assert_allclose(sim.ee_pos_target_interpolated.numpy()[0], reached[:3])
        np.testing.assert_allclose(sim.ee_rot_target_interpolated.numpy()[0], reached[3:])


if __name__ == "__main__":
    unittest.main()
