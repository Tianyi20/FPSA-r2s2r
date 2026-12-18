"""Passive scene checks shared by the Newton support-relationship datasets."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import warp as wp


def index_support_regions(edges):
    """Index each requested region pair in both contact orders."""
    index = defaultdict(list)
    for row, (a, a_region, b, b_region) in enumerate(edges):
        index[a, b].append((row, a_region, b_region))
        index[b, a].append((row, b_region, a_region))
    return dict(index)


class SupportSceneMixin:
    """Measure active contact pairs, pose validity, and drift while gravity acts."""

    def setup_tasks(self):
        """The scene starts with the Panda at its home pose."""

    def set_joint_targets(self):
        """Keep the current Panda targets while stepping the passive scene."""

    def get_object_poses(self, world_id=0):
        poses = self.state_0.body_q.numpy()
        return {
            name: (
                poses[indices[world_id], :3].copy(),
                poses[indices[world_id], 3:].copy(),
            )
            for name, indices in self._object_body_ids.items()
        }

    def get_support_contacts(self):
        """Return per-world masks for active MuJoCo constraints at the expected regions."""
        self.solver.update_contacts(self.contacts, self.state_0)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        first = self.contacts.rigid_contact_shape0.numpy()[:count]
        second = self.contacts.rigid_contact_shape1.numpy()[:count]
        active = self.solver.mjw_data.contact.efc_address.numpy()[:count, 0] >= 0
        matched = np.zeros((len(self.support_names), self.world_count), dtype=bool)
        for s0, s1 in zip(first[active], second[active]):
            a = self._collision_shapes.get(int(s0))
            b = self._collision_shapes.get(int(s1))
            if a is None or b is None or a[0] != b[0]:
                continue
            for index, left_region, right_region in self.support_by_bodies.get((a[1], b[1]), ()):
                if (left_region is None or a[2] == left_region) and (
                    right_region is None or b[2] == right_region
                ):
                    matched[index, a[0]] = True
        return dict(zip(self.support_names, matched))

    def _object_speeds(self):
        velocities = self.state_0.body_qd.numpy()[self._body_indices]
        return np.linalg.norm(velocities[..., :3], axis=-1), np.linalg.norm(
            velocities[..., 3:], axis=-1
        )

    def is_successes(self):
        poses = self.state_0.body_q.numpy()[self._body_indices]
        return self._upright_stack(poses) & np.all(
            list(self.get_support_contacts().values()), axis=0
        )

    def wait_for_scene_stability(self, *, print_velocities=False):
        """Require the complete support graph and low speeds over a continuous window."""
        stable_frames = 0
        for step in range(1, self.settle_steps + 1):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
            linear, angular = self._object_speeds()
            slow = np.all(linear <= self.linear_threshold) and np.all(
                angular <= self.angular_threshold
            )
            stable_frames = (
                stable_frames + 1 if slow and np.all(self.is_successes()) else 0
            )
            if (
                step >= self.settle_min_steps
                and stable_frames >= self.settle_consecutive_steps
            ):
                result = {"steps_run": step, "stable_frames": stable_frames}
                if print_velocities:
                    print(
                        f"{type(self).__name__} settled after {step} frames; peak speeds "
                        f"{linear.max():.3g} m/s and {angular.max():.3g} rad/s"
                    )
                return result
        missing = {
            key: np.flatnonzero(~mask).tolist()
            for key, mask in self.get_support_contacts().items()
            if not np.all(mask)
        }
        raise TimeoutError(
            f"{type(self).__name__} did not settle within {self.settle_steps} frames. "
            f"Missing supports by world: {missing}. "
            f"Peak speeds: {linear.max():.3g} m/s, {angular.max():.3g} rad/s."
        )

    def validate_stability(
        self, hold_frames, position_tolerance=0.001, angle_tolerance_deg=1.0
    ):
        """Monitor drift and all support regions at every frame of a gravity-only hold."""
        if hold_frames < 1:
            raise ValueError("hold_frames must be positive")
        before = self.state_0.body_q.numpy()[self._body_indices]
        distance = np.zeros(before.shape[:-1])
        angle = np.zeros_like(distance)
        contacts = np.zeros((len(self.support_names), self.world_count), dtype=int)
        stack_valid = np.ones(self.world_count, dtype=bool)
        for _ in range(hold_frames):
            self.advance_policy_physics()
            after = self.state_0.body_q.numpy()[self._body_indices]
            distance = np.maximum(
                distance, np.linalg.norm(after[..., :3] - before[..., :3], axis=-1)
            )
            step_angle, _ = self._quaternion_angle_degrees(
                after[..., 3:], before[..., 3:]
            )
            angle = np.maximum(angle, step_angle)
            contacts += np.asarray(list(self.get_support_contacts().values()))
            stack_valid &= self._upright_stack(after)
        passed = (
            stack_valid
            & np.all(contacts == hold_frames, axis=0)
            & np.all(distance <= position_tolerance, axis=1)
            & np.all(angle <= angle_tolerance_deg, axis=1)
        )
        return {
            "hold_frames": int(hold_frames),
            "passed": passed.tolist(),
            "position_tolerance_m": position_tolerance,
            "rotation_tolerance_deg": angle_tolerance_deg,
            "contact_frames": {
                name: values.tolist()
                for name, values in zip(self.support_names, contacts)
            },
            "max_position_drift_m": {
                name: values.tolist()
                for name, values in zip(self._object_body_ids, distance.T)
            },
            "max_rotation_drift_deg": {
                name: values.tolist()
                for name, values in zip(self._object_body_ids, angle.T)
            },
        }
