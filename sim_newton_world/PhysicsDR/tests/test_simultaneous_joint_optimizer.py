"""Behavioral regressions for simultaneous 6*N joint-node optimization."""

from dataclasses import replace
import unittest

import numpy as np

from sim_newton_world.PhysicsDR.tests import test_joint_node_pose_transfer as fixtures
from sim_newton_world.PhysicsDR.tests import test_physics_contact_simplification as joint


class SimultaneousJointOptimizerTest(unittest.TestCase):
    def fixture(self, count=2):
        targets, fixed, reference, collision, config = (
            fixtures.JointNodePoseTransferTest().fixtures()
        )
        poses = {"child": reference.copy(), "peer": fixed.pop("peer").pose.copy()}
        # The second object has its own mandatory tree support anchors.
        for target in targets[:2]:
            parent = replace(target.parent, points=target.parent.points + [0.1, 0, 0])
            targets.append(
                replace(
                    target,
                    cluster=replace(target.cluster, child="peer"),
                    parent=parent,
                    parent_global=parent,
                )
            )
        if count == 3:
            poses["third"] = reference.copy()
            poses["third"][0, 3] = -0.12
            for target in targets[:2]:
                parent = replace(
                    target.parent, points=target.parent.points + [-0.12, 0, 0]
                )
                targets.append(
                    replace(
                        target,
                        cluster=replace(target.cluster, child="third"),
                        parent=parent,
                        parent_global=parent,
                    )
                )
        config = replace(
            config, max_nfev=60, hypothesis_count=4, max_refinement_candidates=4
        )
        return targets, poses, {name: collision for name in poses}, fixed, config


    def test_intra_contact_residual_depends_on_both_moving_endpoints(self):
        targets, poses, _, fixed, config = self.fixture()
        intra = [t for t in targets if not t.mandatory]
        fixed_poses = {name: obj.pose for name, obj in fixed.items()}
        original = np.concatenate(
            joint.joint_contact_residuals(intra, [(0, 0)], poses, fixed_poses, config)
        )
        np.testing.assert_allclose(original, 0, atol=1e-12)
        poses["peer"][0, 3] += 0.01
        moved_peer = np.concatenate(
            joint.joint_contact_residuals(intra, [(0, 0)], poses, fixed_poses, config)
        )
        self.assertGreater(np.linalg.norm(moved_peer), 1)
        poses["child"][0, 3] += 0.01
        both = np.concatenate(
            joint.joint_contact_residuals(intra, [(0, 0)], poses, fixed_poses, config)
        )
        np.testing.assert_allclose(both, original, atol=1e-12)

    def test_collisions_include_moving_pairs_without_intra_constraints(self):
        _, poses, collisions, fixed, _ = self.fixture()
        poses["peer"][:3, 3] = [0.02, 0.01, 0.11]
        depths = joint.joint_collision_penetrations(poses, collisions, fixed)
        self.assertEqual(len(depths), 5)  # 2*2 fixed pairs + cup/cup
        self.assertGreater(depths[-1], 0.005)




if __name__ == "__main__":
    unittest.main()
