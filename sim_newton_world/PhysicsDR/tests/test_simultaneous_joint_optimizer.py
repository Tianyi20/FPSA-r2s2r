"""Behavioral regressions for simultaneous 6*N joint-node optimization."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from sim_newton_world.PhysicsDR.tests import test_joint_node_pose_transfer as fixtures
from sim_newton_world.PoseTransfer import joint_optimizer as joint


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

    def test_solver_moves_every_member_in_one_12_or_18_dimensional_solve(self):
        for count in (2, 3):
            with self.subTest(objects=count):
                targets, poses, collisions, fixed, config = self.fixture(count)
                references = {name: pose.copy() for name, pose in poses.items()}
                for i, pose in enumerate(references.values()):
                    pose[2, 3] += (i + 1) * 0.004
                diagnostics = []

                def seeds(selected, *args):
                    return [(0, references, tuple((0, 0) for _ in selected))]

                with (
                    patch.object(joint, "_joint_seeds", side_effect=seeds),
                    patch.object(
                        joint, "_scaled_global_targets", side_effect=lambda t, *_: t
                    ),
                    patch.object(
                        joint, "_localized_targets", side_effect=lambda t, *_: t
                    ),
                    patch.object(joint, "least_squares", wraps=least_squares) as solve,
                ):
                    values = joint.optimize_joint_pose_hypotheses(
                        targets,
                        references,
                        collisions,
                        fixed,
                        config,
                        mode_diagnostics=diagnostics,
                    )
                self.assertTrue(solve.called)
                self.assertTrue(
                    all(len(call.args[1]) == 6 * count for call in solve.call_args_list)
                )
                residual_sizes = {
                    len(call.args[0](call.args[1])) for call in solve.call_args_list
                }
                collision_pairs = count * len(fixed) + count * (count - 1) // 2
                self.assertEqual(
                    residual_sizes,
                    {12 * count + collision_pairs, 12 * count + 6 + collision_pairs},
                )
                self.assertEqual(
                    {v.contact_relation_mode for v in values},
                    {"parent_only", "parent_plus_intra_node"},
                )
                self.assertEqual(
                    sum(d["budget"] for d in diagnostics), config.hypothesis_count
                )
                for candidate in values:
                    self.assertTrue(candidate.success, candidate.message)
                    self.assertTrue(candidate.contact_feasible, candidate.gap_errors)
                    self.assertEqual(
                        len(candidate.contact_subset),
                        2 * count
                        + int(
                            candidate.contact_relation_mode == "parent_plus_intra_node"
                        ),
                    )
                    for name in poses:
                        self.assertAlmostEqual(
                            candidate.poses[name][2, 3], 0.1, places=5
                        )
                        self.assertFalse(
                            np.allclose(candidate.poses[name], references[name])
                        )
                    self.assertEqual(candidate.to_dict()["optimization_dof"], 6 * count)
                np.testing.assert_array_equal(fixed["tree"].pose, np.eye(4))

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

    def test_joint_seed_generation_and_dedup_preserve_changes_to_second_member(self):
        targets, poses, collisions, fixed, config = self.fixture()
        with (
            patch.object(joint, "_scaled_global_targets", side_effect=lambda t, *_: t),
            patch.object(joint, "_localized_targets", side_effect=lambda t, *_: t),
        ):
            values = joint.optimize_joint_pose_hypotheses(
                targets, poses, collisions, fixed, config
            )
        filtered = joint.filter_and_deduplicate_joint(values, config)
        self.assertTrue(filtered)
        first = filtered[0]
        changed = {name: pose.copy() for name, pose in first.poses.items()}
        changed["peer"][1, 3] += 0.02
        second = replace(first, candidate_id=999, poses=changed)
        result = joint.filter_and_deduplicate_joint([first, first, second], config)
        self.assertEqual(len(result), 2)

    def test_missing_member_support_is_rejected(self):
        targets, poses, collisions, fixed, config = self.fixture()
        with self.assertRaisesRegex(ValueError, "Missing mandatory.*peer"):
            joint.optimize_joint_pose_hypotheses(
                [t for t in targets if t.cluster.child != "peer"],
                poses,
                collisions,
                fixed,
                config,
            )


if __name__ == "__main__":
    unittest.main()
