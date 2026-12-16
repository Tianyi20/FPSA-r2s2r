"""CUDA numerical and integration regressions (run in newton18_ab)."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import mujoco_warp as mjw
import newton
import numpy as np
import torch
import trimesh
import warp as wp

from sim_newton_world.PhysicsDR.core import (
    ObjectGeometry,
    ShapeConfig,
    SolverConfig,
    MotionObjectiveConfig,
    WorldHypothesis,
)
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.PhysicsDR.tests import (
    test_simultaneous_joint_optimizer as fixtures,
)
from sim_newton_world.PhysicsDR.PoseTransfer.batch_collision import NewtonBatchCollisionEvaluator
from sim_newton_world.PhysicsDR.PoseTransfer.gpu_matching import generate_seeds, tensor, exp_so3
from sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer import (
    BatchedHypothesisEngine,
    SolveRequest,
    SeedRecord,
    contact_system,
)
from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import OptimizerConfig
from sim_newton_world.PhysicsDR.tests.test_physics_contact_simplification import _multi_contact_pose, _select_relocations


def box_geometry(size=0.1):
    box = trimesh.creation.box(extents=[size] * 3)
    mesh = newton.Mesh(
        np.asarray(box.vertices, np.float32), np.asarray(box.faces, np.int32).flatten()
    )
    return ObjectGeometry(
        mesh, (mesh,), 1.0, np.zeros(3), np.eye(3) * 0.01, np.full(3, size)
    )


def evaluator():
    return NewtonBatchEvaluator(
        {},
        ShapeConfig(),
        SolverConfig(nconmax=64),
        MotionObjectiveConfig(),
        device=wp.get_device("cuda:0"),
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class GPUHypothesisTests(unittest.TestCase):
    def test_session_reuses_reordered_subset_and_uneven_geometry_rows(self):
        small, large = box_geometry(.1), box_geometry(.2)
        large = replace(large, convex_parts=large.convex_parts * 2)
        poses = {"a": np.eye(4), "b": np.eye(4)}
        poses["a"][2, 3] = poses["b"][2, 3] = .4
        poses["b"][0, 3] = .08
        def request(geometry):
            return SimpleNamespace(reference_poses=poses, fixed_objects={},
                                   geometries={"a": geometry, "b": geometry})
        a, b = request(small), request(large)
        ev = evaluator()
        engine = BatchedHypothesisEngine(ev, capacity=4)
        try:
            expected = {}
            for r in (a, b):
                h = WorldHypothesis(poses, geometries=r.geometries)
                exact = NewtonBatchCollisionEvaluator(ev, h, ("a", "b"), capacity=1)
                expected[id(r)] = tuple(v.clone() for v in exact.evaluate(
                    tensor([[poses[n] for n in ("a", "b")]])
                ))
                del exact
            for rows in ([a,b,a,b], [b,a,b,a], [b], [a,a,a,b], [a]*4, [b,a]):
                bound = engine.mixed_session(rows)
                values = bound.evaluate(tensor([[poses[n] for n in ("a","b")] for r in rows]))
                for index, actual in enumerate(values):
                    torch.testing.assert_close(actual, torch.cat([
                        expected[id(r)][index] for r in rows
                    ]), atol=2e-5, rtol=2e-5)
                self.assertEqual(len(engine.sessions), 1)
                self.assertEqual(engine.session_builds, 1)
                self.assertEqual(bound.session.capacity, 4)
                if len(rows) == 1:
                    # Parked large/small worlds do not emit extra contacts.
                    contacts = bound.session.native_contacts
                    count = int(wp.to_torch(contacts["count"])[0])
                    physical = bound.routes[0][1].item()
                    self.assertTrue((wp.to_torch(contacts["world_id"])[:count] == physical).all())
            c = request(box_geometry(.15))
            engine.mixed_session([c])
            self.assertEqual(engine.session_builds, 2)
            self.assertEqual(len(engine.sessions), 1)
        finally:
            engine.close()
            ev.close()

    def test_routed_results_own_storage_and_overflow_fails_closed(self):
        geometry = box_geometry()
        poses = {"a": np.eye(4), "b": np.eye(4)}
        poses["a"][2, 3] = poses["b"][2, 3] = .4
        poses["b"][0, 3] = .08
        r = SimpleNamespace(reference_poses=poses, fixed_objects={},
                            geometries={"a": geometry, "b": geometry})
        ev = evaluator()
        engine = BatchedHypothesisEngine(ev, capacity=4)
        try:
            bound = engine.mixed_session([r]*4)
            inputs = tensor([[poses[n] for n in ("a", "b")]] * 4)
            first = bound.evaluate(inputs)
            snapshot = tuple(v.clone() for v in first)
            inputs[:, 1, 0, 3] = .5
            bound.evaluate(inputs)
            for actual, expected in zip(first, snapshot):
                torch.testing.assert_close(actual, expected)
            launch = wp.capture_launch
            def overflow(graph):
                launch(graph)
                bound.session.batch.solver.mjw_data.overflow.fill_(int(mjw.OverflowType.CCD))
            with patch.object(wp, "capture_launch", side_effect=overflow):
                self.assertTrue(torch.isinf(bound.evaluate(inputs)[0]).all())
            self.assertTrue(torch.isfinite(bound.evaluate(inputs)[0]).all())
        finally:
            engine.close()
            ev.close()

    def test_session_capacity_growth_and_layout_invalidation(self):
        geometry = box_geometry()
        poses = {"a": np.eye(4), "b": np.eye(4)}
        poses["a"][2, 3] = poses["b"][2, 3] = .4
        r = SimpleNamespace(reference_poses=poses, fixed_objects={},
                            geometries={"a": geometry, "b": geometry})
        ev = evaluator()
        engine = BatchedHypothesisEngine(ev, capacity=8)
        try:
            self.assertEqual(engine.mixed_session([r]).session.capacity, 1)
            self.assertEqual(engine.mixed_session([r]*5).session.capacity, 8)
            self.assertEqual(engine.session_builds, 2)
            self.assertEqual(engine.mixed_session([r]*3).session.capacity, 8)
            self.assertEqual(engine.session_builds, 2)
            # Same meshes, different object order: mapping must not be reused.
            reverse = SimpleNamespace(reference_poses=dict(reversed(list(poses.items()))),
                                      fixed_objects={}, geometries=r.geometries)
            self.assertEqual(engine.mixed_session([reverse]).names, ("b", "a"))
            self.assertEqual(engine.session_builds, 3)
            self.assertEqual(len(engine.sessions), 1)
        finally:
            engine.close()
            ev.close()

    def test_collision_only_pairs_pose_updates_and_no_rollout(self):
        geometry = box_geometry()
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[:, 2, 3] = 0.2
        poses[1, 0, 3] = 0.08
        hypothesis = WorldHypothesis(
            dict(zip(("a", "b"), poses)), geometries={"a": geometry, "b": geometry}
        )
        ev = evaluator()
        session = NewtonBatchCollisionEvaluator(ev, hypothesis, ("a", "b"), capacity=2)
        worlds = tensor(np.tile(poses, (2, 1, 1, 1)))
        worlds[1, 1, 0, 3] = 0.2
        before = session.batch.solver.mjw_data.time.numpy().copy()
        with patch.object(
            session.batch.solver,
            "step",
            side_effect=AssertionError("No rollout allowed"),
        ):
            depths, points, normals = session.evaluate(worlds)
            np.testing.assert_allclose(depths[:, 0].cpu(), [0.02, 0], atol=2e-5)
            self.assertGreater(float(normals[0, 0, 0]), 0.99)
            self.assertTrue(torch.isfinite(points).all())
            worlds[:, 1, 0, 3] = 0.3
            depths, _, _ = session.evaluate(worlds)
            np.testing.assert_allclose(depths.cpu(), 0, atol=1e-6)
        np.testing.assert_array_equal(
            session.batch.solver.mjw_data.time.numpy(), before
        )
        self.assertEqual(ev.batch_cache_stats()["topology_builds"], 1)
        ev.close()

    def test_heterogeneous_collision_slots_and_reorder(self):
        small, large = box_geometry(.1), box_geometry(.2)
        # A different collision-part count exercises heterogeneous shape mapping.
        large = replace(large, convex_parts=large.convex_parts * 2)
        worlds = []
        for geometry in (small, large, small):
            poses = {"a": np.eye(4), "b": np.eye(4)}
            poses["a"][2, 3] = poses["b"][2, 3] = .4
            poses["b"][0, 3] = .08
            worlds.append(WorldHypothesis(poses, geometries={"a": geometry, "b": geometry}))
        ev = evaluator()
        try:
            expected=[]
            for h in worlds:
                session=NewtonBatchCollisionEvaluator(ev,h,("a","b"),capacity=1)
                expected.append(session.evaluate(tensor([[h.poses[n] for n in ("a","b")]]))[0].clone())
            expected=torch.cat(expected)
            for order in ([0,1,2], [1,2,0]):
                batch=[worlds[i] for i in order]
                session=NewtonBatchCollisionEvaluator(ev,batch[0],("a","b"),capacity=3,hypotheses=batch)
                poses=tensor([[h.poses[n] for n in ("a","b")] for h in batch])
                actual=session.evaluate(poses)[0].clone()
                torch.testing.assert_close(actual,expected[order],atol=1e-6,rtol=1e-5)
        finally:
            ev.close()

    def test_descriptor_and_fit_batch_matches_independent_requests(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.gpu_matching import evaluate_matching_jobs
        torch.manual_seed(23)
        jobs=[]
        for shift in (0., .1, -.2):
            jobs.append(("match", (torch.rand(13,12,device="cuda")+shift,torch.rand(17,12,device="cuda"))))
        batched=evaluate_matching_jobs(jobs)
        for result, job in zip(batched,jobs):
            torch.testing.assert_close(result,evaluate_matching_jobs([job])[0],atol=1e-6,rtol=1e-5)
        jobs=[("fit",tuple(torch.rand(n,3,3,device="cuda") for _ in range(4))) for n in (2,7,3)]
        for result, job in zip(evaluate_matching_jobs(jobs),jobs):
            torch.testing.assert_close(result,evaluate_matching_jobs([job])[0],atol=1e-6,rtol=1e-5)

    def test_contact_jacobian_both_moving_endpoints(self):
        torch.manual_seed(4)
        b, c, n = 2, 3, 3
        poses = torch.eye(4, device="cuda").repeat(b, n, 1, 1)
        poses[..., :3, :3] = exp_so3(torch.randn(b, n, 3, device="cuda") * 0.2)
        poses[..., :3, 3] = torch.randn(b, n, 3, device="cuda") * 0.1
        cp, pp = [torch.randn(b, c, 3, device="cuda") * 0.1 for _ in range(2)]
        cn, pn = [
            torch.nn.functional.normalize(torch.randn(b, c, 3, device="cuda"), dim=-1)
            for _ in range(2)
        ]
        child = torch.tensor([[0, 1, 2]] * b, device="cuda")
        parent = torch.tensor([[1, 2, 0]] * b, device="cuda")
        weights = torch.ones(b, c, device="cuda")
        config = OptimizerConfig(gap_scale=1, normal_scale=1)
        residual, jac, *_ = contact_system(
            poses, cp, cn, pp, pn, child, parent, weights, config, n
        )
        eps = 1e-3
        for k in range(6 * n):
            plus, minus = poses.clone(), poses.clone()
            obj, axis = divmod(k, 6)
            if axis < 3:
                plus[:, obj, axis, 3] += eps
                minus[:, obj, axis, 3] -= eps
            else:
                delta = torch.zeros(b, 3, device="cuda")
                delta[:, axis - 3] = eps
                plus[:, obj, :3, :3] = exp_so3(delta) @ poses[:, obj, :3, :3]
                minus[:, obj, :3, :3] = exp_so3(-delta) @ poses[:, obj, :3, :3]
            rp = contact_system(
                plus, cp, cn, pp, pn, child, parent, weights, config, n
            )[0]
            rm = contact_system(
                minus, cp, cn, pp, pn, child, parent, weights, config, n
            )[0]
            torch.testing.assert_close(
                jac[..., k], (rp - rm) / (2 * eps), atol=2e-4, rtol=2e-3
            )

    def test_warp_svd_matches_cpu_fit_and_parent_equivariance(self):
        targets, poses, _, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        anchors = [t for t in targets if t.mandatory and t.cluster.child == "child"]
        parents = {
            name: np.eye(4) if obj.pose is None else obj.pose
            for name, obj in fixed.items()
        }
        pool = generate_seeds(anchors, poses["child"], parents, config)
        expected = _multi_contact_pose(anchors, [(0, 0)] * len(anchors), parents)
        np.testing.assert_allclose(pool.poses[0].cpu(), expected, atol=3e-5)
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        a = engine.seed_pool(anchors, poses["child"], parents, config)
        transform = np.eye(4)
        transform[:3, :3] = exp_so3(tensor([0.2, -0.3, 0.1])).cpu()
        transform[:3, 3] = [0.3, -0.2, 0.5]
        other = {name: transform @ p for name, p in parents.items()}
        d = engine.seed_pool(anchors, transform @ poses["child"], other, config)
        torch.testing.assert_close(
            d.poses, tensor(transform)[None] @ a.poses, atol=3e-5, rtol=3e-5
        )
        self.assertEqual(engine.seed_cache_hits, 1)
        engine.evaluator.close()

    def test_simultaneous_refinement_and_feasible_seed_preservation(self):
        targets, poses, collisions, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        config = replace(
            config, max_nfev=40, outer_iterations=2, collision_metric_samples=0
        )
        # Place the complete fixture above ground; tree/child boxes touch at z=.15.
        fixed["tree"] = replace(fixed["tree"], pose=np.eye(4))
        fixed["tree"].pose[2, 3] = 0.1
        for pose in poses.values():
            pose[2, 3] += 0.1
        geometry = box_geometry()
        request = SolveRequest(
            targets,
            poses,
            collisions,
            fixed,
            config,
            {name: geometry for name in (*poses, "tree")},
        )
        perturbed = {name: p.copy() for name, p in poses.items()}
        for i, p in enumerate(perturbed.values()):
            p[2, 3] += 0.004 * (i + 1)
        distant = {name: p.copy() for name, p in poses.items()}
        for pose in distant.values():
            pose[2, 3] += 0.08  # Requires more than the removed 5 cm seed bound.
        records = [
            SeedRecord(
                request, targets, state, tuple([(0, 0)] * len(targets)), 1, 1.0, ()
            )
            for state in (poses, perturbed, distant)
        ]
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        with patch(
            "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._localized_targets",
            side_effect=lambda ts, *_: ts,
        ):
            values = engine.refine(records)
        self.assertTrue(
            all(v.contact_feasible for v in values), [v.gap_errors for v in values]
        )
        self.assertIn("retained", values[0].message)
        for name in poses:
            np.testing.assert_allclose(values[0].poses[name], poses[name], atol=1e-7)
            self.assertLess(abs(values[1].poses[name][2, 3] - 0.2), 0.002)
            self.assertLess(abs(values[2].poses[name][2, 3] - 0.2), 0.002)
        engine.evaluator.close()

    def test_mixed_refinement_matches_separate_geometry_requests(self):
        targets, poses, collisions, fixed, config = fixtures.SimultaneousJointOptimizerTest().fixture()
        config=replace(config,max_nfev=20,outer_iterations=2,collision_metric_samples=0)
        fixed['tree']=replace(fixed['tree'],pose=np.eye(4))
        fixed['tree'].pose[2,3]=.1
        for pose in poses.values():
            pose[2,3]+=.1
        records=[]
        for size in (.1,.08):
            geometry=box_geometry(size)
            request=SolveRequest(targets,poses,collisions,fixed,config,{name:geometry for name in (*poses,'tree')})
            state={name:p.copy() for name,p in poses.items()}
            state['child'][2,3]+=.004
            records.append(SeedRecord(request,targets,state,tuple([(0,0)]*len(targets)),1,1.,()))
        engine=BatchedHypothesisEngine(evaluator(),capacity=4)
        try:
            with patch('sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._localized_targets',side_effect=lambda ts,*_:ts):
                expected=[engine.refine([r])[0] for r in records]
                actual=engine.refine(records[::-1])[::-1]
            for a,b in zip(actual,expected):
                for name in poses:
                    np.testing.assert_allclose(a.poses[name],b.poses[name],rtol=1e-5,atol=1e-6)
                self.assertEqual(a.contact_feasible,b.contact_feasible)
        finally:
            engine.close()
            engine.evaluator.close()

    def test_correspondence_search_matches_cpu_normal_and_relocation_cost(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import (
            PatchSamples,
        )

        targets, poses, _, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        target = targets[0]
        rng = np.random.default_rng(8)

        def samples(count):
            points = rng.normal(size=(count, 3)) * 0.01
            normals = rng.normal(size=(count, 3))
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            return PatchSamples(
                points, normals, np.linalg.norm(points, axis=1), np.arange(count)
            )

        child, parent = samples(17), samples(13)
        target = replace(
            target, child=child, parent=parent, child_global=child, parent_global=parent
        )
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        names = ("child", "tree")
        world = tensor([[poses["child"], fixed["tree"].pose, np.eye(4)]])
        actual = engine.search(target, world, names, config=config).cpu().tolist()[0]
        expected = _select_relocations(
            [target], poses["child"], {"tree": fixed["tree"].pose}, config
        )[0]
        self.assertEqual(tuple(actual), expected)
        engine.close()
        engine.evaluator.close()

    def test_collision_analytic_translation_gradient(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer import collision_system

        geometry = box_geometry()
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[:, 2, 3] = 0.2
        poses[1, 0, 3] = 0.08
        ev = evaluator()
        hypothesis = WorldHypothesis(
            dict(zip(("a", "b"), poses)), geometries={"a": geometry, "b": geometry}
        )
        session = NewtonBatchCollisionEvaluator(ev, hypothesis, ("a", "b"), capacity=2)
        world = tensor([[*poses, np.eye(4)]])
        cfg = OptimizerConfig(collision_weight=1.0, collision_scale=1.0)
        _, jac, _ = collision_system(world, session, 2, cfg)
        for body in range(2):
            for axis in range(3):
                plus, minus = world.clone(), world.clone()
                plus[:, body, axis, 3] += 1e-4
                minus[:, body, axis, 3] -= 1e-4
                rp = collision_system(plus, session, 2, cfg)[0]
                rm = collision_system(minus, session, 2, cfg)[0]
                torch.testing.assert_close(
                    jac[..., body * 6 + axis], (rp - rm) / 2e-4, atol=2e-3, rtol=2e-3
                )
        ev.close()

    def test_optional_modes_shared_pool_and_explicit_gpu_entrypoint(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.joint_optimizer import (
            optimize_joint_pose_hypotheses,
        )

        targets, poses, collisions, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        config = replace(config, backend="warp", max_nfev=8, collision_metric_samples=0)
        for pose in poses.values():
            pose[2, 3] += 0.1
        fixed["tree"].pose[2, 3] += 0.1
        geometry = box_geometry()
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        with self.assertRaisesRegex(ValueError, "requires batch_engine and geometries"):
            optimize_joint_pose_hypotheses(targets, poses, collisions, fixed, config)
        with patch(
            "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._scaled_global_targets",
            side_effect=lambda ts, *_: ts,
        ), patch(
            "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._localized_targets",
            side_effect=lambda ts, *_: ts,
        ):
            values = optimize_joint_pose_hypotheses(
                targets,
                poses,
                collisions,
                fixed,
                config,
                batch_engine=engine,
                geometries={name: geometry for name in (*poses, "tree")},
            )
        self.assertEqual(
            {v.contact_relation_mode for v in values},
            {"parent_only", "parent_plus_intra_node"},
        )
        self.assertTrue(all(v.contact_feasible for v in values))
        self.assertGreater(engine.shared_mode_pools, 0)
        self.assertTrue(
            all(len(set(v.contact_subset)) == len(v.contact_subset) for v in values)
        )
        engine.close()
        engine.evaluator.close()

    def test_incompatible_source_anchors_still_generate_feasible_subsets(self):
        targets, poses, collisions, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        targets = [t for t in targets if t.mandatory and t.cluster.child == "child"]
        # Stretch one parent contact away from the rigid child's original spacing.
        displaced = replace(targets[1].parent, points=targets[1].parent.points + [0, 0, 0.03])
        targets[1] = replace(targets[1], parent=displaced, parent_global=displaced)
        poses["child"][2, 3] += 0.1
        fixed["tree"].pose[2, 3] += 0.1
        config = replace(config, hypothesis_count=12, max_refinement_candidates=12,
                         max_nfev=30, collision_metric_samples=0)
        geometry = box_geometry()
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        request = SolveRequest(targets, {"child": poses["child"]},
                               {"child": collisions["child"]}, fixed, config,
                               {"child": geometry, "tree": geometry})
        try:
            with patch(
                "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._scaled_global_targets",
                side_effect=lambda ts, *_: ts,
            ), patch(
                "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._localized_targets",
                side_effect=lambda ts, *_: ts,
            ):
                values = engine.solve([request])[0]
            full = [v for v in values if len(v.contact_subset) == 2]
            self.assertTrue(full)
            self.assertFalse(any(v.contact_feasible for v in full))
            self.assertTrue(any(v.contact_feasible and v.contact_subset == (0,) for v in values))
            self.assertEqual({v.contact_subset for v in values}, {(0, 1), (0,), (1,)})
            self.assertLessEqual(len(values), config.hypothesis_count)
        finally:
            engine.close()
            engine.evaluator.close()

    def test_single_object_entrypoint_uses_gpu_and_returns_pose_candidates(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import (
            optimize_pose_hypotheses,
            PoseCandidate,
        )

        targets, poses, collisions, fixed, config = (
            fixtures.SimultaneousJointOptimizerTest().fixture()
        )
        targets = [t for t in targets if t.mandatory and t.cluster.child == "child"]
        config = replace(config, backend="warp", max_nfev=8, collision_metric_samples=0)
        poses["child"][2, 3] += 0.1
        fixed["tree"].pose[2, 3] += 0.1
        geometry = box_geometry()
        engine = BatchedHypothesisEngine(evaluator(), capacity=4)
        with self.assertRaisesRegex(ValueError, "requires batch_engine and geometries"):
            optimize_pose_hypotheses(
                targets,
                poses["child"],
                child_collision=collisions["child"],
                fixed_objects=fixed,
                config=config,
            )
        with patch(
            "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._scaled_global_targets",
            side_effect=lambda ts, *_: ts,
        ), patch(
            "sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer._localized_targets",
            side_effect=lambda ts, *_: ts,
        ):
            values = optimize_pose_hypotheses(
                targets,
                poses["child"],
                child_collision=collisions["child"],
                fixed_objects=fixed,
                config=config,
                batch_engine=engine,
                geometries={"child": geometry, "tree": geometry},
            )
        self.assertTrue(values)
        self.assertTrue(
            all(isinstance(v, PoseCandidate) and v.contact_feasible for v in values)
        )
        self.assertTrue(all(v.strategy.startswith("gpu_") for v in values))
        engine.close()
        engine.evaluator.close()

    def test_empty_geometry_result_does_not_abort_other_stage_jobs(self):
        from sim_newton_world.PhysicsDR.PoseTransfer import engine as pipeline
        from types import SimpleNamespace

        calls = []

        def job(label):
            parent = yield [label + ":parent"]
            if label == "empty":
                return []
            children = yield [label + ":child"]
            return parent + children

        def solve(requests):
            calls.append(list(requests))
            return requests

        with patch.object(pipeline, "_build_scene_candidates_iter", side_effect=job):
            output = pipeline._build_scene_candidates_batched(
                [("empty",), ("valid",)], SimpleNamespace(solve=solve)
            )
        self.assertEqual(output, [[], ["valid:parent", "valid:child"]])
        self.assertEqual(calls[-1], ["valid:child"])
        self.assertEqual(
            pipeline._physics_validate(None, [], duration=3, quality_threshold=0.8), []
        )
        from sim_newton_world.PhysicsDR.PoseTransfer.pipeline import _experiment_summary
        summary = _experiment_summary("empty", [], 1, 0, {}, 32, {})
        self.assertEqual(summary["physics_pass_count"], 0)
        self.assertFalse(summary["success_at_k"])
        self.assertIsNone(summary["contact_gap_mean"])

    def test_stage_scheduler_batches_ready_geometries_and_parent_branches(self):
        from sim_newton_world.PhysicsDR.PoseTransfer import engine as pipeline
        from types import SimpleNamespace

        calls = []

        def job(label):
            parent = yield [label + ":parent"]
            children = yield [label + ":child0", label + ":child1"]
            return parent + children

        def solve(requests):
            calls.append(list(requests))
            return ["done:" + request for request in requests]

        with patch.object(pipeline, "_build_scene_candidates_iter", side_effect=job):
            output = pipeline._build_scene_candidates_batched(
                [("A",), ("B",)], SimpleNamespace(solve=solve)
            )
        self.assertEqual(
            calls,
            [
                ["A:parent", "B:parent"],
                ["A:child0", "A:child1", "B:child0", "B:child1"],
            ],
        )
        self.assertEqual(output[1], ["done:B:parent", "done:B:child0", "done:B:child1"])

    def test_cartesian_sampling_handles_large_products(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import _bounded_combinations

        values = _bounded_combinations([range(100)] * 12, 11)
        self.assertEqual(values[0], (0,) * 12)
        self.assertEqual(values[-1], (99,) * 12)
        self.assertEqual(len(set(values)), 11)


if __name__ == "__main__":
    unittest.main()
