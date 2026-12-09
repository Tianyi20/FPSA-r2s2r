"""Quality/diversity and stage-wise DGE contracts independent of dataset assets."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from sim_newton_world.PhysicsDR.core import HypothesisCodec, WorldHypothesis
from sim_newton_world.PhysicsDR.GeometrySampling.models import (
    BranchLineage,
    SceneRecord,
    PhysicsSnapshot,
)
from sim_newton_world.PhysicsDR.GeometrySampling.selection import (
    GeometryAwareDeduplicator,
    passes_quality,
)
from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import (
    GeometryDatasetPipeline,
    RefinementContext,
    EvaluatedCandidate,
)
from sim_newton_world.PhysicsDR.GeometrySampling.config import (
    CoverageConfig,
    GeometryDatasetRuntimeConfig,
)
from sim_newton_world.PhysicsDR.GeometrySampling.feedback import PositiveSeedPool


def snapshot(q):
    return PhysicsSnapshot(q, 0, 0, 0, {"a->b": True}, False)


class SelectionTests(unittest.TestCase):
    def test_group_budget_configuration(self):
        self.assertEqual(CoverageConfig.from_mapping({}).max_scenes_per_geometry, 5)
        self.assertEqual(CoverageConfig.from_mapping({}).dedup_distance_threshold, 0.5)
        for value in (0, -1, True, 1.5, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'positive integer'):
                CoverageConfig.from_mapping({'max_scenes_per_geometry': value})

    def scene(self, source, quality, offset=0, geometry="sample1"):
        h = WorldHypothesis({"a": np.eye(4), "b": np.eye(4)})
        h.poses["b"][0, 3] = offset
        return SceneRecord(
            0,
            h,
            {"a": geometry, "b": "fixed"},
            BranchLineage(source, 1, {}, hypothesis_id=str(source)),
            snapshot(quality),
        )

    def selector(self, **overrides):
        settings = dict(distance_threshold=0.05, translation_scale=0.02, rotation_scale_deg=15)
        settings.update(overrides)
        return GeometryAwareDeduplicator([("a", "b")], **settings)

    def test_quality_boundary_and_constraints(self):
        for q in (0.9, float("nan"), float("inf"), 0):
            self.assertFalse(passes_quality(snapshot(q), 0.9))
        self.assertTrue(passes_quality(snapshot(0.900001), 0.9))
        self.assertFalse(
            passes_quality(
                replace(snapshot(0.99), forbidden_contact_detected=True), 0.9
            )
        )
        self.assertFalse(
            passes_quality(
                replace(snapshot(0.99), required_contacts={"a->b": False}), 0.9
            )
        )

    def test_global_high_score_replaces_and_merges_source_ids(self):
        scenes = [
            self.scene(192, 0.91),
            self.scene(2510, 0.99),
            self.scene(5, 0.95, 0.1),
            self.scene(8, 0.92, geometry="sample2"),
        ]
        a = self.selector().select(scenes)
        b = self.selector().select(scenes[::-1])
        self.assertEqual([x.to_dict() for x in a], [x.to_dict() for x in b])
        self.assertEqual(len(a), 3)
        self.assertEqual([scene.scene_id for scene in a], list(range(len(a))))
        self.assertEqual(a[0].lineage.source_seed_id, 2510)
        self.assertEqual(a[0].merged_source_ids, (192, 2510))
        self.assertEqual(self.selector().select([]), [])

    def test_global_rigid_transform_invariance_and_count_limit(self):
        first = self.scene(1, 0.99)
        other = self.scene(2, 0.98)
        transform = np.eye(4)
        transform[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        transform[:3, 3] = [3, 2, 1]
        other.hypothesis.poses = {
            k: transform @ p for k, p in other.hypothesis.poses.items()
        }
        self.assertEqual(len(self.selector().select([first, other])), 1)
        self.assertEqual(
            len(
                self.selector().select(
                    [self.scene(i, 0.99, i * 0.1) for i in range(50)]
                )
            ),
            5,
        )

    def test_fps_prefers_distant_pose_and_matches_shared_core(self):
        from sim_newton_world.PhysicsDR.archive_compression import (
            _farthest_point_sample, _relative_poses,
        )
        from sim_newton_world.PhysicsDR.GeometrySampling.selection import stable_scene_id
        candidates = [self.scene(1, 1.0), self.scene(2, 0.99, 0.001),
                      self.scene(3, 0.98, 0.002), self.scene(4, 0.91, 0.1)]
        selector = self.selector(max_scenes_per_geometry=2, distance_threshold=0.01)
        selected = selector.select(candidates)
        self.assertEqual([s.lineage.source_seed_id for s in selected], [1, 4])
        ordered = sorted(candidates, key=stable_scene_id)
        t, r = _relative_poses([s.hypothesis.poses for s in ordered], selector.edges)
        fps = _farthest_point_sample(t, r, np.array([s.validation.quality for s in ordered]),
                                    np.arange(len(ordered)), selector.config)
        self.assertEqual([s.lineage.source_seed_id for s in selected],
                         [ordered[i].lineage.source_seed_id for i in fps.selected_indices])
        report = selector.group_reports[0]
        self.assertEqual((report['input_count'], report['selected_count']), (4, 2))
        self.assertAlmostEqual(report['coverage_radius'], 0.1)
        self.assertEqual(report['termination_reason'], 'budget')

    def test_threshold_is_coverage_radius_including_boundary(self):
        selector = self.selector(distance_threshold=0.5)
        selected = selector.select([self.scene(1, 0.99), self.scene(2, 0.98, 0.01)])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].merged_source_ids, (1, 2))
        self.assertAlmostEqual(selector.group_reports[0]['coverage_radius'], 0.5)
        self.assertEqual(selector.group_reports[0]['termination_reason'], 'distance_threshold')

    def test_nearest_representative_and_incremental_provenance(self):
        selector = self.selector(max_scenes_per_geometry=2)
        first = selector.select([self.scene(1, 0.99), self.scene(2, 0.98, 0.1),
            replace(self.scene(3, 0.97, 0.09), merged_source_ids=(10, 11))])
        self.assertEqual(first[0].merged_source_ids, (1,))
        self.assertEqual(first[1].merged_source_ids, (2, 3, 10, 11))
        second = selector.select(first + [self.scene(4, 1.0, 0.12)])
        self.assertEqual(second[0].merged_source_ids, (2, 3, 4, 10, 11))
        self.assertEqual(second[1].merged_source_ids, (1,))
        self.assertEqual(selector.group_reports[0]['input_count'], 3)
        self.assertAlmostEqual(selector.group_reports[0]['coverage_radius'], 1.0)

    def test_group_caps_and_repeated_source_ids_are_deterministic(self):
        candidates = [self.scene(7, 0.99, i * 0.1, geometry=geometry)
                      for geometry in ('sample1', 'sample2') for i in range(12)]
        selector = self.selector()
        selected = selector.select(candidates)
        self.assertEqual(len(selected), 10)
        self.assertTrue(all(g['selected_count'] == 5 for g in selector.group_reports))
        rng = np.random.default_rng(42)
        for _ in range(4):
            rng.shuffle(candidates)
            self.assertEqual([s.to_dict() for s in selector.select(candidates)],
                             [s.to_dict() for s in selected])

    def test_empty_identical_and_no_edges(self):
        selector = self.selector()
        self.assertEqual(len(selector.select([self.scene(1, 0.99), self.scene(2, 0.98)])), 1)
        self.assertEqual(selector.group_reports[0]['coverage_radius'], 0)
        self.assertEqual(selector.select([]), [])
        self.assertEqual(selector.group_reports, [])
        self.assertEqual(selector.select([self.scene(1, float('nan'))]), [])
        selector = GeometryAwareDeduplicator([], distance_threshold=0.5,
            translation_scale=0.02, rotation_scale_deg=15)
        selected = selector.select([self.scene(1, 0.99), self.scene(2, 0.98, 0.1)])
        self.assertEqual(selected[0].merged_source_ids, (1, 2))
        self.assertEqual(selector.group_reports[0]['termination_reason'], 'no_relative_pose_edges')


class DGETests(unittest.TestCase):
    def test_bootstrap_and_rounds_use_latest_settled_poses_beyond_old_bounds(self):
        worker = object.__new__(GeometryDatasetPipeline)
        worker.runtime = GeometryDatasetRuntimeConfig.from_mapping({
            "dge": {"max_rounds": 3, "proposals_per_round": 4},
            "visualization": {"enabled": False, "every_dge_round": False},
        })
        stage = SimpleNamespace(index=1, name="child", unit=("a",))
        worker.final_stage, worker.failures = stage, []
        worker._stage_runtime = lambda _: (("a",), (), (), ())
        codec = HypothesisCodec(stage, {"a": SimpleNamespace(nominal_pose=np.eye(4))})
        initial = codec.decode(np.zeros(6))
        lineage = BranchLineage(192, 1, {"a": "identity"})
        pairing = SimpleNamespace(stage=stage, pairing_id="test", parent_branch_id="parent",
            geometry_refs={"a": SimpleNamespace(key="identity")},
            source_seed=SimpleNamespace(seed_id=192))
        generated = SimpleNamespace(pairing=pairing, codec=codec,
                                   hypotheses=[initial], lineages=[lineage])
        calls = []
        def evaluate(hypotheses, **kwargs):
            calls.append([codec.encode(h) for h in hypotheses])
            # Bootstrap moves 20 cm; next round moves further, then all fail.
            position = [0.2, 0.3, 0.4, 0.5][len(calls)-1]
            quality = [0.7, 0.5, 0.0, 0.6][len(calls)-1]
            settled = codec.decode(np.array([position, 0, 0, 1.5, 0, 0]))
            return SimpleNamespace(qualities=[quality]*len(hypotheses),
                settled_poses=[settled.poses]*len(hypotheses))
        worker.batch_scheduler = SimpleNamespace(evaluate=evaluate)
        with patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline._physics_snapshot",
                   side_effect=lambda ev,i,pairs: snapshot(ev.qualities[i])):
            contexts = worker._bootstrap_epoch([generated])
            np.testing.assert_allclose(contexts[0].pool.solutions[0], [0.2,0,0,1.5,0,0])
            worker._refine_contexts(contexts)
        for round_index, expected_x in enumerate([0.2, 0.3, 0.3], start=1):
            # Direct replays are the latest settled pose, including after a failed round.
            np.testing.assert_allclose(calls[round_index][:2],
                                       [[expected_x,0,0,1.5,0,0]]*2)
            mutated = np.asarray(calls[round_index][2:])
            self.assertTrue(np.all(np.abs(mutated[:,0]-expected_x) < 0.005))
        np.testing.assert_allclose(contexts[0].pool.solutions[0], [0.5,0,0,1.5,0,0])
        self.assertEqual(contexts[0].best_snapshot.quality, 0.7)
        np.testing.assert_array_equal(contexts[0].best_hypothesis.poses["a"], np.eye(4))

    def test_active_contexts_mix_without_replaying_finished_slots(self):
        worker = object.__new__(GeometryDatasetPipeline)
        worker.runtime = GeometryDatasetRuntimeConfig.from_mapping(
            {
                "dge": {"min_rounds": 1, "max_rounds": 3, "patience": 1,
                        "proposals_per_round": 4},
                "visualization": {"enabled": False, "every_dge_round": False},
            }
        )
        stage = SimpleNamespace(index=1, name="child", unit=("a",))
        worker.final_stage = stage
        worker.failures = []
        worker._stage_runtime = lambda _: (("a",), (), (), ())
        calls = []

        def evaluate(hypotheses, **kwargs):
            calls.append(len(hypotheses))
            # High quality alone does not stop refinement. The first context
            # stops after stagnating; the second improves until the round limit.
            qualities = [
                [0.95] * 4 + [0.5] * 4,
                [0.95] * 4 + [0.6] * 4,
                [0.7] * 4,
            ][len(calls) - 1]
            return SimpleNamespace(
                qualities=qualities, settled_poses=[h.poses for h in hypotheses]
            )

        worker.batch_scheduler = SimpleNamespace(evaluate=evaluate)
        contexts = []
        for source in (192, 2510):
            h = WorldHypothesis({"a": np.eye(4)})
            pool = PositiveSeedPool(6, max_size=8)
            pool.update(np.zeros((1, 6)), np.array([0.4]))
            lineage = BranchLineage(source, 1, {"a": str(source)})
            codec = SimpleNamespace(
                solution_dim=6,
                plan=stage,
                decode=lambda s: WorldHypothesis({"a": np.eye(4)}),
                encode=lambda h: np.zeros(6),
            )
            pairing = SimpleNamespace(
                stage=stage,
                pairing_id=str(source),
                geometry_refs={"a": SimpleNamespace(key=str(source))},
                source_seed=SimpleNamespace(seed_id=source),
                parent_branch_id="parent",
            )
            contexts.append(
                RefinementContext(
                    SimpleNamespace(pairing=pairing, codec=codec),
                    pool,
                    h,
                    snapshot(0.4),
                    lineage,
                    [EvaluatedCandidate(h, np.zeros(6), snapshot(0.4), lineage)],
                    snapshot(0.4),
                    0.4,
                )
            )
        with patch(
            "sim_newton_world.PhysicsDR.GeometrySampling.pipeline._physics_snapshot",
            side_effect=lambda ev, i, pairs: snapshot(ev.qualities[i]),
        ):
            branches, final = worker._refine_contexts(contexts)
        self.assertEqual(calls, [8, 8, 4])
        self.assertEqual([b.dge_rounds for b in branches], [2, 3])
        self.assertEqual(len(final), 22)
        ids = [c.lineage.hypothesis_id for c in final if c.lineage.dge_round]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(
            all(
                c.lineage.generation_method == "dge"
                for c in final
                if c.lineage.dge_round
            )
        )


class AdaptiveAdmissionTests(unittest.TestCase):
    @patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline.filter_and_deduplicate_joint", return_value=[None])
    def test_every_dispatched_positive_context_reaches_dge(self, _filter):
        from unittest.mock import Mock
        w = object.__new__(GeometryDatasetPipeline)
        stage = SimpleNamespace(index=1, name="stage", unit=("a",))
        w.runtime = GeometryDatasetRuntimeConfig.from_mapping({})
        w.optimizer_config = SimpleNamespace(hypothesis_count=2)
        w.stage_cache = {}
        w.epoch_metrics = []
        w.sampler = SimpleNamespace(evaluator=SimpleNamespace(
            batch_cache_stats=lambda: {"live_entries": 0}))
        w.engine = SimpleNamespace(generate_stage=lambda requests, **kwargs: [[] for _ in requests])
        w.visualization = SimpleNamespace(record=lambda **kw: None,
            has_pending_rollouts=False, flush_rollouts=lambda: None)
        w._visualization_meshes = lambda refs: {}
        pairs = [SimpleNamespace(pairing_id=str(i), geometry_group_key=str(i),
            geometry_refs={}, source_seed=SimpleNamespace(seed_id=i)) for i in (192, 2510)]
        w._prepare_pairing = lambda p: (SimpleNamespace(reference_poses={}, fixed_objects={}, config=w.optimizer_config), {})
        w._generated_pairing = lambda p,c,r: SimpleNamespace(pairing=p, hypotheses=[], lineages=[])
        contexts = [SimpleNamespace(generated=SimpleNamespace(pairing=p)) for p in pairs]
        w._bootstrap_epoch = lambda generated: contexts
        w._refine_contexts = Mock(return_value=([], []))
        w._run_pairings(stage, pairs)
        w._refine_contexts.assert_called_once_with(contexts)
        self.assertEqual(w.stage_cache, {"192": None, "2510": None})


class RuntimeReuseTests(unittest.TestCase):
    def test_source_cache_keys_are_per_source_and_include_inputs(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.contact_cache import (
            SourceContactCache,
            SourceContactEntry,
        )
        from sim_newton_world.PhysicsDR.PoseTransfer.config import ContactConfig
        from sim_newton_world.PhysicsDR.core import ShapeConfig, SolverConfig

        evaluator = SimpleNamespace(
            solver_config=SolverConfig(), shape_config=ShapeConfig()
        )
        assets = {"a": SimpleNamespace(geometry_signature="geometry-a")}
        seeds = [
            SimpleNamespace(seed_id=i, hypothesis=WorldHypothesis({"a": np.eye(4)}))
            for i in (192, 2510)
        ]
        cache = {}
        calls = []

        def build(**kw):
            calls.append([s.seed_id for s in kw["seeds"]])
            return SourceContactCache(
                {
                    s.seed_id: SourceContactEntry(s.seed_id, s.hypothesis.poses, {})
                    for s in kw["seeds"]
                }
            )

        def prepare(subset, config=ContactConfig()):
            return SourceContactCache.prepare(
                evaluator=evaluator,
                seeds=subset,
                assets=assets,
                object_names=("a",),
                required_pairs=(),
                config=config,
                cache=cache,
            )

        with patch.object(SourceContactCache, "build", side_effect=build):
            first = prepare(seeds[:1])
            both = prepare(seeds)
            self.assertIs(first[192], both[192])
            self.assertEqual(calls, [[192], [2510]])
            seeds[0].hypothesis.poses["a"][0, 3] = 0.1
            prepare(seeds[:1])
            prepare(seeds[:1], replace(ContactConfig(), cluster_radius=0.02))
            assets["a"].geometry_signature = "geometry-b"
            prepare(seeds[:1])
        self.assertEqual(calls, [[192], [2510], [192], [192], [192]])

    def test_fixed_batches_restore_order_without_padding_candidates(self):
        from dataclasses import fields
        from sim_newton_world.PhysicsDR.simulation import BatchEvaluation
        from sim_newton_world.PhysicsDR.batch_scheduler import SimulationBatchScheduler

        seen = []

        def evaluate(hypotheses, objects, **kwargs):
            ids = np.array([h.index for h in hypotheses])
            seen.append(ids.tolist())
            return BatchEvaluation(
                **{
                    f.name: tuple({"a": np.eye(4) * i} for i in ids)
                    if f.name == "settled_poses"
                    else ids.copy()
                    for f in fields(BatchEvaluation)
                }
            )

        ev = SimpleNamespace(
            device=SimpleNamespace(ordinal=0),
            geometry_signature=lambda h, n: h.geometry,
            evaluate=evaluate,
        )
        scheduler = SimulationBatchScheduler(ev)
        event = SimpleNamespace(
            record=lambda: None, synchronize=lambda: None, elapsed_time=lambda e: 1.0
        )
        hypotheses = [SimpleNamespace(index=i, geometry=i // 3) for i in range(7)]
        with (
            patch("torch.cuda.Event", return_value=event),
            patch("torch.cuda.mem_get_info", return_value=(100, 200)),
        ):
            result = scheduler.evaluate(hypotheses, ("a",), max_worlds=3)
        np.testing.assert_array_equal(result.qualities, np.arange(7))
        self.assertEqual([len(x) for x in seen], [3, 3, 1])
        self.assertGreater(scheduler.records[0]["geometry_count"], 1)
        self.assertEqual(sum(r["valid_worlds"] for r in scheduler.records), 7)
        self.assertEqual(sum(r["padding"] for r in scheduler.records), 0)


if __name__ == "__main__":
    unittest.main()
