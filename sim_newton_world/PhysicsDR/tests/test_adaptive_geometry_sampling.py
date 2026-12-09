"""Dataset-sized sampling and generic stage orchestration, without a GPU."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import numpy as np

from sim_newton_world.PhysicsDR.core import PLANE, StagePlan, WorldHypothesis
from sim_newton_world.PhysicsDR.GeometrySampling.config import GeometryDatasetRuntimeConfig
from sim_newton_world.PhysicsDR.GeometrySampling.models import (
    ArchiveSeed, BranchLineage, PhysicsSnapshot, SceneRecord, StageBranch,
)
from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
from sim_newton_world.PhysicsDR.GeometrySampling.selection import GeometryAwareDeduplicator


def worker(units=(("a",), ("b",)), samples=None, seed_count=3):
    w = object.__new__(GeometryDatasetPipeline)
    w.raw_config = {}
    w.sampling_batch_size = 2
    w.uniform_sampling_ratio = 0.8
    names = tuple(name for unit in units for name in unit)
    stages = tuple(StagePlan(i, unit, (PLANE,) if i == 0 else units[i - 1])
                   for i, unit in enumerate(units))
    w.scene_graph = SimpleNamespace(stages=stages, object_names=names)
    w.final_stage = stages[-1]
    w.runtime = GeometryDatasetRuntimeConfig.from_mapping({"batch": {
        "max_geometries_per_support_epoch": 2, "max_geometries_per_complex_epoch": 1,
        "stage_max_worlds": 4, "final_max_worlds": 2,
    }})
    w.identity_refs = {name: SimpleNamespace(key=f"{name}:identity", sample_id=None)
                       for name in names}
    samples = samples if samples is not None else {name: (1, 2) for name in names}
    w.samples_by_object = {
        name: [SimpleNamespace(key=f"{name}:{i}", sample_id=i) for i in ids]
        for name, ids in samples.items()
    }
    w.references = {ref.key: ref for ref in w.identity_refs.values()}
    w.references.update((ref.key, ref) for refs in w.samples_by_object.values() for ref in refs)
    w.seeds = [ArchiveSeed(i, WorldHypothesis({name: np.eye(4) for name in names}), 1.0)
               for i in range(seed_count)]
    w.rng = np.random.default_rng(42)
    w.geometry_counts = Counter()
    w.attempted_combinations = set()
    w.source_attempts = set()
    w.composite_cursor = 0
    w.combination_count = seed_count * int(np.prod([len(v) for v in samples.values()]))
    w.fallback_combinations = ((seed, dict(zip(w.samples_by_object, refs)))
        for refs in product(*w.samples_by_object.values()) for seed in w.seeds)
    w.exhausted = False
    w.stage_cache = {}
    w.cache_hits = 0
    w.scenes = []
    w.qualified_scenes = []
    w.selection_counts = {"validated": 0, "quality_passed": 0}
    w.deduplicator = GeometryAwareDeduplicator([], distance_threshold=0.05,
        translation_scale=0.02, rotation_scale_deg=15)
    return w


def scene(source, geometry, quality=0.99):
    return SceneRecord(0, WorldHypothesis({"a": np.eye(4)}), geometry,
        BranchLineage(source, 0, geometry, hypothesis_id=f"{source}:{quality}"),
        PhysicsSnapshot(quality, 0, 0, 0, {}, False))


class SamplingTests(unittest.TestCase):
    def test_sampling_size_is_independent_of_solver_capacities(self):
        first, second = worker(), worker()
        first.sampling_batch_size = second.sampling_batch_size = 3
        second.runtime = replace(second.runtime, batch=replace(
            second.runtime.batch,
            max_geometries_per_support_epoch=500,
            max_geometries_per_complex_epoch=10,
        ))
        while not first.exhausted:
            batch = first._sample_batch()
            other = second._sample_batch()
            self.assertEqual(len(batch), 3)
            self.assertEqual(
                [first._combination_key(*item) for item in batch],
                [second._combination_key(*item) for item in other],
            )
        self.assertTrue(second.exhausted)

    def test_inverse_final_frequency_weights_and_cyclic_composites(self):
        w = worker(units=(("a",),))
        w.scenes = [scene(0, {"a": "a:1"}) for _ in range(9)]
        # Counts are the post-selection dataset counts, not qualified candidates.
        w.geometry_counts = Counter(ref for item in w.scenes for ref in item.geometry_keys.values())
        w.rng = Mock()
        w.rng.choice.return_value = 0
        batch = w._sample_batch()
        self.assertEqual([seed.seed_id for seed, _ in batch], [0, 1])
        np.testing.assert_allclose(w.rng.choice.call_args.kwargs["p"],
                                   0.8 / 2 + 0.2 * np.array([1 / 11, 10 / 11]))
        self.assertEqual(w._sample_batch()[0][0].seed_id, 2)

    def test_mixture_endpoints(self):
        for ratio, expected in ((0, [1 / 11, 10 / 11]), (1, [0.5, 0.5])):
            with self.subTest(ratio=ratio):
                w = worker(units=(("a",),))
                w.uniform_sampling_ratio = ratio
                w.geometry_counts['a:1'] = 9
                w.rng = Mock()
                w.rng.choice.return_value = 0
                w._sample_batch()
                np.testing.assert_allclose(w.rng.choice.call_args.kwargs['p'], expected)

    def test_reproducible_unique_batches_and_fallback_exhaustion(self):
        def collect(w):
            output = []
            for _ in range(100):
                batch = w._sample_batch()
                if not batch:
                    return output
                self.assertLessEqual(len(batch), 2)
                output.extend(w._combination_key(*item) for item in batch)
            self.fail("Sampler did not exhaust")
        first, second = worker(), worker()
        self.assertEqual(collect(first), collect(second))
        stuck = worker()
        stuck.rng = Mock()
        stuck.rng.choice.return_value = 0
        result = collect(stuck)
        self.assertEqual(len(result), stuck.combination_count)
        self.assertEqual(len(set(result)), stuck.combination_count)
        self.assertTrue(stuck.exhausted)

    def test_no_randomized_objects_still_enumerates_sources(self):
        w = worker(samples={})
        batches = w._sample_batch() + w._sample_batch()
        self.assertEqual([seed.seed_id for seed, _ in batches], [0, 1, 2])
        self.assertEqual(w._sample_batch(), [])

    def test_incremental_selection_preserves_provenance_and_counts(self):
        w = worker()
        w.qualified_scenes = [scene(1, {"a": "a:1"}, 0.91), scene(2, {"a": "a:1"}, 0.92)]
        first_batch = w._select_scenes()
        self.assertEqual([s.lineage.source_seed_id for s in first_batch], [2])
        w.qualified_scenes = [scene(3, {"a": "a:1"}), scene(4, {"a": "a:2"})]
        second_batch = w._select_scenes()
        self.assertEqual([s.lineage.source_seed_id for s in second_batch], [3, 4])
        self.assertEqual(w.scenes[0].merged_source_ids, (1, 2, 3))
        self.assertEqual(w.scenes[0].lineage.source_seed_id, 3)
        self.assertEqual(w.geometry_counts, {"a:1": 1, "a:2": 1})
        self.assertEqual(w.qualified_scenes, [])


class StageTests(unittest.TestCase):
    def install_stage_runner(self, w, failed_stage=None):
        calls = []
        def run(stage, pairings):
            calls.append((stage.index, list(pairings)))
            for pairing in pairings:
                if stage.index == failed_stage:
                    w.stage_cache[pairing.pairing_id] = None
                    continue
                geometry = {name: ref.key for name, ref in pairing.geometry_refs.items()}
                lineage = BranchLineage(pairing.source_seed.seed_id, stage.index, geometry,
                    parent_branch_id=pairing.parent_branch_id, hypothesis_id=pairing.pairing_id)
                w.stage_cache[pairing.pairing_id] = StageBranch(pairing.pairing_id, stage.index,
                    pairing.source_seed.seed_id, pairing.base_hypothesis.copy(), geometry, lineage)
            return list(pairings) if stage == w.final_stage else []
        w._run_pairings = run
        return calls

    def test_shared_success_and_failure_prefixes(self):
        for fail in (None, 0):
            with self.subTest(fail=fail):
                w = worker(seed_count=1)
                calls = self.install_stage_runner(w, failed_stage=fail)
                a = w.samples_by_object["a"][0]
                combinations = [(w.seeds[0], {"a": a, "b": b}) for b in w.samples_by_object["b"]]
                first = w._generate_through_stages(combinations[:1])
                second = w._generate_through_stages(combinations[1:])
                roots = [p for i, pairs in calls if i == 0 for p in pairs]
                self.assertEqual(len(roots), 1)
                self.assertGreater(w.cache_hits, 0)
                self.assertEqual(len(first) + len(second), 2 if fail is None else 0)
                if fail is not None:
                    self.assertFalse(any(i == 1 for i, _ in calls))

    def test_arbitrary_stages_joint_and_identity_stage(self):
        w = worker(units=(("a",), ("b", "c"), ("d",)),
                   samples={"a": (1,), "b": (1,), "c": (1,)}, seed_count=1)
        calls = self.install_stage_runner(w)
        result = w._generate_through_stages(w._sample_batch())
        self.assertEqual([i for i, pairs in calls], [0, 1, 2])
        final_refs = result[0].geometry_refs
        self.assertEqual({name: ref.key for name, ref in final_refs.items()},
                         {"a": "a:1", "b": "b:1", "c": "c:1", "d": "d:identity"})

    def test_single_stage_reaches_final(self):
        w = worker(units=(("a",),), seed_count=1)
        self.install_stage_runner(w)
        self.assertEqual(len(w._generate_through_stages(w._sample_batch())), 2)

    def test_cache_key_includes_geometry_source_and_parent(self):
        w = worker()
        self.install_stage_runner(w)
        chosen = {name: refs[0] for name, refs in w.samples_by_object.items()}
        stage = w.scene_graph.stages[0]
        first = w._stage_pairing(stage, w.seeds[0], chosen, None)
        changed = dict(chosen, a=w.samples_by_object["a"][1])
        self.assertNotEqual(first.pairing_id, w._stage_pairing(stage, w.seeds[0], changed, None).pairing_id)
        self.assertNotEqual(first.pairing_id, w._stage_pairing(stage, w.seeds[1], chosen, None).pairing_id)
        w._generate_through_stages([(w.seeds[0], chosen)])
        parent = w.stage_cache[first.pairing_id]
        later = w.scene_graph.stages[1]
        key = w._stage_pairing(later, w.seeds[0], chosen, parent).pairing_id
        changed_parent = replace(parent, lineage=replace(parent.lineage, hypothesis_id="another"))
        self.assertNotEqual(key, w._stage_pairing(later, w.seeds[0], chosen, changed_parent).pairing_id)

    @patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline.filter_and_deduplicate_joint", return_value=[None])
    def test_real_stage_runner_chunks_by_solver_not_object_count(self, _filter):
        for unit, support, sizes in ((("a",), True, [2, 1]),
                                     (("a",), False, [1, 1, 1]),
                                     (("a", "b"), False, [1, 1, 1])):
            w = worker(units=(unit,))
            w.optimizer_config = SimpleNamespace(hypothesis_count=2)
            w.epoch_metrics = []
            w.sampler = SimpleNamespace(evaluator=SimpleNamespace(batch_cache_stats=lambda: {}))
            w._stats_delta = lambda before, after: {}
            w.engine = SimpleNamespace(generate_stage=lambda requests, **kwargs: [[] for _ in requests])
            w._prepare_pairing = lambda p: (SimpleNamespace(config=w.optimizer_config), {})
            w._generated_pairing = lambda p, c, r: SimpleNamespace(pairing=p, hypotheses=[], lineages=[])
            w._visualization_meshes = lambda refs: {}
            w.visualization = SimpleNamespace(record=lambda **kw: None)
            w._flush_rollouts = lambda: None
            w._bootstrap_epoch = lambda generated: generated
            w._refine_contexts = lambda contexts: ([], [])
            stage = w.final_stage
            chosen = {name: refs[0] for name, refs in w.samples_by_object.items()}
            pairings = [w._stage_pairing(stage, seed, chosen, None) for seed in w.seeds]
            with patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline.uses_support_shortcut", return_value=support):
                w._run_pairings(stage, pairings)
            self.assertEqual([r["pairing_count"] for r in w.epoch_metrics], sizes)
            self.assertTrue(all(r["world_limit"] == 4 for r in w.epoch_metrics))


class StageRequestTests(unittest.TestCase):
    def test_support_detection_checks_contacts_and_fixed_objects(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer import uses_support_shortcut

        config = SimpleNamespace(planar_coplanarity_tolerance=0.005,
                                 planar_normal_tolerance_deg=15)
        request = SimpleNamespace(reference_poses={"a": np.eye(4)},
            fixed_objects={PLANE: None}, targets=[], config=config)
        with patch("sim_newton_world.PhysicsDR.PoseTransfer.contacts.detect_planar_support",
                   return_value=object()) as detect:
            self.assertTrue(uses_support_shortcut(request))
            detect.return_value = None
            self.assertFalse(uses_support_shortcut(request))
            detect.return_value = object()
            request.fixed_objects["other"] = None
            self.assertFalse(uses_support_shortcut(request))
            request.fixed_objects = {PLANE: None}
            request.reference_poses["b"] = np.eye(4)
            self.assertFalse(uses_support_shortcut(request))

    def test_failed_support_requests_use_bounded_complex_batches(self):
        from contextlib import nullcontext
        from sim_newton_world.PhysicsDR.PoseTransfer.gpu_optimizer import BatchedHypothesisEngine

        requests = [SimpleNamespace(reference_poses={"a": np.eye(4)}, config=None,
                                    mode_diagnostics=[]) for _ in range(7)]
        engine = object.__new__(BatchedHypothesisEngine)
        engine.profiler = SimpleNamespace(section=lambda _: nullcontext())
        engine.request_layout = lambda _: SimpleNamespace(names=("a",), pairs=())
        engine._planar_support_iter = lambda request: ("support", request)
        engine._generate_iter = lambda request: ("complex", request)
        complex_batches = []
        success = object()
        def drive(jobs):
            if jobs[0][0] == "support":
                return [success, success] + [None] * 5
            complex_batches.append([request for _, request in jobs])
            return [[] for _ in jobs]
        engine._drive_generators = drive
        engine.capacity = 256
        result = engine.solve(requests, max_complex_requests=2)
        self.assertEqual([len(batch) for batch in complex_batches], [2, 2, 1])
        self.assertEqual([id(r) for batch in complex_batches for r in batch],
                         [id(r) for r in requests[2:]])
        self.assertEqual(result, [[success], [success], [], [], [], [], []])

    def test_empty_and_multiple_conditions_use_valid_reference_frames(self):
        from sim_newton_world.PhysicsDR.PoseTransfer.engine import PoseTransferEngine
        from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import OptimizerConfig

        poses = {name: np.eye(4) for name in ("a", "support")}
        base = WorldHypothesis({name: pose.copy() for name, pose in poses.items()})
        base.poses["support"][0, 3] = 2.0
        loaded = {name: SimpleNamespace(topology_mesh=None, asset=SimpleNamespace(
            geometry=SimpleNamespace(signature=name))) for name in poses}
        engine = SimpleNamespace(config=OptimizerConfig(), parent_hypothesis_count=1,
            source_meshes={}, collision_cache={name: object() for name in poses})
        source = SimpleNamespace(source_poses=poses, pair=lambda *args: [object()])
        with patch("sim_newton_world.PhysicsDR.PoseTransfer.engine.build_contact_targets", return_value=[]):
            for conditions, expected_x in (((), 0.0), ((PLANE,), 0.0), ((PLANE, "support"), 2.0)):
                with self.subTest(conditions=conditions):
                    request, references = PoseTransferEngine.stage_request(
                        engine, StagePlan(0, ("a",), conditions), source, base, loaded)
                    self.assertEqual(references["a"][0, 3], expected_x)
                    self.assertEqual(request.config.hypothesis_count, engine.config.hypothesis_count)


class RunTests(unittest.TestCase):
    def run_worker(self, target, test_mode=False, outcome="distinct"):
        w = worker(units=(("a",),), samples={"a": tuple(range(5))}, seed_count=1)
        w.test_mode = test_mode
        w.target_num_scenes = None if test_mode else target
        w.output = Path("unused")
        w.visualization = SimpleNamespace(close=Mock())
        w.engine = SimpleNamespace(timings=defaultdict(float), close=Mock())
        w.sampler = SimpleNamespace(evaluator=SimpleNamespace(close=Mock()))
        w._flush_rollouts = lambda: None
        w._export = Mock()
        def generate(batch):
            if outcome == "failure":
                return []
            return [scene(seed.seed_id, {"a": "same" if outcome == "duplicate" else refs["a"].key})
                    for seed, refs in batch]
        w._generate_through_stages = generate
        w._validate_final_candidates = lambda scenes: w.qualified_scenes.extend(scenes)
        w.run()
        w._export.assert_called_once()
        w.engine.close.assert_called_once()
        return w

    def test_target_and_last_batch_overshoot(self):
        w = self.run_worker(1)
        self.assertEqual(len(w.scenes), 2)
        self.assertEqual(len(w.attempted_combinations), 2)
        self.assertEqual(w.stop_reason, "target_reached")

    def test_exhaustion_failures_duplicates_and_unreachable_target(self):
        for outcome, expected in (("distinct", 5), ("failure", 0), ("duplicate", 1)):
            w = self.run_worker(10, outcome=outcome)
            self.assertEqual(len(w.scenes), expected)
            self.assertEqual(len(w.attempted_combinations), 5)
            self.assertEqual(w.stop_reason, "combinations_exhausted")

    def test_test_mode_ignores_target(self):
        w = self.run_worker(1, test_mode=True)
        self.assertEqual(len(w.scenes), 5)
        self.assertEqual(w.stop_reason, "combinations_exhausted")


if __name__ == "__main__":
    unittest.main()
