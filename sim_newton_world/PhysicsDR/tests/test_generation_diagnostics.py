"""Expose rejected generation candidates without admitting them to physics."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from sim_newton_world.PhysicsDR.GeometrySampling.config import GeometryDatasetRuntimeConfig
from sim_newton_world.PhysicsDR.PoseTransfer.engine import PoseTransferEngine
from sim_newton_world.PhysicsDR.PoseTransfer.joint_optimizer import generation_diagnostics
from sim_newton_world.PhysicsDR.PoseTransfer.optimizer import OptimizerConfig
from sim_newton_world.PhysicsDR.tests.test_adaptive_geometry_sampling import worker


class GenerationDiagnosticsTests(unittest.TestCase):
    def candidate(self, **kwargs):
        return SimpleNamespace(**(dict(success=True, gap_errors=(0.0,),
            normal_errors_deg=(0.0,), max_penetration=0.0) | kwargs))

    def test_rejections_overlap_and_empty_generation_is_distinct(self):
        config = OptimizerConfig()
        result = generation_diagnostics([
            self.candidate(gap_errors=(0.01,), max_penetration=0.004),
            self.candidate(normal_errors_deg=(25.0,), max_penetration=0.003),
            self.candidate(success=False, max_penetration=float('nan')),
        ], config)
        self.assertEqual(result, dict(raw_count=3, solver_failed=1, gap_rejected=1,
            normal_rejected=1, collision_rejected=3, min_penetration_mm=3.0))
        empty = generation_diagnostics([], config)
        self.assertEqual(empty['raw_count'], 0)
        self.assertIsNone(empty['min_penetration_mm'])

    def test_engine_preserves_rejected_candidates_for_caller_diagnostics(self):
        engine = object.__new__(PoseTransferEngine)
        raw = [[self.candidate(max_penetration=0.004)]]
        engine.gpu = SimpleNamespace(solve=Mock(return_value=raw))
        engine.timings = Counter()
        requests = [SimpleNamespace(config=OptimizerConfig())]
        self.assertIs(engine.generate_stage(requests, max_complex_requests=10), raw)
        engine.gpu.solve.assert_called_once_with(requests, max_complex_requests=10)

    def make_worker(self, raw, *, visualize=True):
        w = worker(units=(("a",),), seed_count=1)
        w.runtime = GeometryDatasetRuntimeConfig.from_mapping({"visualization": {
            "enabled": visualize, "hypotheses": True, "transferred_anchors": False,
        }})
        w.epoch_metrics = []
        w.failures = []
        w.sampler = SimpleNamespace(evaluator=SimpleNamespace(batch_cache_stats=lambda: {}))
        w._stats_delta = lambda before, after: {}
        w.engine = SimpleNamespace(generate_stage=Mock(return_value=[raw]))
        w._prepare_pairing = lambda p: (SimpleNamespace(config=OptimizerConfig()), {})
        w._generated_pairing = Mock(return_value=SimpleNamespace(hypotheses=["pose"], lineages=[]))
        w._visualization_meshes = lambda refs: {}
        w.visualization = SimpleNamespace(record=Mock())
        w._flush_rollouts = lambda: None
        w._bootstrap_epoch = Mock(return_value=[])
        w._refine_contexts = Mock(return_value=([], []))
        refs = {name: values[0] for name, values in w.samples_by_object.items()}
        pairing = w._stage_pairing(w.final_stage, w.seeds[0], refs, None)
        return w, pairing

    def run_pairing(self, w, pairing):
        with patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline.uses_support_shortcut", return_value=False):
            w._run_pairings(w.final_stage, [pairing])

    def test_all_rejected_are_visualized_but_never_bootstrapped(self):
        raw = [self.candidate(max_penetration=0.004), self.candidate(max_penetration=0.003)]
        w, pairing = self.make_worker(raw)
        self.run_pairing(w, pairing)
        w._bootstrap_epoch.assert_called_once_with([])
        self.assertEqual(w._generated_pairing.call_args.args[1], raw[::-1])
        self.assertEqual(w.visualization.record.call_args.kwargs['phase'], 'optimizer_rejected')
        self.assertIsNone(w.stage_cache[pairing.pairing_id])
        self.assertIn('"collision_rejected": 2', w.failures[0].detail)
        self.assertEqual(w.epoch_metrics[0]['raw_hypothesis_count'], 2)
        self.assertEqual(w.epoch_metrics[0]['admitted_hypothesis_count'], 0)

    def test_empty_generation_and_disabled_visualization(self):
        for raw in ([], [self.candidate(max_penetration=0.003)]):
            w, pairing = self.make_worker(raw, visualize=False)
            self.run_pairing(w, pairing)
            w._generated_pairing.assert_not_called()
            w.visualization.record.assert_not_called()
            w._bootstrap_epoch.assert_called_once_with([])
            if not raw:
                self.assertIn('No raw hypotheses generated', w.failures[0].detail)

    def test_only_filtered_candidates_reach_bootstrap(self):
        good = self.candidate()
        raw = [good, self.candidate(max_penetration=0.003)]
        w, pairing = self.make_worker(raw)
        with patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline.filter_and_deduplicate_joint", return_value=[good]) as admit:
            self.run_pairing(w, pairing)
        self.assertEqual(admit.call_args.args[0], raw)
        self.assertEqual(w._generated_pairing.call_args.args[1], [good])
        w._bootstrap_epoch.assert_called_once_with([w._generated_pairing.return_value])
        self.assertEqual(w.failures, [])
        self.assertEqual(w.visualization.record.call_args.kwargs['phase'], 'optimizer')
        self.assertEqual(w.epoch_metrics[0]['admitted_hypothesis_count'], 1)


if __name__ == '__main__':
    unittest.main()
