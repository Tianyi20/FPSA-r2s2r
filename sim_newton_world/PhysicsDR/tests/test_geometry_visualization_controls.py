"""Visualization switches must not change sampling or physics evaluation."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sim_newton_world.PhysicsDR.core import StagePlan, WorldHypothesis
from sim_newton_world.PhysicsDR.GeometrySampling.config import (
    DatasetVisualizationConfig, GeometryDatasetRuntimeConfig,
)
from sim_newton_world.PhysicsDR.GeometrySampling.models import PhysicsSnapshot
from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
from sim_newton_world.PhysicsDR.GeometrySampling.visualization import GeometryVisualizationManager


class GeometryVisualizationControlsTest(unittest.TestCase):
    def test_bootstrap_uses_dge_round_zero_and_switch(self):
        for enabled in (False, True):
            with self.subTest(every_dge_round=enabled):
                worker = object.__new__(GeometryDatasetPipeline)
                worker.runtime = GeometryDatasetRuntimeConfig.from_mapping({
                    "visualization": {"enabled": True, "every_dge_round": enabled}})
                stage = StagePlan(0, ("a",), ("Plane",))
                pairing = SimpleNamespace(stage=stage, pairing_id="p", geometry_refs={},
                    source_seed=SimpleNamespace(seed_id=1), parent_branch_id=None)
                item = SimpleNamespace(pairing=pairing,
                    hypotheses=[WorldHypothesis({"a": np.eye(4)})], lineages=[None])
                worker.batch_scheduler = SimpleNamespace(evaluate=Mock(return_value=object()))
                worker._stage_runtime = lambda _: (("a",), (), (), ())
                worker._visualization_meshes = Mock(return_value={})
                worker.visualization = SimpleNamespace(record=Mock())
                worker._physics_failure_reason = lambda _: "zero"
                worker.failures = []
                snapshot = PhysicsSnapshot(0, 0, 0, 0, {}, False)
                with patch("sim_newton_world.PhysicsDR.GeometrySampling.pipeline._physics_snapshot",
                           return_value=snapshot):
                    self.assertEqual(worker._bootstrap_epoch([item]), [])
                worker.batch_scheduler.evaluate.assert_called_once()
                self.assertEqual(worker.batch_scheduler.evaluate.call_args.kwargs["phase"], "bootstrap")
                if enabled:
                    record = worker.visualization.record.call_args.kwargs
                    self.assertEqual(record["phase"], "dge")
                    self.assertEqual(record["iteration"], 0)
                    self.assertTrue(record["queue_rollout"])
                else:
                    worker.visualization.record.assert_not_called()
                    worker._visualization_meshes.assert_not_called()

    def test_round_zero_and_later_round_share_directory_final_is_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = GeometryVisualizationManager(None, DatasetVisualizationConfig(
                enabled=True, hypotheses=False), directory)
            def record(phase, iteration):
                event_id = manager.record(stage_name="stage", phase=phase, group_id="p",
                    iteration=iteration, hypotheses=[WorldHypothesis({"a": np.eye(4)})],
                    meshes={}, duration=1, queue_rollout=True)
                return manager.entries[event_id]
            zero, one = record("dge", 0), record("dge", 1)
            self.assertEqual(Path(zero["video"]).parents[1], Path(one["video"]).parents[1])
            self.assertNotEqual(zero["video"], one["video"])
            manager.config = replace(manager.config, every_dge_round=False)
            final = record("final_validation", 0)
            self.assertEqual(final["video_status"], "queued")

    def test_dge_and_final_video_switches_are_independent(self):
        for enabled in (False, True):
            for dge in (False, True):
                for final in (False, True):
                    with self.subTest(enabled=enabled, dge=dge, final=final), tempfile.TemporaryDirectory() as directory:
                        manager = GeometryVisualizationManager(None, DatasetVisualizationConfig(
                            enabled=enabled, hypotheses=False, every_dge_round=dge,
                            final_validation=final), directory)
                        for phase, iteration, selected in (
                            ("dge", 0, dge), ("dge", 1, dge),
                            ("final_validation", 0, final), ("optimizer", 0, False),
                        ):
                            event_id = manager.record(stage_name="stage", phase=phase,
                                group_id="p", iteration=iteration,
                                hypotheses=[WorldHypothesis({"a": np.eye(4)})],
                                meshes={}, duration=1, queue_rollout=True)
                            if enabled:
                                entry = manager.entries[event_id]
                                self.assertEqual(entry["video_status"], "queued" if selected else "disabled")
                                self.assertEqual(entry["video"] is not None, selected)
                            else:
                                self.assertIsNone(event_id)
                        self.assertEqual(len(manager.pending), (2 * dge + final) if enabled else 0)

    def test_anchor_switch_independent_of_hypotheses_and_rollouts(self):
        for enabled, anchors in ((True, True), (True, False), (False, True)):
            with self.subTest(enabled=enabled, anchors=anchors), tempfile.TemporaryDirectory() as directory:
                manager = GeometryVisualizationManager(None, DatasetVisualizationConfig(
                    enabled=enabled, transferred_anchors=anchors, hypotheses=False,
                    final_validation=False, every_dge_round=False), directory)
                clusters = [object()]
                with patch("sim_newton_world.PhysicsDR.GeometrySampling.visualization.render_transferred_contact_anchors") as render:
                    manager.record_anchors(stage_name="stage", group_id="pair", clusters=clusters,
                        source_meshes={}, target_meshes={}, reference_poses={})
                    if enabled and anchors:
                        render.assert_called_once()
                        self.assertIs(render.call_args.args[2], clusters)
                        entry = next(iter(manager.entries.values()))
                        self.assertEqual(entry["phase"], "anchors")
                        self.assertEqual(entry["image_status"], "complete")
                        self.assertEqual(entry["video_status"], "disabled")
                        self.assertEqual(Path(entry["image"]).name, "transferred_contact_anchors.png")
                    else:
                        render.assert_not_called()
                        self.assertFalse(manager.entries)
                self.assertFalse(manager.pending)

    def test_anchor_errors_respect_strict_and_are_recorded(self):
        for strict in (False, True):
            with self.subTest(strict=strict), tempfile.TemporaryDirectory() as directory:
                manager = GeometryVisualizationManager(None, DatasetVisualizationConfig(
                    enabled=True, strict=strict), directory)
                with patch("sim_newton_world.PhysicsDR.GeometrySampling.visualization.render_transferred_contact_anchors",
                           side_effect=ValueError("bad anchor")):
                    def record():
                        manager.record_anchors(stage_name="stage", group_id="p", clusters=[object()],
                            source_meshes={}, target_meshes={}, reference_poses={})
                    if strict:
                        with self.assertRaisesRegex(ValueError, "bad anchor"):
                            record()
                    else:
                        record()
                entry = json.loads(manager.manifest_path.read_text())
                self.assertEqual(entry["image_status"], "failed")
                self.assertIn("bad anchor", entry["image_error"])


if __name__ == "__main__":
    unittest.main()
