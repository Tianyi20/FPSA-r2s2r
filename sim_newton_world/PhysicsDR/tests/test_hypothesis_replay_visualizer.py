from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from sim_newton_world.PhysicsDR.HypothesisReplayVisualizer import (
    HypothesisReplayVisualizer,
)
from sim_newton_world.PhysicsDR.core import VisualizationConfig, WorldHypothesis


def _hypothesis(identifier: float) -> WorldHypothesis:
    pose = np.eye(4)
    pose[0, 3] = identifier
    return WorldHypothesis(
        poses={"object": pose},
        com_offsets={"object": np.zeros(3)},
    )


class _Archive:
    empty = False

    def data(self, *, fields, return_type):
        assert fields == ["record_id", "objective"]
        assert return_type == "dict"
        return {
            "record_id": np.asarray([9, 3, 7]),
            "objective": np.asarray([0.4, 0.9, 0.9]),
        }


class HypothesisReplayVisualizerTests(unittest.TestCase):
    def _visualizer(self, source: str, top_k: int = 2):
        visualizer = object.__new__(HypothesisReplayVisualizer)
        visualizer.config = VisualizationConfig(
            enabled=True,
            source=source,
            top_k=top_k,
        )
        return visualizer

    def test_archive_selection_uses_post_tell_objective_order(self) -> None:
        records = {
            record_id: SimpleNamespace(sampled_hypothesis=_hypothesis(record_id))
            for record_id in (3, 7, 9)
        }

        selected = self._visualizer("archive_top_elites").select(
            archive=_Archive(),
            records=records,
            feedback_hypotheses=[],
            feedback_objectives=[],
        )

        self.assertEqual(
            [item.label for item in selected],
            ["record_000003", "record_000007"],
        )
        np.testing.assert_array_equal(
            [item.objective for item in selected], [0.9, 0.9]
        )

    def test_feedback_selection_ranks_only_current_ask_candidates(self) -> None:
        hypotheses = [_hypothesis(index) for index in range(4)]

        selected = self._visualizer("physics_feedback_ask").select(
            archive=_Archive(),
            records={},
            feedback_hypotheses=hypotheses,
            feedback_objectives=[0.2, 0.8, np.nan, 0.5],
        )

        self.assertEqual(
            [item.label for item in selected],
            ["feedback_ask_000001", "feedback_ask_000003"],
        )
        self.assertIsNot(selected[0].hypothesis, hypotheses[1])

    def test_source_aliases_normalize_to_archive_elites(self) -> None:
        for source in ("archive_top", "archive_top10", "archive_top_elites"):
            with self.subTest(source=source):
                config = VisualizationConfig.from_mapping({"source": source})
                self.assertEqual(config.source, "archive_top_elites")

    def test_invalid_video_counts_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_k"):
            VisualizationConfig.from_mapping({"top_k": 0})
        with self.assertRaisesRegex(ValueError, "video_fps"):
            VisualizationConfig.from_mapping({"video_fps": 0})


if __name__ == "__main__":
    unittest.main()
