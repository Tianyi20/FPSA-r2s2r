from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.archive_compression import (
    ArchiveCompressionConfig,
    compress_initial_archive,
    derive_relative_pose_edges,
    relative_pose_distance,
)


def _pose(
    translation=(0.0, 0.0, 0.0),
    *,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    value = np.eye(4, dtype=np.float64)
    value[:3, :3] = np.eye(3) if rotation is None else rotation
    value[:3, 3] = translation
    return value


def _record(
    composite_id: int,
    poses: dict[str, np.ndarray],
    *,
    quality: float,
    passed: bool = True,
) -> dict:
    return {
        "composite_id": composite_id,
        "stage_1_record_id": composite_id + 100,
        "stage_2_record_id": composite_id + 200,
        "hypothesis": {
            "poses": {name: pose.tolist() for name, pose in poses.items()}
        },
        "validation": {
            "passed": passed,
            "quality": quality,
            "failure_reasons": [] if passed else ["test_failure"],
        },
    }


def _write_inputs(
    root: Path,
    records: list[dict],
    steps: list[dict],
) -> tuple[Path, Path]:
    archive = root / "archive"
    archive.mkdir()
    (archive / "validated_initial_archive.json").write_text(
        json.dumps(records), encoding="utf-8"
    )
    plan = root / "optimization_plan.json"
    plan.write_text(json.dumps({"steps": steps}), encoding="utf-8")
    return archive, plan


class ArchiveCompressionTests(unittest.TestCase):
    def test_compression_import_does_not_load_simulation(self) -> None:
        result = subprocess.run([sys.executable, '-c',
            'import sys; import sim_newton_world.PhysicsDR.archive_compression; '
            'assert not {"warp", "newton", "torch"} & sys.modules.keys()'],
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_defaults_and_validation(self) -> None:
        config = ArchiveCompressionConfig.from_mapping({})
        self.assertFalse(config.enabled)
        self.assertEqual(config.size_budget, 1024)
        self.assertEqual(config.distance_threshold, 0.05)
        self.assertTrue(config.visualization.enabled)

        disabled_threshold = ArchiveCompressionConfig.from_mapping(
            {"distance_threshold": None}
        )
        self.assertIsNone(disabled_threshold.distance_threshold)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            ArchiveCompressionConfig.from_mapping({"unknown": 1})
        with self.assertRaisesRegex(ValueError, "positive"):
            ArchiveCompressionConfig.from_mapping({"translation_scale": 0.0})

    def test_edge_derivation_covers_all_parents_and_joint_objects(self) -> None:
        edges = derive_relative_pose_edges(
            {
                "steps": [
                    {"unit": ["root"], "conditioned_on": ["Plane"]},
                    {
                        "unit": ["a", "b"],
                        "conditioned_on": ["root", "support"],
                    },
                    {
                        "unit": ["c"],
                        "conditioned_on": ["joint:a+b", "Plane"],
                    },
                ]
            }
        )
        self.assertEqual(
            [(edge.source, edge.target, edge.kind) for edge in edges],
            [
                ("root", "a", "parent_child"),
                ("root", "b", "parent_child"),
                ("support", "a", "parent_child"),
                ("support", "b", "parent_child"),
                ("a", "b", "joint_internal"),
                ("a", "c", "parent_child"),
                ("b", "c", "parent_child"),
            ],
        )

    def test_relative_pose_distance_matches_analytic_rms(self) -> None:
        translation_scale = 0.02
        rotation_scale = math.radians(15.0)
        translations = np.zeros((2, 2, 3), dtype=np.float64)
        translations[1, 0, 0] = translation_scale
        rotations = np.broadcast_to(np.eye(3), (2, 2, 3, 3)).copy()
        rotations[1, 1] = Rotation.from_rotvec(
            (0.0, 0.0, rotation_scale)
        ).as_matrix()
        distances = relative_pose_distance(
            translations,
            rotations,
            0,
            translation_scale=translation_scale,
            rotation_scale_rad=rotation_scale,
        )
        np.testing.assert_allclose(distances, (0.0, 1.0), atol=1.0e-12)

    def test_global_transform_invariance_and_quality_tie_breaking(self) -> None:
        local_parent = _pose()
        local_child = _pose((0.03, -0.01, 0.02))
        global_transform = _pose(
            (1.0, 2.0, 3.0),
            rotation=Rotation.from_euler(
                "xyz", (20, -10, 45), degrees=True
            ).as_matrix(),
        )
        records = [
            _record(
                9,
                {"parent": local_parent, "child": local_child},
                quality=0.95,
            ),
            _record(
                4,
                {
                    "parent": global_transform @ local_parent,
                    "child": global_transform @ local_child,
                },
                quality=0.95,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            archive, plan = _write_inputs(
                Path(directory),
                records,
                [{"unit": ["child"], "conditioned_on": ["parent"]}],
            )
            result = compress_initial_archive(
                archive,
                plan,
                {
                    "size_budget": 2,
                    "distance_threshold": 1.0e-8,
                    "visualization": {"enabled": False},
                },
            )
        self.assertEqual(result.selected_composite_ids, (4,))
        self.assertLess(result.report["final_covering_radius"], 1.0e-8)

    def test_fps_prefers_quality_and_stops_at_threshold(self) -> None:
        base = {"parent": _pose()}
        records = [
            _record(10, {**base, "child": _pose()}, quality=0.90),
            _record(
                11,
                {
                    "parent": _pose((1.0, 0.0, 0.0)),
                    "child": _pose((1.0, 0.0, 0.0)),
                },
                quality=0.95,
            ),
            _record(12, {**base, "child": _pose((0.04, 0.0, 0.0))}, quality=0.80),
        ]
        with tempfile.TemporaryDirectory() as directory:
            archive, plan = _write_inputs(
                Path(directory),
                records,
                [{"unit": ["child"], "conditioned_on": ["parent"]}],
            )
            result = compress_initial_archive(
                archive,
                plan,
                {
                    "size_budget": 3,
                    "distance_threshold": 0.05,
                    "translation_scale": 0.02,
                    "visualization": {"enabled": False},
                },
            )
            written = json.loads(result.compressed_path.read_text(encoding="utf-8"))
        self.assertEqual(result.selected_composite_ids, (11, 12))
        self.assertEqual(result.report["termination_reason"], "distance_threshold")
        self.assertEqual(written, [records[1], records[2]])
        assignment = {
            item["composite_id"]: item for item in result.report["assignments"]
        }
        self.assertEqual(assignment[10]["representative_composite_id"], 11)

    def test_null_threshold_stops_at_budget(self) -> None:
        records = [
            _record(
                index,
                {"parent": _pose(), "child": _pose((index * 0.02, 0.0, 0.0))},
                quality=1.0 - index * 0.01,
            )
            for index in range(4)
        ]
        with tempfile.TemporaryDirectory() as directory:
            archive, plan = _write_inputs(
                Path(directory),
                records,
                [{"unit": ["child"], "conditioned_on": ["parent"]}],
            )
            result = compress_initial_archive(
                archive,
                plan,
                {
                    "size_budget": 2,
                    "distance_threshold": None,
                    "visualization": {"enabled": False},
                },
            )
        self.assertEqual(len(result.selected_records), 2)
        self.assertEqual(result.report["termination_reason"], "budget")
        self.assertGreater(result.report["final_covering_radius"], 0.0)

    def test_zero_edge_scene_keeps_best_quality_and_renders_pca(self) -> None:
        records = [
            _record(2, {"root": _pose()}, quality=0.9),
            _record(1, {"root": _pose((1.0, 0.0, 0.0))}, quality=0.95),
        ]
        with tempfile.TemporaryDirectory() as directory:
            archive, plan = _write_inputs(
                Path(directory),
                records,
                [{"unit": ["root"], "conditioned_on": ["Plane"]}],
            )
            result = compress_initial_archive(
                archive,
                plan,
                {
                    "size_budget": 2,
                    "visualization": {"enabled": True, "figure_dpi": 72},
                },
            )
            self.assertIsNotNone(result.visualization_path)
            assert result.visualization_path is not None
            self.assertTrue(result.visualization_path.is_file())
            self.assertGreater(result.visualization_path.stat().st_size, 0)
        self.assertEqual(result.selected_composite_ids, (1,))
        self.assertEqual(
            result.report["termination_reason"], "no_relative_pose_edges"
        )

    def test_rejects_empty_failed_and_invalid_pose_archives(self) -> None:
        steps = [{"unit": ["child"], "conditioned_on": ["parent"]}]
        cases = [
            ([], "non-empty"),
            (
                [
                    _record(
                        0,
                        {"parent": _pose(), "child": _pose()},
                        quality=0.9,
                        passed=False,
                    )
                ],
                "not a passed",
            ),
        ]
        invalid_pose = _pose()
        invalid_pose[3, 3] = 0.0
        missing_quality = _record(
            0,
            {"parent": _pose(), "child": _pose()},
            quality=0.9,
        )
        del missing_quality["validation"]["quality"]
        cases.append(([missing_quality], "quality"))
        cases.append(
            (
                [
                    _record(
                        0,
                        {"parent": _pose(), "child": invalid_pose},
                        quality=0.9,
                    )
                ],
                "bottom row",
            )
        )
        for records, message in cases:
            with self.subTest(message=message):
                with tempfile.TemporaryDirectory() as directory:
                    archive, plan = _write_inputs(Path(directory), records, steps)
                    with self.assertRaisesRegex(ValueError, message):
                        compress_initial_archive(
                            archive,
                            plan,
                            {"visualization": {"enabled": False}},
                        )


if __name__ == "__main__":
    unittest.main()
