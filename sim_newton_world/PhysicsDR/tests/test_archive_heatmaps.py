from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ribs.archives import GridArchive

# Load the plotting module without importing the GPU simulation package.
MODULE_PATH = Path(__file__).resolve().parents[1] / "archive_heatmaps.py"
SPEC = importlib.util.spec_from_file_location("archive_heatmaps_test_target", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

plot_archive_heatmaps = MODULE.plot_archive_heatmaps
project_archive_2d = MODULE.project_archive_2d


class ArchiveHeatmapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.archive = GridArchive(
            solution_dim=1,
            dims=(2, 2, 2),
            ranges=[(-1.0, 1.0)] * 3,
        )
        self.archive.add(
            solution=np.arange(4, dtype=float)[:, None],
            objective=np.asarray([0.2, 0.9, 0.6, 0.4]),
            measures=np.asarray(
                [
                    [-0.5, -0.5, -0.5],
                    [-0.5, -0.5, 0.5],
                    [0.5, -0.5, -0.5],
                    [0.5, 0.5, 0.5],
                ]
            ),
        )

    def test_projection_keeps_best_objective_along_omitted_axis(self) -> None:
        projected = project_archive_2d(self.archive, (0, 1))
        data = projected.data(return_type="dict")
        by_measure = {
            tuple(measure): objective
            for measure, objective in zip(data["measures"], data["objective"])
        }

        self.assertEqual(projected.measure_dim, 2)
        self.assertAlmostEqual(by_measure[(-0.5, -0.5)], 0.9)
        self.assertAlmostEqual(by_measure[(0.5, -0.5)], 0.6)
        self.assertAlmostEqual(by_measure[(0.5, 0.5)], 0.4)

    def test_plot_writes_three_panel_png(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "archive_heatmaps.png"
            result = plot_archive_heatmaps(
                self.archive,
                output,
                title="Test archive",
            )

            self.assertEqual(result, output.resolve())
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1_000)

    def test_projection_rejects_non_xyz_archive(self) -> None:
        archive = GridArchive(
            solution_dim=1,
            dims=(2, 2),
            ranges=[(-1.0, 1.0)] * 2,
        )
        with self.assertRaisesRegex(ValueError, "exactly three"):
            project_archive_2d(archive, (0, 1))


if __name__ == "__main__":
    unittest.main()
