from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Load the deliberately standalone module without importing sim_newton_world,
# whose package initializer requires the optional GPU simulation stack.
MODULE_PATH = Path(__file__).resolve().parents[1] / "quality_landscape.py"
SPEC = importlib.util.spec_from_file_location("quality_landscape_test_target", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

QualityLandscapeSettings = MODULE.QualityLandscapeSettings
StageSpec = MODULE.StageSpec
build_smoothed_surface = MODULE.build_smoothed_surface
fit_fixed_pca = MODULE.fit_fixed_pca
split_pose_features = MODULE.split_pose_features
combined_surface_trace = MODULE._combined_surface_trace
combined_objective_grid = MODULE._combined_objective_grid
pca_candidate_archive = MODULE._pca_candidate_archive
write_pyribs_heatmap = MODULE.write_pyribs_heatmap


class QualityLandscapeTests(unittest.TestCase):
    def test_split_pose_features_ignores_com_and_preserves_all_objects(self) -> None:
        spec = StageSpec(
            index=1,
            name="stage_2_first_second",
            unit=("first", "second"),
            translation_bounds=np.ones(6),
            rotation_bounds=np.ones(6),
            reference_poses={"first": np.eye(4), "second": np.eye(4)},
            parameters_per_object=9,
        )
        solutions = np.asarray(
            [
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    90,
                    91,
                    92,
                    7,
                    8,
                    9,
                    10,
                    11,
                    12,
                    93,
                    94,
                    95,
                ]
            ],
            dtype=float,
        )

        features = split_pose_features(solutions, spec)

        np.testing.assert_array_equal(features["translation"], [[1, 2, 3, 7, 8, 9]])
        np.testing.assert_array_equal(features["rotation"], [[4, 5, 6, 10, 11, 12]])
        np.testing.assert_array_equal(
            features["joint_pose"], [[1, 2, 3, 7, 8, 9, 4, 5, 6, 10, 11, 12]]
        )

    def test_one_fixed_pca_transforms_all_candidate_coordinates(self) -> None:
        rng = np.random.default_rng(7)
        features = rng.normal(size=(100, 6))

        model, coordinates = fit_fixed_pca(features)

        self.assertEqual(coordinates.shape, (100, 2))
        np.testing.assert_allclose(model.transform(features), coordinates)
        self.assertEqual(model.components_.shape, (2, 6))

    def test_all_hard_zero_candidates_can_be_rendered(self) -> None:
        rng = np.random.default_rng(11)
        coordinates = rng.normal(size=(300, 2))
        surface = build_smoothed_surface(
            coordinates, np.zeros(300), np.zeros(300, dtype=bool),
            QualityLandscapeSettings(grid_size=30, bandwidth_bins=1.0, min_density=0.01),
        )
        figure = MODULE.make_figure(
            surface, stage_number=1, stage_name="stage_1_object", feature_type="translation",
            explained_variance_ratio=np.array([0.5, 0.3]), candidate_count=300, feasible_count=0,
        )
        rendered = np.asarray(figure.data[0].z, dtype=float)
        self.assertGreater(np.count_nonzero(np.isfinite(rendered)), 0)
        np.testing.assert_allclose(rendered[np.isfinite(rendered)], 0.0)

    def test_smoothing_preserves_hard_zero_discontinuity(self) -> None:
        rng = np.random.default_rng(11)
        feasible_coordinates = rng.normal(loc=(-0.35, 0.0), scale=0.25, size=(300, 2))
        infeasible_coordinates = rng.normal(loc=(0.35, 0.0), scale=0.25, size=(300, 2))
        coordinates = np.vstack((feasible_coordinates, infeasible_coordinates))
        feasible = np.r_[np.ones(300, dtype=bool), np.zeros(300, dtype=bool)]
        qualities = np.where(feasible, 0.85, 0.0)

        surface = build_smoothed_surface(
            coordinates,
            qualities,
            feasible,
            QualityLandscapeSettings(
                grid_size=50,
                bandwidth_bins=1.5,
                min_density=0.05,
                export_png=False,
            ),
        )

        mountain = surface.mountain_z[np.isfinite(surface.mountain_z)]
        zero = surface.zero_z[np.isfinite(surface.zero_z)]
        self.assertGreater(float(np.nanmean(mountain)), 0.8)
        self.assertAlmostEqual(float(np.nanmax(zero)), 0.0)
        self.assertFalse(
            np.any(np.isfinite(surface.mountain_z) & np.isfinite(surface.zero_z))
        )
        self.assertTrue(np.any(surface.hard_zero_mask))
        self.assertFalse(
            np.any(surface.hard_zero_mask & np.isfinite(surface.mountain_z))
        )
        np.testing.assert_allclose(
            surface.zero_z[surface.hard_zero_mask],
            0.0,
        )
        self.assertTrue(
            np.all(
                (surface.feasible_probability >= 0.0)
                & (surface.feasible_probability <= 1.0)
            )
        )

        trace = combined_surface_trace(surface)
        rendered_z = np.asarray(trace.z, dtype=np.float64)
        supported = np.isfinite(surface.mountain_z) | np.isfinite(surface.zero_z)
        self.assertEqual(trace.type, "surface")
        self.assertTrue(np.all(np.isfinite(rendered_z[supported])))
        np.testing.assert_allclose(rendered_z[np.isfinite(surface.zero_z)], 0.0)

        heatmap_archive = pca_candidate_archive(coordinates, qualities, 50)
        heatmap_objectives = heatmap_archive.data("objective")
        self.assertEqual(heatmap_archive.measure_dim, 2)
        self.assertLessEqual(len(heatmap_objectives), len(qualities))
        self.assertTrue(np.all(np.isin(heatmap_objectives, (0.0, 0.85))))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "translation_heatmap.png"
            result = write_pyribs_heatmap(
                coordinates,
                qualities,
                output,
                stage_number=1,
                stage_name="stage_1_object",
                feature_type="translation",
                explained_variance_ratio=np.asarray([0.45, 0.30]),
                candidate_count=len(qualities),
                feasible_count=int(np.count_nonzero(feasible)),
                grid_size=50,
                width=800,
                height=600,
                scale=1.0,
            )
            self.assertEqual(result, output.resolve())
            self.assertGreater(output.stat().st_size, 1_000)


if __name__ == "__main__":
    unittest.main()
