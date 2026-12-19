"""Offline PCA quality-landscape visualization for QD candidate ledgers.

The visualizer deliberately consumes ``candidate_ledger.jsonl`` rather than
archive elites.  The saved QD solution coordinates are already normalized by
the per-object translation and rotation search bounds in ``HypothesisCodec``.
This module keeps those coordinates separated by semantic feature group,
fits one PCA model per stage/group, and builds feasibility-aware smooth
surfaces and matching 2D heatmaps without importing Newton, Warp, or pyribs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.io import write_html, write_image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class QualityLandscapeSettings:
    """Numerical and export settings for all stage landscapes in one run."""

    grid_size: int = 100
    bandwidth_bins: float = 4.0
    min_density: float = 0.10
    export_png: bool = True
    png_width: int = 1400
    png_height: int = 900
    png_scale: float = 1.5

    def validate(self) -> "QualityLandscapeSettings":
        if self.grid_size < 20:
            raise ValueError("grid_size must be at least 20")
        if not np.isfinite(self.bandwidth_bins) or self.bandwidth_bins <= 0.0:
            raise ValueError("bandwidth_bins must be finite and positive")
        if not np.isfinite(self.min_density) or self.min_density <= 0.0:
            raise ValueError("min_density must be finite and positive")
        if min(self.png_width, self.png_height) < 1:
            raise ValueError("PNG dimensions must be positive")
        if not np.isfinite(self.png_scale) or self.png_scale <= 0.0:
            raise ValueError("png_scale must be finite and positive")
        return self


@dataclass(frozen=True)
class StageSpec:
    index: int
    name: str
    unit: tuple[str, ...]
    translation_bounds: np.ndarray
    rotation_bounds: np.ndarray
    reference_poses: Mapping[str, np.ndarray]
    parameters_per_object: int


@dataclass(frozen=True)
class StageCandidates:
    solutions: np.ndarray
    qualities: np.ndarray
    feasible: np.ndarray
    relative_pose: np.ndarray | None


@dataclass(frozen=True)
class SmoothedSurface:
    x: np.ndarray
    y: np.ndarray
    mountain_z: np.ndarray
    zero_z: np.ndarray
    hard_zero_mask: np.ndarray
    total_density: np.ndarray
    feasible_probability: np.ndarray


FEATURE_LABELS = {
    "translation": "Translation",
    "rotation": "Rotation",
    "joint_pose": "Joint Pose",
    "relative_pose": "Relative Pose",
}


def _search_bounds(
    search_config: Mapping[str, Any], object_name: str
) -> tuple[np.ndarray, np.ndarray]:
    merged = {
        **search_config.get("default", {}),
        **search_config.get(object_name, {}),
    }
    translation = np.asarray(
        merged.get("translation", (0.02, 0.02, 0.02)), dtype=np.float64
    )
    rotation = np.deg2rad(
        np.asarray(
            merged.get("rotation_deg", (10.0, 10.0, 10.0)),
            dtype=np.float64,
        )
    )
    if translation.shape != (3,) or rotation.shape != (3,):
        raise ValueError(f"Search bounds for {object_name} must have three axes")
    if (
        not np.all(np.isfinite(translation))
        or not np.all(np.isfinite(rotation))
        or np.any(translation <= 0.0)
        or np.any(rotation <= 0.0)
    ):
        raise ValueError(f"Search bounds for {object_name} must be finite and positive")
    return translation, rotation


def _resolve_repository_path(repository: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repository / path).resolve()


def load_stage_specs(run_dir: Path, repository: Path) -> tuple[StageSpec, ...]:
    """Recover stage membership, search scaling, and reference poses."""

    run_config_path = run_dir / "run_config.json"
    references_path = run_dir / "stage_references.json"
    if not run_config_path.is_file():
        raise FileNotFoundError(run_config_path)
    if not references_path.is_file():
        raise FileNotFoundError(references_path)
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    references_payload = json.loads(references_path.read_text(encoding="utf-8"))
    references = {
        item["stage"]: {
            name: np.asarray(pose, dtype=np.float64)
            for name, pose in item["poses"].items()
        }
        for item in references_payload
    }
    plan_value = run_config.get("scene_graph", {}).get("optimization_plan_path")
    if plan_value is None:
        raise ValueError("run_config.json has no scene_graph.optimization_plan_path")
    plan_path = _resolve_repository_path(repository, plan_value)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    search_config = run_config.get("search", {})
    parameters_per_object = 9 if search_config.get("optimize_com_offset", False) else 6

    specs = []
    for index, step in enumerate(plan["steps"]):
        unit = tuple(step["unit"])
        name = f"stage_{index + 1}_{'_'.join(unit)}"
        if name not in references:
            raise ValueError(f"stage_references.json has no entry for {name}")
        per_object = [_search_bounds(search_config, object_name) for object_name in unit]
        specs.append(
            StageSpec(
                index=index,
                name=name,
                unit=unit,
                translation_bounds=np.concatenate([value[0] for value in per_object]),
                rotation_bounds=np.concatenate([value[1] for value in per_object]),
                reference_poses=references[name],
                parameters_per_object=parameters_per_object,
            )
        )
    return tuple(specs)


def _relative_pose_feature(
    poses: Mapping[str, Any], spec: StageSpec
) -> np.ndarray:
    """Return a search-bound-normalized delta of object B relative to A."""

    first, second = spec.unit
    first_pose = np.asarray(poses[first], dtype=np.float64)
    second_pose = np.asarray(poses[second], dtype=np.float64)
    first_reference = np.asarray(spec.reference_poses[first], dtype=np.float64)
    second_reference = np.asarray(spec.reference_poses[second], dtype=np.float64)
    if any(
        value.shape != (4, 4)
        for value in (first_pose, second_pose, first_reference, second_reference)
    ):
        raise ValueError(f"{spec.name} relative poses must be 4x4 matrices")
    reference_relative = np.linalg.inv(first_reference) @ second_reference
    sampled_relative = np.linalg.inv(first_pose) @ second_pose
    relative_delta = np.linalg.inv(reference_relative) @ sampled_relative

    # Either object can move to change their relative pose.  The sum of their
    # half-widths is therefore the conservative relative search scale.
    translation_scale = (
        spec.translation_bounds[:3] + spec.translation_bounds[3:6]
    )
    rotation_scale = spec.rotation_bounds[:3] + spec.rotation_bounds[3:6]
    translation = relative_delta[:3, 3] / translation_scale
    rotation = Rotation.from_matrix(relative_delta[:3, :3]).as_rotvec() / rotation_scale
    return np.concatenate((translation, rotation))


def load_candidates(
    ledger_path: Path,
    specs: Sequence[StageSpec],
    *,
    max_penetration: float,
) -> dict[str, StageCandidates]:
    """Stream the full ledger and retain only visualization fields."""

    spec_by_name = {spec.name: spec for spec in specs}
    solutions: dict[str, list[np.ndarray]] = {spec.name: [] for spec in specs}
    qualities: dict[str, list[float]] = {spec.name: [] for spec in specs}
    feasible: dict[str, list[bool]] = {spec.name: [] for spec in specs}
    relative: dict[str, list[np.ndarray]] = {
        spec.name: [] for spec in specs if len(spec.unit) == 2
    }

    with ledger_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            stage_name = str(record.get("stage", ""))
            if stage_name not in spec_by_name:
                continue
            spec = spec_by_name[stage_name]
            solution = np.asarray(record["solution"], dtype=np.float64)
            expected = spec.parameters_per_object * len(spec.unit)
            if solution.shape != (expected,) or not np.all(np.isfinite(solution)):
                raise ValueError(
                    f"{ledger_path}:{line_number}: expected {expected} finite solution values"
                )
            quality = float(record["quality"])
            if not np.isfinite(quality):
                raise ValueError(f"{ledger_path}:{line_number}: non-finite quality")
            required = record.get("terminal_required_contacts", {})
            is_feasible = bool(
                float(record["max_penetration"]) <= max_penetration
                and all(bool(value) for value in required.values())
                and not bool(record.get("forbidden_contact_detected", False))
            )
            solutions[stage_name].append(solution)
            qualities[stage_name].append(quality)
            feasible[stage_name].append(is_feasible)
            if len(spec.unit) == 2:
                try:
                    poses = record["sampled"]["poses"]
                    relative[stage_name].append(_relative_pose_feature(poses, spec))
                except (KeyError, ValueError, np.linalg.LinAlgError) as error:
                    raise ValueError(
                        f"{ledger_path}:{line_number}: invalid sampled relative pose"
                    ) from error

    result = {}
    for spec in specs:
        if not solutions[spec.name]:
            raise ValueError(f"No candidate records found for {spec.name}")
        result[spec.name] = StageCandidates(
            solutions=np.asarray(solutions[spec.name], dtype=np.float64),
            qualities=np.asarray(qualities[spec.name], dtype=np.float64),
            feasible=np.asarray(feasible[spec.name], dtype=bool),
            relative_pose=(
                np.asarray(relative[spec.name], dtype=np.float64)
                if spec.name in relative
                else None
            ),
        )
    return result


def split_pose_features(solutions: np.ndarray, spec: StageSpec) -> dict[str, np.ndarray]:
    """Split normalized QD coordinates into 3n-D / 6n-D feature groups."""

    expected = spec.parameters_per_object * len(spec.unit)
    if solutions.ndim != 2 or solutions.shape[1] != expected:
        raise ValueError(f"Expected solutions with shape (N, {expected})")
    reshaped = solutions.reshape(len(solutions), len(spec.unit), spec.parameters_per_object)
    translation = reshaped[:, :, :3].reshape(len(solutions), -1)
    rotation = reshaped[:, :, 3:6].reshape(len(solutions), -1)
    return {
        "translation": translation,
        "rotation": rotation,
        "joint_pose": np.concatenate((translation, rotation), axis=1),
    }


def fit_fixed_pca(features: np.ndarray) -> tuple[PCA, np.ndarray]:
    if features.ndim != 2 or features.shape[0] < 3 or features.shape[1] < 2:
        raise ValueError("PCA requires at least three samples and two features")
    if not np.all(np.isfinite(features)):
        raise ValueError("PCA features must be finite")
    model = PCA(n_components=2, svd_solver="full")
    coordinates = model.fit_transform(features)
    return model, coordinates


def _padded_range(values: np.ndarray) -> tuple[float, float]:
    low = float(np.min(values))
    high = float(np.max(values))
    if np.isclose(low, high):
        padding = max(abs(low) * 0.05, 0.05)
    else:
        padding = (high - low) * 0.03
    return low - padding, high + padding


def build_smoothed_surface(
    coordinates: np.ndarray,
    qualities: np.ndarray,
    feasible: np.ndarray,
    settings: QualityLandscapeSettings,
) -> SmoothedSurface:
    """Smooth feasible quality only and preserve a discontinuous hard-zero floor."""

    settings.validate()
    coordinates = np.asarray(coordinates, dtype=np.float64)
    qualities = np.asarray(qualities, dtype=np.float64)
    feasible = np.asarray(feasible, dtype=bool)
    if coordinates.shape != (len(qualities), 2) or feasible.shape != qualities.shape:
        raise ValueError("coordinates, qualities, and feasible lengths disagree")
    x_range = _padded_range(coordinates[:, 0])
    y_range = _padded_range(coordinates[:, 1])
    x_edges = np.linspace(*x_range, settings.grid_size + 1)
    y_edges = np.linspace(*y_range, settings.grid_size + 1)
    x = (x_edges[:-1] + x_edges[1:]) * 0.5
    y = (y_edges[:-1] + y_edges[1:]) * 0.5

    density, _, _ = np.histogram2d(
        coordinates[:, 0], coordinates[:, 1], bins=(x_edges, y_edges)
    )
    positive = feasible & (qualities > 0.0)
    hard_zero = qualities <= 0.0
    quality_sum, _, _ = np.histogram2d(
        coordinates[positive, 0],
        coordinates[positive, 1],
        bins=(x_edges, y_edges),
        weights=qualities[positive],
    )
    raw_feasible_density, _, _ = np.histogram2d(
        coordinates[positive, 0],
        coordinates[positive, 1],
        bins=(x_edges, y_edges),
    )
    raw_zero_density, _, _ = np.histogram2d(
        coordinates[hard_zero, 0],
        coordinates[hard_zero, 1],
        bins=(x_edges, y_edges),
    )
    # A 2D PCA cell can contain several high-dimensional candidates. Match
    # GridArchive semantics: a cell is a hard-zero cell only when it contains
    # sampled zero-objective candidates and no feasible candidate at all. Such
    # cells must never be filled by a neighboring Gaussian kernel.
    hard_zero_mask = (raw_zero_density > 0.0) & (raw_feasible_density == 0.0)
    total_density = gaussian_filter(
        density,
        sigma=settings.bandwidth_bins,
        mode="constant",
        truncate=3.0,
    )
    quality_sum = gaussian_filter(
        quality_sum,
        sigma=settings.bandwidth_bins,
        mode="constant",
        truncate=3.0,
    )
    feasible_density = gaussian_filter(
        raw_feasible_density,
        sigma=settings.bandwidth_bins,
        mode="constant",
        truncate=3.0,
    )
    feasible_quality = np.divide(
        quality_sum,
        feasible_density,
        out=np.full_like(quality_sum, np.nan),
        where=feasible_density > 0.0,
    )
    feasible_probability = np.divide(
        feasible_density,
        total_density,
        out=np.full_like(total_density, 0.5),
        where=total_density > 0.0,
    )
    supported = total_density >= settings.min_density
    mountain_mask = (
        feasible_density >= settings.min_density
    ) & ~hard_zero_mask
    zero_mask = supported & ~mountain_mask
    mountain_z = np.where(mountain_mask, feasible_quality, np.nan)
    zero_z = np.where(zero_mask, 0.0, np.nan)

    # histogram2d indexes x first and y second; Plotly Surface expects rows to
    # follow y and columns to follow x.
    return SmoothedSurface(
        x=x,
        y=y,
        mountain_z=mountain_z.T,
        zero_z=zero_z.T,
        hard_zero_mask=hard_zero_mask.T,
        total_density=total_density.T,
        feasible_probability=feasible_probability.T,
    )


QUALITY_COLORSCALE = (
    (0.00, "#8190A6"),
    (0.08, "#667C9D"),
    (0.25, "#3F7694"),
    (0.45, "#21918C"),
    (0.65, "#44BF70"),
    (0.82, "#A0DA39"),
    (1.00, "#FDE725"),
)

# Separate WebGL traces can reveal the scene background along perfectly
# coincident edges. These tiny overlaps are well below the surface resolution
# and keep the rendered boundary watertight without smoothing the discontinuity.
BOUNDARY_Z_OVERLAP = 0.006
BOUNDARY_XY_OVERLAP_CELLS = 0.12
BOUNDARY_TOP_OVERLAP = 0.001


def _mountain_surface_trace(surface: SmoothedSurface) -> go.Surface:
    return go.Surface(
        x=surface.x,
        y=surface.y,
        z=surface.mountain_z,
        customdata=surface.feasible_probability,
        name="Smoothed feasible objective",
        showlegend=True,
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=True,
        colorbar={"title": {"text": "Physics Objective"}, "len": 0.68},
        hovertemplate=(
            "PC1: %{x:.3f}<br>PC2: %{y:.3f}"
            "<br>Feasible objective: %{z:.4f}"
            "<br>Local feasibility: %{customdata:.1%}<extra></extra>"
        ),
        lighting={
            "ambient": 0.62,
            "diffuse": 0.88,
            "roughness": 0.72,
            "specular": 0.12,
            "fresnel": 0.08,
        },
        lightposition={"x": 80, "y": 120, "z": 180},
        connectgaps=False,
    )


def _combined_surface_trace(surface: SmoothedSurface) -> go.Surface:
    """Render the hard-zero floor and feasible mountain as one seamless trace."""

    z = _combined_objective_grid(surface)
    return go.Surface(
        x=surface.x,
        y=surface.y,
        z=z,
        surfacecolor=z,
        customdata=surface.feasible_probability,
        name="Physics objective · hard zero included",
        showlegend=True,
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=True,
        colorbar={"title": {"text": "Physics Objective"}, "len": 0.68},
        hovertemplate=(
            "PC1: %{x:.3f}<br>PC2: %{y:.3f}<br>Physics objective: %{z:.4f}"
            "<br>Local feasibility: %{customdata:.1%}<extra></extra>"
        ),
        lighting={
            "ambient": 0.68,
            "diffuse": 0.82,
            "roughness": 0.78,
            "specular": 0.08,
            "fresnel": 0.04,
        },
        lightposition={"x": 80, "y": 120, "z": 180},
        connectgaps=False,
    )


def _combined_objective_grid(surface: SmoothedSurface) -> np.ndarray:
    """Return the exact grid shared by the 3D surface and 2D heatmap."""

    return np.where(
        np.isfinite(surface.mountain_z),
        surface.mountain_z,
        surface.zero_z,
    )


def _zero_surface_trace(surface: SmoothedSurface) -> go.Surface:
    # A masked Plotly surface stops at its last finite grid vertex. Extend the
    # zero floor one cell underneath the mountain boundary so the floor and
    # the vertical wall share the exact same XY vertices. The overlap is below
    # the opaque mountain and is therefore invisible from above.
    zero = np.isfinite(surface.zero_z)
    mountain = np.isfinite(surface.mountain_z)
    adjacent_zero = np.zeros_like(zero)
    adjacent_zero[1:, :] |= zero[:-1, :]
    adjacent_zero[:-1, :] |= zero[1:, :]
    adjacent_zero[:, 1:] |= zero[:, :-1]
    adjacent_zero[:, :-1] |= zero[:, 1:]
    render_mask = zero | (mountain & adjacent_zero)
    render_zero = np.where(render_mask, 0.0, np.nan)
    return go.Surface(
        x=surface.x,
        y=surface.y,
        z=render_zero,
        surfacecolor=np.zeros_like(render_zero),
        customdata=surface.feasible_probability,
        name="Hard objective = 0",
        showlegend=True,
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=False,
        opacity=0.68,
        hovertemplate=(
            "Hard objective: 0<br>PC1: %{x:.3f}<br>PC2: %{y:.3f}"
            "<br>Local feasibility: %{customdata:.1%}<extra></extra>"
        ),
        lighting={"ambient": 0.85, "diffuse": 0.4, "roughness": 0.95},
        connectgaps=False,
    )


def _vertical_wall_geometry(
    surface: SmoothedSurface,
) -> tuple[np.ndarray, np.ndarray]:
    """Build vertical rectangles on the closed mountain / zero grid contour."""

    mountain = np.isfinite(surface.mountain_z)
    zero = np.isfinite(surface.zero_z)
    dx = float(np.median(np.diff(surface.x)))
    dy = float(np.median(np.diff(surface.y)))
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_wall(
        bottom_first: tuple[float, float, float],
        bottom_second: tuple[float, float, float],
        top_first: tuple[float, float, float],
        top_second: tuple[float, float, float],
    ) -> None:
        start = len(vertices)
        vertices.extend((bottom_first, bottom_second, top_first, top_second))
        faces.extend(
            ((start, start + 1, start + 2), (start + 1, start + 3, start + 2))
        )

    def corner_height(edge_row: int, edge_column: int) -> float:
        values: list[float] = []
        for row_index in (edge_row - 1, edge_row):
            for column_index in (edge_column - 1, edge_column):
                if (
                    0 <= row_index < mountain.shape[0]
                    and 0 <= column_index < mountain.shape[1]
                    and mountain[row_index, column_index]
                ):
                    values.append(float(surface.mountain_z[row_index, column_index]))
        if not values:
            raise RuntimeError("Boundary corner has no adjacent mountain value")
        return float(np.mean(values))

    rows, columns = mountain.shape
    for row in range(rows):
        y_low = surface.y[row] - 0.5 * dy
        y_high = surface.y[row] + 0.5 * dy
        for column in range(columns - 1):
            if not (
                (mountain[row, column] and zero[row, column + 1])
                or (zero[row, column] and mountain[row, column + 1])
            ):
                continue
            edge_column = column + 1
            low_height = corner_height(row, edge_column)
            high_height = corner_height(row + 1, edge_column)
            boundary_x = 0.5 * (surface.x[column] + surface.x[column + 1])
            add_wall(
                (boundary_x, y_low, -BOUNDARY_Z_OVERLAP),
                (boundary_x, y_high, -BOUNDARY_Z_OVERLAP),
                (boundary_x, y_low, low_height + 2.0 * BOUNDARY_Z_OVERLAP),
                (boundary_x, y_high, high_height + 2.0 * BOUNDARY_Z_OVERLAP),
            )

    for row in range(rows - 1):
        boundary_y = 0.5 * (surface.y[row] + surface.y[row + 1])
        for column in range(columns):
            if not (
                (mountain[row, column] and zero[row + 1, column])
                or (zero[row, column] and mountain[row + 1, column])
            ):
                continue
            edge_row = row + 1
            low_height = corner_height(edge_row, column)
            high_height = corner_height(edge_row, column + 1)
            x_low = surface.x[column] - 0.5 * dx
            x_high = surface.x[column] + 0.5 * dx
            boundary_y = 0.5 * (surface.y[row] + surface.y[row + 1])
            add_wall(
                (x_low, boundary_y, -BOUNDARY_Z_OVERLAP),
                (x_high, boundary_y, -BOUNDARY_Z_OVERLAP),
                (x_low, boundary_y, low_height + 2.0 * BOUNDARY_Z_OVERLAP),
                (x_high, boundary_y, high_height + 2.0 * BOUNDARY_Z_OVERLAP),
            )

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _boundary_apron_geometry(
    surface: SmoothedSurface,
) -> tuple[np.ndarray, np.ndarray]:
    """Bridge the masked go.Surface edge to the closed vertical contour."""

    mountain = np.isfinite(surface.mountain_z)
    zero = np.isfinite(surface.zero_z)
    dx = float(np.median(np.diff(surface.x)))
    dy = float(np.median(np.diff(surface.y)))
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def corner_height(edge_row: int, edge_column: int) -> float:
        values: list[float] = []
        for row_index in (edge_row - 1, edge_row):
            for column_index in (edge_column - 1, edge_column):
                if (
                    0 <= row_index < mountain.shape[0]
                    and 0 <= column_index < mountain.shape[1]
                    and mountain[row_index, column_index]
                ):
                    values.append(float(surface.mountain_z[row_index, column_index]))
        if not values:
            raise RuntimeError("Boundary corner has no adjacent mountain value")
        return float(np.mean(values))

    def add_apron(
        inner_first: tuple[float, float, float],
        inner_second: tuple[float, float, float],
        outer_first: tuple[float, float, float],
        outer_second: tuple[float, float, float],
    ) -> None:
        start = len(vertices)
        vertices.extend((inner_first, inner_second, outer_first, outer_second))
        cross_z = (
            (inner_second[0] - inner_first[0])
            * (outer_first[1] - inner_first[1])
            - (inner_second[1] - inner_first[1])
            * (outer_first[0] - inner_first[0])
        )
        if cross_z >= 0.0:
            faces.extend(
                ((start, start + 1, start + 2), (start + 1, start + 3, start + 2))
            )
        else:
            faces.extend(
                ((start, start + 2, start + 1), (start + 1, start + 2, start + 3))
            )

    rows, columns = mountain.shape
    for row in range(rows):
        y_low = surface.y[row] - 0.5 * dy
        y_high = surface.y[row] + 0.5 * dy
        for column in range(columns - 1):
            if not (
                (mountain[row, column] and zero[row, column + 1])
                or (zero[row, column] and mountain[row, column + 1])
            ):
                continue
            edge_column = column + 1
            low_height = corner_height(row, edge_column)
            high_height = corner_height(row + 1, edge_column)
            mountain_column = column if mountain[row, column] else column + 1
            inner_x = float(surface.x[mountain_column])
            outer_x = 0.5 * (surface.x[column] + surface.x[column + 1])
            inner_x += (
                np.sign(inner_x - outer_x) * BOUNDARY_XY_OVERLAP_CELLS * dx
            )
            add_apron(
                (inner_x, y_low, low_height + BOUNDARY_Z_OVERLAP),
                (inner_x, y_high, high_height + BOUNDARY_Z_OVERLAP),
                (outer_x, y_low, low_height + BOUNDARY_Z_OVERLAP),
                (outer_x, y_high, high_height + BOUNDARY_Z_OVERLAP),
            )

    for row in range(rows - 1):
        for column in range(columns):
            if not (
                (mountain[row, column] and zero[row + 1, column])
                or (zero[row, column] and mountain[row + 1, column])
            ):
                continue
            edge_row = row + 1
            low_height = corner_height(edge_row, column)
            high_height = corner_height(edge_row, column + 1)
            mountain_row = row if mountain[row, column] else row + 1
            inner_y = float(surface.y[mountain_row])
            outer_y = 0.5 * (surface.y[row] + surface.y[row + 1])
            inner_y += (
                np.sign(inner_y - outer_y) * BOUNDARY_XY_OVERLAP_CELLS * dy
            )
            x_low = surface.x[column] - 0.5 * dx
            x_high = surface.x[column] + 0.5 * dx
            add_apron(
                (x_low, inner_y, low_height + BOUNDARY_Z_OVERLAP),
                (x_high, inner_y, high_height + BOUNDARY_Z_OVERLAP),
                (x_low, outer_y, low_height + BOUNDARY_Z_OVERLAP),
                (x_high, outer_y, high_height + BOUNDARY_Z_OVERLAP),
            )

    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _watertight_backing_trace(surface: SmoothedSurface) -> go.Mesh3d:
    """Create a closed same-color backing shell beneath the visible surfaces."""

    mountain = np.isfinite(surface.mountain_z)
    zero = np.isfinite(surface.zero_z)
    rows, columns = mountain.shape
    dx = float(np.median(np.diff(surface.x)))
    dy = float(np.median(np.diff(surface.y)))
    x_edges = np.empty(columns + 1, dtype=np.float64)
    y_edges = np.empty(rows + 1, dtype=np.float64)
    x_edges[0] = surface.x[0] - 0.5 * dx
    x_edges[-1] = surface.x[-1] + 0.5 * dx
    x_edges[1:-1] = 0.5 * (surface.x[:-1] + surface.x[1:])
    y_edges[0] = surface.y[0] - 0.5 * dy
    y_edges[-1] = surface.y[-1] + 0.5 * dy
    y_edges[1:-1] = 0.5 * (surface.y[:-1] + surface.y[1:])

    vertices: list[tuple[float, float, float]] = []
    intensities: list[float] = []
    faces: list[tuple[int, int, int]] = []
    vertex_indices: dict[tuple[str, int, int], int] = {}

    def corner_height(edge_row: int, edge_column: int) -> float:
        values: list[float] = []
        for row_index in (edge_row - 1, edge_row):
            for column_index in (edge_column - 1, edge_column):
                if (
                    0 <= row_index < rows
                    and 0 <= column_index < columns
                    and mountain[row_index, column_index]
                ):
                    values.append(float(surface.mountain_z[row_index, column_index]))
        if not values:
            raise RuntimeError("Mountain corner has no adjacent mountain value")
        return float(np.mean(values))

    def vertex(kind: str, edge_row: int, edge_column: int) -> int:
        key = (kind, edge_row, edge_column)
        existing = vertex_indices.get(key)
        if existing is not None:
            return existing
        if kind == "mountain":
            intensity = corner_height(edge_row, edge_column)
            z = intensity - BOUNDARY_Z_OVERLAP
        elif kind == "floor":
            intensity = 0.0
            z = -BOUNDARY_Z_OVERLAP
        elif kind == "wall_top":
            intensity = corner_height(edge_row, edge_column)
            z = intensity + BOUNDARY_TOP_OVERLAP
        elif kind == "wall_bottom":
            intensity = 0.0
            z = -2.0 * BOUNDARY_Z_OVERLAP
        else:
            raise ValueError(f"Unknown backing vertex kind: {kind}")
        index = len(vertices)
        vertices.append((x_edges[edge_column], y_edges[edge_row], z))
        intensities.append(intensity)
        vertex_indices[key] = index
        return index

    # The backing tops sit just below the two visible go.Surface traces. They
    # are shared-vertex meshes, so a rasterization crack reveals the same
    # objective color instead of the white scene background.
    for row in range(rows):
        for column in range(columns):
            if mountain[row, column]:
                kind = "mountain"
            elif zero[row, column]:
                kind = "floor"
            else:
                continue
            lower_left = vertex(kind, row, column)
            lower_right = vertex(kind, row, column + 1)
            upper_left = vertex(kind, row + 1, column)
            upper_right = vertex(kind, row + 1, column + 1)
            faces.extend(
                (
                    (lower_left, lower_right, upper_left),
                    (lower_right, upper_right, upper_left),
                )
            )

    # Vertical grid boundaries. Winding points from the mountain toward the
    # zero region so the visible side remains stable during normal rotation.
    for row in range(rows):
        for column in range(columns - 1):
            mountain_left = mountain[row, column] and zero[row, column + 1]
            mountain_right = zero[row, column] and mountain[row, column + 1]
            if not (mountain_left or mountain_right):
                continue
            edge_column = column + 1
            bottom_first = vertex("wall_bottom", row, edge_column)
            bottom_second = vertex("wall_bottom", row + 1, edge_column)
            top_first = vertex("wall_top", row, edge_column)
            top_second = vertex("wall_top", row + 1, edge_column)
            if mountain_left:
                faces.extend(
                    (
                        (bottom_first, bottom_second, top_first),
                        (bottom_second, top_second, top_first),
                    )
                )
            else:
                faces.extend(
                    (
                        (bottom_first, top_first, bottom_second),
                        (bottom_second, top_first, top_second),
                    )
                )

    # Horizontal grid boundaries.
    for row in range(rows - 1):
        for column in range(columns):
            mountain_below = mountain[row, column] and zero[row + 1, column]
            mountain_above = zero[row, column] and mountain[row + 1, column]
            if not (mountain_below or mountain_above):
                continue
            edge_row = row + 1
            bottom_first = vertex("wall_bottom", edge_row, column)
            bottom_second = vertex("wall_bottom", edge_row, column + 1)
            top_first = vertex("wall_top", edge_row, column)
            top_second = vertex("wall_top", edge_row, column + 1)
            if mountain_below:
                faces.extend(
                    (
                        (bottom_first, top_first, bottom_second),
                        (bottom_second, top_first, top_second),
                    )
                )
            else:
                faces.extend(
                    (
                        (bottom_first, bottom_second, top_first),
                        (bottom_second, top_second, top_first),
                    )
                )

    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    return go.Mesh3d(
        x=vertex_array[:, 0],
        y=vertex_array[:, 1],
        z=vertex_array[:, 2],
        i=face_array[:, 0],
        j=face_array[:, 1],
        k=face_array[:, 2],
        intensity=np.asarray(intensities, dtype=np.float64),
        intensitymode="vertex",
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=False,
        showlegend=False,
        flatshading=False,
        lighting={
            "ambient": 0.98,
            "diffuse": 0.02,
            "roughness": 1.0,
            "specular": 0.0,
            "fresnel": 0.0,
        },
        lightposition={"x": 80, "y": 120, "z": 180},
        hoverinfo="skip",
        name="Watertight nonlinear boundary",
    )


def _boundary_cap_trace(surface: SmoothedSurface) -> go.Mesh3d | None:
    """Cover the antialiased cut edge with an unshaded same-color top ribbon."""

    vertices, faces = _boundary_apron_geometry(surface)
    if not len(vertices):
        return None
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        intensity=np.clip(vertices[:, 2] - BOUNDARY_Z_OVERLAP, 0.0, 1.0),
        intensitymode="vertex",
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=False,
        showlegend=False,
        flatshading=False,
        lighting={
            "ambient": 1.0,
            "diffuse": 0.0,
            "roughness": 1.0,
            "specular": 0.0,
            "fresnel": 0.0,
        },
        hoverinfo="skip",
        name="Boundary top cap",
    )


def _vertical_wall_trace(surface: SmoothedSurface) -> go.Mesh3d | None:
    wall_vertices, wall_faces = _vertical_wall_geometry(surface)
    apron_vertices, apron_faces = _boundary_apron_geometry(surface)
    if not len(wall_vertices):
        return None
    vertices = np.vstack((apron_vertices, wall_vertices))
    faces = np.vstack((apron_faces, wall_faces + len(apron_vertices)))
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        intensity=vertices[:, 2],
        intensitymode="vertex",
        colorscale=QUALITY_COLORSCALE,
        cmin=0.0,
        cmax=1.0,
        showscale=False,
        showlegend=False,
        flatshading=False,
        lighting={
            "ambient": 0.82,
            "diffuse": 0.48,
            "roughness": 1.0,
            "specular": 0.0,
            "fresnel": 0.0,
        },
        lightposition={"x": 80, "y": 120, "z": 180},
        hoverinfo="skip",
        name="Nonlinear objective boundary",
    )


def make_figure(
    surface: SmoothedSurface,
    *,
    stage_number: int,
    stage_name: str,
    feature_type: str,
    explained_variance_ratio: np.ndarray,
    candidate_count: int,
    feasible_count: int,
) -> go.Figure:
    if not np.any(np.isfinite(_combined_objective_grid(surface))):
        raise ValueError("All sampled surface cells were masked; reduce min_density")
    sparse_note = (
        "<br>Feasible points fall below the surface density threshold; see the raw PCA heatmap."
        if feasible_count and not np.any(np.isfinite(surface.mountain_z)) else ""
    )
    variance = np.asarray(explained_variance_ratio, dtype=np.float64) * 100.0
    figure = go.Figure(data=[_combined_surface_trace(surface)])
    figure.update_layout(
        title={
            "text": (
                f"Stage {stage_number} {FEATURE_LABELS[feature_type]} · "
                "Physics Objective Landscape"
                f"<br><sup>{stage_name} · {candidate_count:,} complete candidates · "
                f"{feasible_count:,} feasible · {candidate_count - feasible_count:,} "
                "hard-zero candidates included"
                "<br>Gaussian smoothing is limited to feasible support · sampled "
                "zero-only PCA cells remain exact discontinuous zeros"
                f"{sparse_note}</sup>"
            ),
            "x": 0.5,
            "xanchor": "center",
        },
        template="plotly_white",
        font={"family": "Arial, sans-serif", "color": "#24324A"},
        scene={
            "xaxis": {
                "title": f"Normalized PCA 1 · {variance[0]:.1f}% variance",
                "backgroundcolor": "#F8FAFC",
                "gridcolor": "#DCE4EE",
                "zerolinecolor": "#B9C5D4",
            },
            "yaxis": {
                "title": f"Normalized PCA 2 · {variance[1]:.1f}% variance",
                "backgroundcolor": "#F8FAFC",
                "gridcolor": "#DCE4EE",
                "zerolinecolor": "#B9C5D4",
            },
            "zaxis": {
                "title": "Physics Objective",
                "range": [-0.01, 1.0],
                "tickmode": "array",
                "tickvals": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "ticktext": ["0", "0.2", "0.4", "0.6", "0.8", "1"],
                "backgroundcolor": "#F8FAFC",
                "gridcolor": "#DCE4EE",
            },
            "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.05}},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.18, "y": 1.0, "z": 0.72},
        },
        paper_bgcolor="white",
        margin={"l": 30, "r": 45, "t": 120, "b": 30},
        legend={"x": 0.02, "y": 0.98},
    )
    return figure


def _pca_candidate_archive(
    coordinates: np.ndarray,
    qualities: np.ndarray,
    grid_size: int,
) -> Any:
    """Bin raw PCA candidates directly in a native 2D pyribs archive."""

    from ribs.archives import GridArchive

    coordinates = np.asarray(coordinates, dtype=np.float64)
    qualities = np.asarray(qualities, dtype=np.float64)
    if coordinates.shape != (len(qualities), 2):
        raise ValueError("PCA coordinates must have shape (candidate_count, 2)")
    if grid_size < 2:
        raise ValueError("PCA heatmap grid_size must be at least 2")
    if not np.all(np.isfinite(coordinates)) or not np.all(np.isfinite(qualities)):
        raise ValueError("PCA heatmap candidates must be finite")
    archive = GridArchive(
        solution_dim=1,
        dims=(grid_size, grid_size),
        ranges=[_padded_range(coordinates[:, 0]), _padded_range(coordinates[:, 1])],
    )
    archive.add(
        solution=np.zeros((len(coordinates), 1), dtype=np.float64),
        objective=qualities,
        measures=coordinates,
    )
    return archive


def write_pyribs_heatmap(
    coordinates: np.ndarray,
    qualities: np.ndarray,
    output_path: str | Path,
    *,
    stage_number: int,
    stage_name: str,
    feature_type: str,
    explained_variance_ratio: np.ndarray,
    candidate_count: int,
    feasible_count: int,
    grid_size: int,
    width: int,
    height: int,
    scale: float,
) -> Path:
    """Render raw PCA candidates with pyribs' native GridArchive heatmap."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from ribs.visualize import grid_archive_heatmap

    variance = np.asarray(explained_variance_ratio, dtype=np.float64) * 100.0
    archive = _pca_candidate_archive(coordinates, qualities, grid_size)
    colormap = LinearSegmentedColormap.from_list(
        "physics_objective",
        QUALITY_COLORSCALE,
    ).with_extremes(bad="#F8FAFC")
    figure, axis = plt.subplots(
        figsize=(width / 100.0, height / 100.0),
        constrained_layout=True,
    )
    grid_archive_heatmap(
        archive,
        ax=axis,
        cmap=colormap,
        aspect="equal",
        vmin=0.0,
        vmax=1.0,
        cbar="auto",
        cbar_kwargs={"label": "Physics Objective", "shrink": 0.82},
        rasterized=True,
    )
    axis.set_title(
        f"Stage {stage_number} {FEATURE_LABELS[feature_type]} · PCA Quality Heatmap\n"
        f"{stage_name} · {candidate_count:,} complete candidates · "
        f"{feasible_count:,} feasible · {candidate_count - feasible_count:,} "
        "hard-zero candidates included\n"
        "Raw candidates · native pyribs grid · best hard objective per cell",
        color="#24324A",
        pad=16,
    )
    axis.set_xlabel(f"PCA Component 1 · {variance[0]:.1f}% variance")
    axis.set_ylabel(f"PCA Component 2 · {variance[1]:.1f}% variance")
    axis.set_facecolor("#F8FAFC")
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=100.0 * scale,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(figure)
    return output_path


def _save_pca_model(
    path: Path,
    model: PCA,
    *,
    feature_type: str,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    np.savez_compressed(
        path,
        mean=np.asarray(model.mean_, dtype=np.float64),
        components=np.asarray(model.components_, dtype=np.float64),
        explained_variance=np.asarray(model.explained_variance_, dtype=np.float64),
        explained_variance_ratio=np.asarray(
            model.explained_variance_ratio_, dtype=np.float64
        ),
        singular_values=np.asarray(model.singular_values_, dtype=np.float64),
        n_samples=np.asarray(model.n_samples_, dtype=np.int64),
    )
    return {
        "feature_type": feature_type,
        "feature_names": list(feature_names),
        "model_file": path.name,
        "normalization": (
            "reference-relative pose divided by the sum of both objects' search bounds"
            if feature_type == "relative_pose"
            else "QD solution coordinates divided by configured search bounds"
        ),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "explained_variance_ratio_sum": float(
            np.sum(model.explained_variance_ratio_)
        ),
    }


def _feature_names(spec: StageSpec, feature_type: str) -> list[str]:
    axes = ("x", "y", "z")
    if feature_type == "relative_pose":
        first, second = spec.unit
        return [
            *(f"relative_translation_{second}_in_{first}_{axis}" for axis in axes),
            *(f"relative_rotation_{second}_in_{first}_{axis}" for axis in axes),
        ]
    names = []
    groups = ("translation", "rotation") if feature_type == "joint_pose" else (feature_type,)
    for group in groups:
        for object_name in spec.unit:
            names.extend(f"{object_name}_{group}_{axis}" for axis in axes)
    return names


def generate_quality_landscapes(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    repository: str | Path | None = None,
    settings: QualityLandscapeSettings | None = None,
) -> list[Path]:
    """Generate stage surfaces, matching heatmaps, and persisted PCA models."""

    run_dir = Path(run_dir).expanduser().resolve()
    repository = (
        Path(repository).expanduser().resolve()
        if repository is not None
        else Path(__file__).resolve().parents[2]
    )
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else run_dir / "visualization"
    )
    settings = (settings or QualityLandscapeSettings()).validate()
    specs = load_stage_specs(run_dir, repository)
    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    max_penetration = float(
        run_config.get("objective", {}).get("max_penetration", 0.005)
    )
    candidates = load_candidates(
        run_dir / "candidate_ledger.jsonl",
        specs,
        max_penetration=max_penetration,
    )

    written: list[Path] = []
    for spec in specs:
        stage_dir = output_dir / f"stage_{spec.index + 1}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        data = candidates[spec.name]
        features = split_pose_features(data.solutions, spec)
        if data.relative_pose is not None:
            features["relative_pose"] = data.relative_pose
        metadata: dict[str, Any] = {
            "stage": spec.name,
            "objects": list(spec.unit),
            "candidate_count": int(len(data.qualities)),
            "feasible_count": int(np.count_nonzero(data.feasible)),
            "infeasible_count": int(np.count_nonzero(~data.feasible)),
            "translation_bounds": spec.translation_bounds.tolist(),
            "rotation_bounds_radians": spec.rotation_bounds.tolist(),
            "models": {},
        }
        for feature_type, matrix in features.items():
            model, coordinates = fit_fixed_pca(matrix)
            surface = build_smoothed_surface(
                coordinates,
                data.qualities,
                data.feasible,
                settings,
            )
            figure = make_figure(
                surface,
                stage_number=spec.index + 1,
                stage_name=spec.name,
                feature_type=feature_type,
                explained_variance_ratio=model.explained_variance_ratio_,
                candidate_count=len(data.qualities),
                feasible_count=int(np.count_nonzero(data.feasible)),
            )
            stem = f"{feature_type}_surface"
            html_path = stage_dir / f"{stem}.html"
            write_html(
                figure,
                html_path,
                include_plotlyjs="directory",
                full_html=True,
                config={
                    "displaylogo": False,
                    "responsive": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": stem,
                        "width": settings.png_width,
                        "height": settings.png_height,
                        "scale": settings.png_scale,
                    },
                },
            )
            written.append(html_path)
            if settings.export_png:
                png_path = stage_dir / f"{stem}.png"
                try:
                    write_image(
                        figure,
                        png_path,
                        width=settings.png_width,
                        height=settings.png_height,
                        scale=settings.png_scale,
                    )
                except Exception as error:
                    raise RuntimeError(
                        "PNG export requires the 'kaleido' package and a Chrome/Chromium "
                        "installation. Re-run with --no-png to export HTML only."
                    ) from error
                written.append(png_path)
                heatmap_path = stage_dir / f"{feature_type}_heatmap.png"
                try:
                    write_pyribs_heatmap(
                        coordinates,
                        data.qualities,
                        heatmap_path,
                        stage_number=spec.index + 1,
                        stage_name=spec.name,
                        feature_type=feature_type,
                        explained_variance_ratio=model.explained_variance_ratio_,
                        candidate_count=len(data.qualities),
                        feasible_count=int(np.count_nonzero(data.feasible)),
                        grid_size=settings.grid_size,
                        width=settings.png_width,
                        height=settings.png_height,
                        scale=settings.png_scale,
                    )
                except Exception as error:
                    raise RuntimeError(
                        "PCA heatmap export requires pyribs and matplotlib."
                    ) from error
                written.append(heatmap_path)
            model_path = stage_dir / f"{feature_type}_pca.npz"
            metadata["models"][feature_type] = _save_pca_model(
                model_path,
                model,
                feature_type=feature_type,
                feature_names=_feature_names(spec, feature_type),
            )
            written.append(model_path)
        metadata_path = stage_dir / "pca_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        written.append(metadata_path)
    return written


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate PCA-smoothed 3D quality landscapes and matching 2D heatmaps "
            "from a QD run."
        )
    )
    parser.add_argument("run_dir", type=Path, help="Directory containing candidate_ledger.jsonl")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--bandwidth-bins", type=float, default=4.0)
    parser.add_argument("--min-density", type=float, default=0.10)
    parser.add_argument("--no-png", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = QualityLandscapeSettings(
        grid_size=args.grid_size,
        bandwidth_bins=args.bandwidth_bins,
        min_density=args.min_density,
        export_png=not args.no_png,
    )
    written = generate_quality_landscapes(
        args.run_dir,
        output_dir=args.output_dir,
        repository=args.repository,
        settings=settings,
    )
    print(f"Wrote {len(written)} quality-landscape files")


if __name__ == "__main__":
    main()
