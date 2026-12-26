"""Relative-pose farthest-point compression for validated world archives.

This module intentionally depends only on the CPU scientific Python stack. It
does not import PhysicsDR, Newton, Warp, or any simulation code.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .scene_graph_utils import expand_conditioning_objects


PLANE = "Plane"
DISTANCE_TIE_TOLERANCE = 1.0e-12


def _finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class CompressionVisualizationConfig:
    enabled: bool = True
    figure_dpi: int = 180

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None
    ) -> "CompressionVisualizationConfig":
        values = {} if data is None else dict(data)
        unknown = set(values) - {"enabled", "figure_dpi"}
        if unknown:
            raise ValueError(
                "Unknown archive_compression.visualization fields: "
                f"{sorted(unknown)}"
            )
        enabled = values.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(
                "archive_compression.visualization.enabled must be boolean"
            )
        figure_dpi = values.get("figure_dpi", 180)
        if isinstance(figure_dpi, bool) or not isinstance(figure_dpi, int):
            raise ValueError(
                "archive_compression.visualization.figure_dpi must be an integer"
            )
        if figure_dpi <= 0:
            raise ValueError(
                "archive_compression.visualization.figure_dpi must be positive"
            )
        return cls(enabled=enabled, figure_dpi=figure_dpi)


@dataclass(frozen=True)
class ArchiveCompressionConfig:
    enabled: bool = False
    size_budget: int = 1024
    distance_threshold: float | None = 0.05
    translation_scale: float = 0.02
    rotation_scale_deg: float = 15.0
    visualization: CompressionVisualizationConfig = (
        CompressionVisualizationConfig()
    )

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None
    ) -> "ArchiveCompressionConfig":
        values = {} if data is None else dict(data)
        allowed = {
            "enabled",
            "size_budget",
            "distance_threshold",
            "translation_scale",
            "rotation_scale_deg",
            "visualization",
        }
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(
                f"Unknown archive_compression fields: {sorted(unknown)}"
            )

        enabled = values.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("archive_compression.enabled must be boolean")
        size_budget = values.get("size_budget", 1024)
        if isinstance(size_budget, bool) or not isinstance(size_budget, int):
            raise ValueError("archive_compression.size_budget must be an integer")
        if size_budget <= 0:
            raise ValueError("archive_compression.size_budget must be positive")

        threshold_value = values.get("distance_threshold", 0.05)
        distance_threshold = (
            None
            if threshold_value is None
            else _finite_float(
                threshold_value,
                name="archive_compression.distance_threshold",
            )
        )
        if distance_threshold is not None and distance_threshold < 0.0:
            raise ValueError(
                "archive_compression.distance_threshold must be non-negative or null"
            )

        translation_scale = _finite_float(
            values.get("translation_scale", 0.02),
            name="archive_compression.translation_scale",
        )
        rotation_scale_deg = _finite_float(
            values.get("rotation_scale_deg", 15.0),
            name="archive_compression.rotation_scale_deg",
        )
        if translation_scale <= 0.0:
            raise ValueError(
                "archive_compression.translation_scale must be positive"
            )
        if rotation_scale_deg <= 0.0:
            raise ValueError(
                "archive_compression.rotation_scale_deg must be positive"
            )

        visualization_value = values.get("visualization", {})
        if not isinstance(visualization_value, Mapping):
            raise ValueError(
                "archive_compression.visualization must be a mapping"
            )
        return cls(
            enabled=enabled,
            size_budget=size_budget,
            distance_threshold=distance_threshold,
            translation_scale=translation_scale,
            rotation_scale_deg=rotation_scale_deg,
            visualization=CompressionVisualizationConfig.from_mapping(
                visualization_value
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RelativePoseEdge:
    source: str
    target: str
    kind: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class CompressionResult:
    archive_dir: Path
    compressed_path: Path
    report_path: Path
    visualization_path: Path | None
    selected_records: tuple[dict[str, Any], ...]
    report: dict[str, Any]

    @property
    def selected_composite_ids(self) -> tuple[int, ...]:
        return tuple(int(row["composite_id"]) for row in self.selected_records)


@dataclass(frozen=True)
class _FPSResult:
    selected_indices: tuple[int, ...]
    insertion_distances: tuple[float | None, ...]
    coverage_radius_history: tuple[float, ...]
    nearest_distances: np.ndarray
    nearest_selected_ranks: np.ndarray
    termination_reason: str


def derive_relative_pose_edges(
    optimization_plan: Mapping[str, Any],
) -> tuple[RelativePoseEdge, ...]:
    """Derive parent-child and complete joint-unit relative-pose edges."""
    steps = optimization_plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("optimization_plan.steps must be a non-empty list")

    edges: list[RelativePoseEdge] = []
    seen_pairs: set[frozenset[str]] = set()
    joint_members: dict[str, list[str]] = {}

    def add_edge(source: str, target: str, kind: str) -> None:
        if source == target:
            raise ValueError(
                f"Relative-pose edge cannot reference one object twice: {source}"
            )
        key = frozenset((source, target))
        if key not in seen_pairs:
            edges.append(RelativePoseEdge(source, target, kind))
            seen_pairs.add(key)

    for step_index, raw_step in enumerate(steps):
        if not isinstance(raw_step, Mapping):
            raise ValueError(
                f"optimization_plan.steps[{step_index}] must be a mapping"
            )
        raw_unit = raw_step.get("unit")
        raw_parents = raw_step.get("conditioned_on", [])
        if (
            not isinstance(raw_unit, list)
            or not raw_unit
            or not all(isinstance(name, str) and name for name in raw_unit)
        ):
            raise ValueError(
                f"optimization_plan.steps[{step_index}].unit must be a "
                "non-empty list of object names"
            )
        if len(raw_unit) != len(set(raw_unit)):
            raise ValueError(
                f"optimization_plan.steps[{step_index}].unit contains duplicates"
            )
        if PLANE in raw_unit:
            raise ValueError("Plane cannot be an optimization unit object")
        if (
            not isinstance(raw_parents, list)
            or not all(isinstance(name, str) and name for name in raw_parents)
        ):
            raise ValueError(
                f"optimization_plan.steps[{step_index}].conditioned_on must be "
                "a list of object names"
            )
        if len(raw_parents) != len(set(raw_parents)):
            raise ValueError(
                f"optimization_plan.steps[{step_index}].conditioned_on "
                "contains duplicates"
            )
        parents = expand_conditioning_objects(raw_parents, joint_members, step_index=step_index)
        overlap = set(raw_unit) & set(parents)
        if overlap:
            raise ValueError(
                f"optimization_plan.steps[{step_index}] unit/parent overlap: "
                f"{sorted(overlap)}"
            )

        for parent in parents:
            if parent == PLANE:
                continue
            for child in raw_unit:
                add_edge(parent, child, "parent_child")
        for first, second in combinations(raw_unit, 2):
            add_edge(first, second, "joint_internal")
        if len(raw_unit) > 1:
            joint_members["joint:" + "+".join(sorted(raw_unit))] = raw_unit
    return tuple(edges)


def relative_pose_distance(
    translations: np.ndarray,
    rotations: np.ndarray,
    first_index: int,
    *,
    translation_scale: float,
    rotation_scale_rad: float,
) -> np.ndarray:
    """Compute the configured multi-edge distance from one world to all worlds."""
    translations = np.asarray(translations, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    if translations.ndim != 3 or translations.shape[2] != 3:
        raise ValueError("translations must have shape (worlds, edges, 3)")
    if rotations.shape != (*translations.shape[:2], 3, 3):
        raise ValueError("rotations must have shape (worlds, edges, 3, 3)")
    if translations.shape[1] == 0:
        return np.zeros(translations.shape[0], dtype=np.float64)
    if not 0 <= first_index < translations.shape[0]:
        raise IndexError(first_index)
    if translation_scale <= 0.0 or rotation_scale_rad <= 0.0:
        raise ValueError("distance scales must be positive")

    translation_terms = np.sum(
        (translations - translations[first_index]) ** 2, axis=2
    ) / (translation_scale**2)
    relative_rotations = np.einsum(
        "eji,nejk->neik",
        rotations[first_index],
        rotations,
        optimize=True,
    )
    cos_angles = np.clip(
        (np.trace(relative_rotations, axis1=2, axis2=3) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    skew_vectors = np.stack(
        (
            relative_rotations[:, :, 2, 1] - relative_rotations[:, :, 1, 2],
            relative_rotations[:, :, 0, 2] - relative_rotations[:, :, 2, 0],
            relative_rotations[:, :, 1, 0] - relative_rotations[:, :, 0, 1],
        ),
        axis=2,
    )
    sin_angles = np.clip(
        0.5 * np.linalg.norm(skew_vectors, axis=2), 0.0, 1.0
    )
    angles = np.arctan2(sin_angles, cos_angles)
    rotation_terms = angles**2 / (rotation_scale_rad**2)
    return np.sqrt(np.mean(translation_terms + rotation_terms, axis=1))


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {path}") from exc


def _validated_pose(value: Any, *, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError(f"{name} must be a finite 4x4 pose matrix")
    if not np.allclose(pose[3], (0.0, 0.0, 0.0, 1.0), atol=1.0e-7):
        raise ValueError(f"{name} has an invalid homogeneous bottom row")
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-6):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1.0e-6):
        raise ValueError(f"{name} rotation determinant must be +1")
    return pose


def _load_validated_records(
    path: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, list[dict[str, np.ndarray]]]:
    payload = _load_json(path)
    if not isinstance(payload, list) or not payload:
        raise ValueError(
            f"{path} must contain a non-empty list of validated hypotheses"
        )
    records: list[dict[str, Any]] = []
    composite_ids: list[int] = []
    qualities: list[float] = []
    poses_by_record: list[dict[str, np.ndarray]] = []
    seen_ids: set[int] = set()
    for row_index, row in enumerate(payload):
        if not isinstance(row, dict):
            raise ValueError(f"validated archive row {row_index} must be a mapping")
        composite_id = row.get("composite_id")
        if isinstance(composite_id, bool) or not isinstance(composite_id, int):
            raise ValueError(
                f"validated archive row {row_index} has invalid composite_id"
            )
        if composite_id in seen_ids:
            raise ValueError(f"Duplicate composite_id={composite_id}")
        seen_ids.add(composite_id)
        validation = row.get("validation")
        if not isinstance(validation, Mapping) or validation.get("passed") is not True:
            raise ValueError(
                f"composite_id={composite_id} is not a passed physics validation"
            )
        quality = _finite_float(
            validation.get("quality"),
            name=f"composite_id={composite_id} validation.quality",
        )
        hypothesis = row.get("hypothesis")
        raw_poses = hypothesis.get("poses") if isinstance(hypothesis, Mapping) else None
        if not isinstance(raw_poses, Mapping) or not raw_poses:
            raise ValueError(f"composite_id={composite_id} has no hypothesis poses")
        poses = {
            str(object_name): _validated_pose(
                pose,
                name=f"composite_id={composite_id} pose {object_name}",
            )
            for object_name, pose in raw_poses.items()
        }
        records.append(row)
        composite_ids.append(composite_id)
        qualities.append(quality)
        poses_by_record.append(poses)
    return (
        records,
        np.asarray(composite_ids, dtype=np.int64),
        np.asarray(qualities, dtype=np.float64),
        poses_by_record,
    )


def _relative_poses(
    poses_by_record: Sequence[Mapping[str, np.ndarray]],
    edges: Sequence[RelativePoseEdge],
) -> tuple[np.ndarray, np.ndarray]:
    translations = np.empty((len(poses_by_record), len(edges), 3), dtype=np.float64)
    rotations = np.empty((len(poses_by_record), len(edges), 3, 3), dtype=np.float64)
    for record_index, poses in enumerate(poses_by_record):
        for edge_index, edge in enumerate(edges):
            missing = {edge.source, edge.target} - set(poses)
            if missing:
                raise ValueError(
                    f"Archive record {record_index} is missing edge objects: "
                    f"{sorted(missing)}"
                )
            source = poses[edge.source]
            target = poses[edge.target]
            source_rotation = source[:3, :3]
            rotations[record_index, edge_index] = (
                source_rotation.T @ target[:3, :3]
            )
            translations[record_index, edge_index] = source_rotation.T @ (
                target[:3, 3] - source[:3, 3]
            )
    return translations, rotations


def _best_quality_index(
    candidate_indices: np.ndarray,
    qualities: np.ndarray,
    composite_ids: np.ndarray,
) -> int:
    order = np.lexsort(
        (composite_ids[candidate_indices], -qualities[candidate_indices])
    )
    return int(candidate_indices[order[0]])


def _farthest_point_sample(
    translations: np.ndarray,
    rotations: np.ndarray,
    qualities: np.ndarray,
    composite_ids: np.ndarray,
    config: ArchiveCompressionConfig,
) -> _FPSResult:
    world_count, edge_count = translations.shape[:2]
    first_candidates = np.flatnonzero(
        np.isclose(
            qualities,
            float(np.max(qualities)),
            rtol=0.0,
            atol=DISTANCE_TIE_TOLERANCE,
        )
    )
    first_index = _best_quality_index(first_candidates, qualities, composite_ids)

    if edge_count == 0:
        return _FPSResult(
            selected_indices=(first_index,),
            insertion_distances=(None,),
            coverage_radius_history=(0.0,),
            nearest_distances=np.zeros(world_count, dtype=np.float64),
            nearest_selected_ranks=np.zeros(world_count, dtype=np.int64),
            termination_reason="no_relative_pose_edges",
        )

    selected: list[int] = []
    insertion_distances: list[float | None] = []
    coverage_history: list[float] = []
    available = np.ones(world_count, dtype=bool)
    nearest_distances = np.full(world_count, np.inf, dtype=np.float64)
    nearest_selected_ranks = np.full(world_count, -1, dtype=np.int64)
    budget = min(config.size_budget, world_count)
    rotation_scale_rad = math.radians(config.rotation_scale_deg)
    termination_reason = "budget"

    while len(selected) < budget:
        if not selected:
            selected_index = first_index
            insertion_distance = None
        else:
            maximum = float(np.max(nearest_distances[available]))
            farthest = np.flatnonzero(
                available
                & np.isclose(
                    nearest_distances,
                    maximum,
                    rtol=DISTANCE_TIE_TOLERANCE,
                    atol=DISTANCE_TIE_TOLERANCE,
                )
            )
            selected_index = _best_quality_index(
                farthest, qualities, composite_ids
            )
            insertion_distance = maximum

        selected_rank = len(selected)
        selected.append(selected_index)
        insertion_distances.append(insertion_distance)
        available[selected_index] = False
        distances = relative_pose_distance(
            translations,
            rotations,
            selected_index,
            translation_scale=config.translation_scale,
            rotation_scale_rad=rotation_scale_rad,
        )
        improved = distances < nearest_distances
        nearest_distances[improved] = distances[improved]
        nearest_selected_ranks[improved] = selected_rank

        if not np.any(available):
            coverage_radius = 0.0
            termination_reason = "exhausted"
        else:
            coverage_radius = float(np.max(nearest_distances[available]))
        coverage_history.append(coverage_radius)
        if not np.any(available):
            break
        if (
            config.distance_threshold is not None
            and coverage_radius <= config.distance_threshold
        ):
            termination_reason = "distance_threshold"
            break
    else:
        termination_reason = "budget"

    return _FPSResult(
        selected_indices=tuple(selected),
        insertion_distances=tuple(insertion_distances),
        coverage_radius_history=tuple(coverage_history),
        nearest_distances=nearest_distances,
        nearest_selected_ranks=nearest_selected_ranks,
        termination_reason=termination_reason,
    )


def select_pose_representatives(
    poses_by_record: Sequence[Mapping[str, np.ndarray]],
    edges: Sequence[RelativePoseEdge],
    qualities: np.ndarray,
    composite_ids: np.ndarray,
    config: ArchiveCompressionConfig,
) -> tuple[int, ...]:
    """Select in-memory representatives with the archive compression metric."""
    if not poses_by_record:
        return ()
    translations, rotations = _relative_poses(poses_by_record, edges)
    return _farthest_point_sample(
        translations, rotations, qualities, composite_ids, config
    ).selected_indices


def _pca_features(
    translations: np.ndarray,
    rotations: np.ndarray,
    reference_index: int,
    config: ArchiveCompressionConfig,
) -> np.ndarray:
    if translations.shape[1] == 0:
        return np.zeros((translations.shape[0], 1), dtype=np.float64)
    normalized_translations = translations / config.translation_scale
    reference_rotations = rotations[reference_index]
    deltas = np.einsum(
        "eji,nejk->neik", reference_rotations, rotations, optimize=True
    )
    rotation_vectors = Rotation.from_matrix(deltas.reshape(-1, 3, 3)).as_rotvec()
    rotation_vectors = rotation_vectors.reshape(*translations.shape[:2], 3)
    rotation_vectors /= math.radians(config.rotation_scale_deg)
    return np.concatenate(
        (normalized_translations, rotation_vectors), axis=2
    ).reshape(translations.shape[0], -1)


def _render_visualization(
    output_path: Path,
    translations: np.ndarray,
    rotations: np.ndarray,
    fps: _FPSResult,
    config: ArchiveCompressionConfig,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    features = _pca_features(
        translations, rotations, fps.selected_indices[0], config
    )
    if len(features) >= 2 and features.shape[1] >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            model = PCA(n_components=2, svd_solver="full")
            coordinates = model.fit_transform(features)
        explained = np.nan_to_num(
            model.explained_variance_ratio_, nan=0.0, posinf=0.0, neginf=0.0
        )
    else:
        coordinates = np.zeros((len(features), 2), dtype=np.float64)
        explained = np.zeros(2, dtype=np.float64)

    selected = np.asarray(fps.selected_indices, dtype=np.int64)
    ranks = np.arange(len(selected), dtype=np.int64)
    figure, (pca_axis, radius_axis) = plt.subplots(1, 2, figsize=(12, 5))
    pca_axis.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        s=12,
        c="#94a3b8",
        alpha=0.35,
        linewidths=0,
        label="validated",
    )
    selected_plot = pca_axis.scatter(
        coordinates[selected, 0],
        coordinates[selected, 1],
        s=35,
        c=ranks,
        cmap="viridis",
        edgecolors="black",
        linewidths=0.25,
        label="FPS selected",
        zorder=3,
    )
    pca_axis.set_xlabel(f"PC1 ({explained[0] * 100.0:.1f}% variance)")
    pca_axis.set_ylabel(f"PC2 ({explained[1] * 100.0:.1f}% variance)")
    pca_axis.set_title(
        f"Relative-pose PCA: {len(selected)}/{len(features)} retained"
    )
    pca_axis.legend(loc="best")
    figure.colorbar(selected_plot, ax=pca_axis, label="FPS rank")

    sample_counts = np.arange(1, len(fps.coverage_radius_history) + 1)
    radius_axis.plot(
        sample_counts,
        fps.coverage_radius_history,
        color="#2563eb",
        marker="o" if len(sample_counts) <= 64 else None,
        markersize=3,
        linewidth=1.5,
    )
    if config.distance_threshold is not None:
        radius_axis.axhline(
            config.distance_threshold,
            color="#dc2626",
            linestyle="--",
            linewidth=1.2,
            label=f"threshold={config.distance_threshold:g}",
        )
        radius_axis.legend(loc="best")
    radius_axis.set_xlabel("Selected hypotheses")
    radius_axis.set_ylabel("Maximum nearest relative-pose distance")
    radius_axis.set_title("FPS coverage radius")
    radius_axis.grid(alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=config.visualization.figure_dpi)
    plt.close(figure)
    return {
        "feature_dimension": int(features.shape[1]),
        "explained_variance_ratio": explained.tolist(),
        "rotation_chart_reference_composite_rank": 0,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )


def compress_initial_archive(
    archive_dir: str | Path,
    optimization_plan_path: str | Path,
    config: ArchiveCompressionConfig | Mapping[str, Any],
) -> CompressionResult:
    """Compress a validated archive and persist records, report, and PCA figure."""
    compression_config = (
        config
        if isinstance(config, ArchiveCompressionConfig)
        else ArchiveCompressionConfig.from_mapping(config)
    )
    archive_dir = Path(archive_dir).expanduser().resolve()
    optimization_plan_path = Path(optimization_plan_path).expanduser().resolve()
    source_path = archive_dir / "validated_initial_archive.json"
    records, composite_ids, qualities, poses_by_record = _load_validated_records(
        source_path
    )
    optimization_plan = _load_json(optimization_plan_path)
    if not isinstance(optimization_plan, Mapping):
        raise ValueError("optimization plan must be a JSON mapping")
    edges = derive_relative_pose_edges(optimization_plan)
    translations, rotations = _relative_poses(poses_by_record, edges)
    fps = _farthest_point_sample(
        translations,
        rotations,
        qualities,
        composite_ids,
        compression_config,
    )

    selected_records = tuple(records[index] for index in fps.selected_indices)
    compressed_path = archive_dir / "compressed_initial_archive.json"
    report_path = archive_dir / "archive_compression_report.json"
    _write_json(compressed_path, selected_records)

    visualization_path: Path | None = None
    pca_metadata: dict[str, Any] | None = None
    if compression_config.visualization.enabled:
        visualization_path = (
            archive_dir / "visualization" / "archive_compression_pca.png"
        )
        pca_metadata = _render_visualization(
            visualization_path,
            translations,
            rotations,
            fps,
            compression_config,
        )

    selected_ids = composite_ids[np.asarray(fps.selected_indices, dtype=np.int64)]
    selections = []
    for rank, (index, insertion_distance, coverage_radius) in enumerate(
        zip(
            fps.selected_indices,
            fps.insertion_distances,
            fps.coverage_radius_history,
        )
    ):
        selections.append(
            {
                "rank": rank,
                "composite_id": int(composite_ids[index]),
                "quality": float(qualities[index]),
                "insertion_distance": insertion_distance,
                "coverage_radius_after_selection": coverage_radius,
            }
        )
    assignments = []
    selected_index_set = set(fps.selected_indices)
    for index, composite_id in enumerate(composite_ids):
        representative_rank = int(fps.nearest_selected_ranks[index])
        assignments.append(
            {
                "composite_id": int(composite_id),
                "representative_composite_id": int(
                    selected_ids[representative_rank]
                ),
                "distance": float(fps.nearest_distances[index]),
                "selected": index in selected_index_set,
            }
        )

    source_count = len(records)
    selected_count = len(selected_records)
    report: dict[str, Any] = {
        "schema_version": 1,
        "source_archive": str(source_path),
        "optimization_plan": str(optimization_plan_path),
        "settings": compression_config.to_dict(),
        "edges": [edge.to_dict() for edge in edges],
        "source_count": source_count,
        "selected_count": selected_count,
        "discarded_count": source_count - selected_count,
        "retained_fraction": selected_count / source_count,
        "reduction_fraction": 1.0 - selected_count / source_count,
        "termination_reason": fps.termination_reason,
        "final_covering_radius": float(np.max(fps.nearest_distances)),
        "coverage_radius_history": list(fps.coverage_radius_history),
        "selections": selections,
        "assignments": assignments,
        "visualization": (
            None
            if visualization_path is None
            else {
                "path": str(visualization_path),
                "pca": pca_metadata,
            }
        ),
    }
    _write_json(report_path, report)
    return CompressionResult(
        archive_dir=archive_dir,
        compressed_path=compressed_path,
        report_path=report_path,
        visualization_path=visualization_path,
        selected_records=selected_records,
        report=report,
    )


__all__ = [
    "ArchiveCompressionConfig",
    "CompressionResult",
    "RelativePoseEdge",
    "compress_initial_archive",
    "derive_relative_pose_edges",
    "relative_pose_distance",
    "select_pose_representatives",
]
