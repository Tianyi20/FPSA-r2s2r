"""Validated configuration for geometry-dataset generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class BatchConfig:
    hypotheses_per_pairing: int = 32
    max_geometries_per_epoch: int = 8
    stage_1_max_worlds: int = 4096
    stage_2_max_worlds: int = 2048
    final_max_worlds: int = 1024

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "BatchConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown batch fields: {sorted(unknown)}")
        output = cls(**values)
        for field in cls.__dataclass_fields__:
            _positive_int(getattr(output, field), f"batch.{field}")
        if output.stage_1_max_worlds < output.hypotheses_per_pairing:
            raise ValueError("stage_1_max_worlds is smaller than one pairing")
        if output.stage_2_max_worlds < output.hypotheses_per_pairing:
            raise ValueError("stage_2_max_worlds is smaller than one pairing")
        return output


@dataclass(frozen=True)
class DGEConfig:
    min_rounds: int = 5
    max_rounds: int = 20
    patience: int = 5
    top_k: int = 16
    min_delta: float = 0.05
    sigma: float = 0.01
    bound_slack: float = 0.1
    success_threshold: float = 0.8
    max_positive_branches_per_geometry: int = 8
    max_pool_size: int = 256

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "DGEConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown dge fields: {sorted(unknown)}")
        output = cls(**values)
        for field in (
            "min_rounds",
            "max_rounds",
            "patience",
            "top_k",
            "max_positive_branches_per_geometry",
            "max_pool_size",
        ):
            _positive_int(getattr(output, field), f"dge.{field}")
        if output.min_rounds > output.max_rounds:
            raise ValueError("dge.min_rounds cannot exceed dge.max_rounds")
        for field in ("min_delta", "sigma", "bound_slack", "success_threshold"):
            value = float(getattr(output, field))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"dge.{field} must be finite and non-negative")
        if output.sigma == 0.0:
            raise ValueError("dge.sigma must be positive")
        if not 0.0 < output.success_threshold <= 1.0:
            raise ValueError("dge.success_threshold must be in (0, 1]")
        return output


@dataclass(frozen=True)
class CoverageConfig:
    target_scenes: int = 500
    tree_attempt_tiers: tuple[int, ...] = (8, 16, 35)
    child_attempt_tiers: tuple[int, ...] = (4, 8, 16, 32)
    final_candidates_per_branch: int = 4
    dedup_distance_threshold: float = 0.05
    translation_scale: float = 0.02
    rotation_scale_deg: float = 15.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "CoverageConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown coverage fields: {sorted(unknown)}")
        if "tree_attempt_tiers" in values:
            values["tree_attempt_tiers"] = tuple(values["tree_attempt_tiers"])
        if "child_attempt_tiers" in values:
            values["child_attempt_tiers"] = tuple(values["child_attempt_tiers"])
        output = cls(**values)
        _positive_int(output.target_scenes, "coverage.target_scenes")
        _positive_int(
            output.final_candidates_per_branch,
            "coverage.final_candidates_per_branch",
        )
        for name, tiers in (
            ("tree_attempt_tiers", output.tree_attempt_tiers),
            ("child_attempt_tiers", output.child_attempt_tiers),
        ):
            if not tiers or any(_positive_int(value, name) < 1 for value in tiers):
                raise ValueError(f"coverage.{name} must be non-empty")
            if tuple(sorted(set(tiers))) != tiers:
                raise ValueError(f"coverage.{name} must be strictly increasing")
        for name in (
            "dedup_distance_threshold",
            "translation_scale",
            "rotation_scale_deg",
        ):
            value = float(getattr(output, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"coverage.{name} must be finite and positive")
        return output


@dataclass(frozen=True)
class ContactConfig:
    diagnostic_duration: float = 1.0
    stable_window: float = 0.2
    cluster_radius: float = 0.015
    cluster_normal_angle_deg: float = 55.0
    min_persistence_fraction: float = 0.20
    patch_radius: float = 0.015
    child_patch_radius: float = 0.015
    parent_patch_radius: float = 0.015
    global_patch_radius: float = 0.015
    child_global_patch_radius: float = 0.030
    parent_global_patch_radius: float = 0.060
    patch_normal_angle_deg: float = 35.0
    patch_global_normal_angle_deg: float = 60.0
    patch_curvature_weight: float = 1.0
    patch_curvature_scale_deg: float = 15.0
    child_global_patch_extent_fraction: float = 0.75
    parent_global_patch_extent_fraction: float = 0.75
    stretch_quantile: float = 0.90
    stretch_ratio_min: float = 0.50
    stretch_ratio_max: float = 2.50

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ContactConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown contacts fields: {sorted(unknown)}")
        output = cls(**values)
        nonnegative_fields = {
            "patch_curvature_weight",
            "child_global_patch_extent_fraction",
            "parent_global_patch_extent_fraction",
        }
        for field in cls.__dataclass_fields__:
            value = float(getattr(output, field))
            if not np.isfinite(value) or (
                value <= 0.0 and field not in nonnegative_fields
            ) or (field in nonnegative_fields and value < 0.0):
                raise ValueError(f"contacts.{field} has an invalid numeric value")
        if output.stable_window > output.diagnostic_duration:
            raise ValueError("contacts.stable_window cannot exceed diagnostic_duration")
        if output.min_persistence_fraction > 1.0:
            raise ValueError("contacts.min_persistence_fraction cannot exceed 1")
        if output.patch_normal_angle_deg > 180.0:
            raise ValueError("contacts.patch_normal_angle_deg cannot exceed 180")
        if output.patch_global_normal_angle_deg > 180.0:
            raise ValueError(
                "contacts.patch_global_normal_angle_deg cannot exceed 180"
            )
        if output.child_global_patch_radius < output.child_patch_radius:
            raise ValueError(
                "contacts.child_global_patch_radius cannot be smaller than "
                "child_patch_radius"
            )
        if output.parent_global_patch_radius < output.parent_patch_radius:
            raise ValueError(
                "contacts.parent_global_patch_radius cannot be smaller than "
                "parent_patch_radius"
            )
        if output.stretch_quantile > 1.0:
            raise ValueError("contacts.stretch_quantile cannot exceed 1")
        if output.stretch_ratio_min > output.stretch_ratio_max:
            raise ValueError(
                "contacts.stretch_ratio_min cannot exceed stretch_ratio_max"
            )
        return output


@dataclass(frozen=True)
class DatasetVisualizationConfig:
    """Read-only diagnostics for every optimizer and physics hypothesis set."""

    enabled: bool = False
    hypotheses: bool = True
    rollouts: bool = True
    final_validation: bool = True
    every_dge_round: bool = True
    strict: bool = False
    headless: bool = True
    video_fps: int = 20
    hypothesis_top_k: int = 32
    rollout_top_k: int = 32
    figure_dpi: int = 140
    mesh_face_limit: int = 2000

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any] | None
    ) -> "DatasetVisualizationConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"Unknown dataset visualization fields: {sorted(unknown)}"
            )
        output = cls(**values)
        for field in (
            "video_fps",
            "hypothesis_top_k",
            "rollout_top_k",
            "figure_dpi",
            "mesh_face_limit",
        ):
            _positive_int(
                getattr(output, field), f"dataset_generation.visualization.{field}"
            )
        if output.figure_dpi < 72:
            raise ValueError("visualization.figure_dpi must be at least 72")
        if output.mesh_face_limit < 100:
            raise ValueError("visualization.mesh_face_limit must be at least 100")
        return output


@dataclass(frozen=True)
class GeometryDatasetRuntimeConfig:
    seed: int
    bootstrap_duration: float
    final_duration: float
    batch: BatchConfig
    dge: DGEConfig
    coverage: CoverageConfig
    contacts: ContactConfig
    visualization: DatasetVisualizationConfig

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any]
    ) -> "GeometryDatasetRuntimeConfig":
        seed = int(data.get("seed", 42))
        bootstrap_duration = float(data.get("bootstrap_duration", 1.0))
        final_duration = float(data.get("final_duration", 10.0))
        if min(bootstrap_duration, final_duration) <= 0.0:
            raise ValueError("rollout durations must be positive")
        return cls(
            seed=seed,
            bootstrap_duration=bootstrap_duration,
            final_duration=final_duration,
            batch=BatchConfig.from_mapping(data.get("batch")),
            dge=DGEConfig.from_mapping(data.get("dge")),
            coverage=CoverageConfig.from_mapping(data.get("coverage")),
            contacts=ContactConfig.from_mapping(data.get("contacts")),
            visualization=DatasetVisualizationConfig.from_mapping(
                data.get("visualization")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
