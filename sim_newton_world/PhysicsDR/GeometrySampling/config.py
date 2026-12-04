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
    max_geometries_per_epoch: int = 8
    stage_1_max_worlds: int = 128
    stage_2_max_worlds: int = 128
    final_max_worlds: int = 128

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "BatchConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown batch fields: {sorted(unknown)}")
        output = cls(**values)
        for field in cls.__dataclass_fields__:
            _positive_int(getattr(output, field), f"batch.{field}")
        return output


@dataclass(frozen=True)
class DGEConfig:
    proposals_per_round: int = 32
    min_rounds: int = 1
    max_rounds: int = 5
    patience: int = 5
    top_k: int = 16
    min_delta: float = 0.05
    sigma: float = 0.01
    bound_slack: float = 0.1
    success_threshold: float = 0.8
    max_pool_size: int = 256

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "DGEConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown dge fields: {sorted(unknown)}")
        output = cls(**values)
        for field in (
            "proposals_per_round",
            "min_rounds",
            "max_rounds",
            "patience",
            "top_k",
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
    tree_attempt_tiers: tuple[int, ...] = (8, 16, 35)
    child_attempt_tiers: tuple[int, ...] = (4, 8, 16, 32)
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
            raise ValueError(f"Unknown dataset visualization fields: {sorted(unknown)}")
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
    quality_threshold: float
    bootstrap_duration: float
    final_duration: float
    batch: BatchConfig
    dge: DGEConfig
    coverage: CoverageConfig
    visualization: DatasetVisualizationConfig

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "GeometryDatasetRuntimeConfig":
        seed = int(data.get("seed", 42))
        bootstrap_duration = float(data.get("bootstrap_duration", 1.0))
        final_duration = float(data.get("final_duration", 10.0))
        quality = float(data.get("quality_threshold", 0.9))
        if not np.isfinite(quality) or not 0 <= quality < 1:
            raise ValueError("quality_threshold must be finite and in [0, 1)")
        if min(bootstrap_duration, final_duration) <= 0.0:
            raise ValueError("rollout durations must be positive")
        return cls(
            seed=seed,
            quality_threshold=float(data.get("quality_threshold", 0.9)),
            bootstrap_duration=bootstrap_duration,
            final_duration=final_duration,
            batch=BatchConfig.from_mapping(data.get("batch")),
            dge=DGEConfig.from_mapping(data.get("dge")),
            coverage=CoverageConfig.from_mapping(data.get("coverage")),
            visualization=DatasetVisualizationConfig.from_mapping(
                data.get("visualization")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
