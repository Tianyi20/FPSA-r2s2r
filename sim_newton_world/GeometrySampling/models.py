"""Serializable runtime models for geometry-dataset sampling."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np

from sim_newton_world.PhysicsDR.core import WorldHypothesis

from .catalog import GeometrySampleRef


def hypothesis_poses_to_dict(hypothesis: WorldHypothesis) -> dict[str, Any]:
    return {
        "poses": {name: pose.tolist() for name, pose in hypothesis.poses.items()},
        "runtime_geometry_signatures": {
            name: geometry.signature for name, geometry in hypothesis.geometries.items()
        },
    }


def hypothesis_from_poses(data: Mapping[str, Any]) -> WorldHypothesis:
    return WorldHypothesis(
        poses={
            str(name): np.asarray(pose, dtype=np.float64)
            for name, pose in data["poses"].items()
        }
    )


@dataclass(frozen=True)
class StageGeometryCandidate:
    stage_index: int
    samples: Mapping[str, GeometrySampleRef]

    @property
    def key(self) -> str:
        values = ",".join(
            f"{name}={sample.key}" for name, sample in sorted(self.samples.items())
        )
        return f"stage-{self.stage_index}:{values}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_index": self.stage_index,
            "samples": {
                name: sample.to_dict() for name, sample in self.samples.items()
            },
        }


@dataclass(frozen=True)
class BranchLineage:
    source_seed_id: int
    stage_index: int
    geometry_keys: Mapping[str, str]
    optimizer_candidate_ids: Mapping[str, int] = field(default_factory=dict)
    parent_branch_id: str | None = None
    dge_round: int = 0
    padded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchiveSeed:
    seed_id: int
    hypothesis: WorldHypothesis
    quality: float
    descriptor: tuple[float, ...]


@dataclass
class PhysicsSnapshot:
    quality: float
    motion_cost: float
    drift_cost: float
    max_penetration: float
    required_contacts: Mapping[str, bool]
    forbidden_contact_detected: bool

    @property
    def positive(self) -> bool:
        return bool(np.isfinite(self.quality) and self.quality > 0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageBranch:
    branch_id: str
    stage_index: int
    source_seed_id: int
    hypothesis: WorldHypothesis
    geometry_keys: dict[str, str]
    lineage: BranchLineage
    bootstrap: PhysicsSnapshot | None = None
    best: PhysicsSnapshot | None = None
    dge_rounds: int = 0

    @property
    def quality(self) -> float:
        return 0.0 if self.best is None else float(self.best.quality)

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "stage_index": self.stage_index,
            "source_seed_id": self.source_seed_id,
            "hypothesis": hypothesis_poses_to_dict(self.hypothesis),
            "geometry_keys": dict(self.geometry_keys),
            "lineage": self.lineage.to_dict(),
            "bootstrap": None if self.bootstrap is None else self.bootstrap.to_dict(),
            "best": None if self.best is None else self.best.to_dict(),
            "dge_rounds": self.dge_rounds,
        }


@dataclass(frozen=True)
class FailureRecord:
    phase: str
    reason: str
    source_seed_id: int | None
    geometry_keys: Mapping[str, str]
    parent_branch_id: str | None = None
    optimizer_status: str | None = None
    bootstrap_best: float | None = None
    dge_best: float | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CoverageRecord:
    geometry_key: str
    object_name: str
    attempts: int = 0
    positive_bootstraps: int = 0
    refinements: int = 0
    final_scenes: int = 0
    status: str = "untried"
    exhaustion_reason: str | None = None

    def update_status(self) -> None:
        if self.final_scenes > 0:
            self.status = "success"
        elif self.status != "exhausted" and self.positive_bootstraps > 0:
            self.status = "positive_pending"
        elif self.status != "exhausted" and self.attempts > 0:
            self.status = "attempted"

    def exhaust(self, reason: str) -> None:
        if self.final_scenes:
            raise ValueError("A successful geometry cannot be exhausted")
        self.status = "exhausted"
        self.exhaustion_reason = reason

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SceneRecord:
    scene_id: int
    hypothesis: WorldHypothesis
    geometry_keys: Mapping[str, str]
    lineage: BranchLineage
    validation: PhysicsSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "hypothesis": hypothesis_poses_to_dict(self.hypothesis),
            "geometry_keys": dict(self.geometry_keys),
            "lineage": self.lineage.to_dict(),
            "validation": self.validation.to_dict(),
        }

