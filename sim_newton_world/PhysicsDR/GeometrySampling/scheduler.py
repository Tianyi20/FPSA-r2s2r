"""Coverage-first scheduling and geometry-aware dataset admission."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Generic, Iterable, Sequence, TypeVar

import numpy as np


from .catalog import GeometrySampleRef
from .models import CoverageRecord


T = TypeVar("T")


def farthest_point_order(
    descriptors: Sequence[Sequence[float]],
    *,
    first_index: int = 0,
) -> tuple[int, ...]:
    """Return deterministic FPS order for a small descriptor collection."""
    if not descriptors:
        return ()
    values = np.asarray(descriptors, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("descriptors must form a finite 2D array")
    if not 0 <= first_index < len(values):
        raise IndexError(first_index)
    selected = [int(first_index)]
    nearest = np.linalg.norm(values - values[first_index], axis=1)
    nearest[first_index] = -np.inf
    while len(selected) < len(values):
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(values - values[index], axis=1))
        nearest[selected] = -np.inf
    return tuple(selected)


def padded_descriptors(
    descriptors: Sequence[Sequence[float]],
) -> np.ndarray:
    """Pad heterogeneous FPSA descriptor dimensions for global prioritization."""
    width = max((len(value) for value in descriptors), default=0)
    output = np.zeros((len(descriptors), width), dtype=np.float64)
    for index, descriptor in enumerate(descriptors):
        output[index, : len(descriptor)] = descriptor
    return output


class AdaptiveCoverageScheduler:
    """Track per-mesh progress and expose coverage-first geometry ordering."""

    STATUS_PRIORITY = {
        "untried": 0,
        "positive_pending": 1,
        "attempted": 2,
        "success": 3,
        "exhausted": 4,
    }

    def __init__(self, samples: Iterable[GeometrySampleRef]) -> None:
        references = tuple(samples)
        if not references:
            raise ValueError("Coverage scheduler needs at least one geometry")
        if len({sample.key for sample in references}) != len(references):
            raise ValueError("Geometry sample keys must be unique")
        self.references = {sample.key: sample for sample in references}
        self.records = {
            sample.key: CoverageRecord(sample.key, sample.object_name)
            for sample in references
        }

    def ordered_samples(self) -> tuple[GeometrySampleRef, ...]:
        samples = tuple(self.references.values())
        descriptors = padded_descriptors([sample.descriptor for sample in samples])
        centroid = np.mean(descriptors, axis=0) if descriptors.size else np.empty(0)
        distances = (
            np.linalg.norm(descriptors - centroid, axis=1)
            if descriptors.size
            else np.zeros(len(samples))
        )
        order = sorted(
            range(len(samples)),
            key=lambda index: (
                self.STATUS_PRIORITY[self.records[samples[index].key].status],
                self.records[samples[index].key].final_scenes,
                self.records[samples[index].key].attempts,
                -float(distances[index]),
                samples[index].sample_id
                if samples[index].sample_id is not None
                else -1,
            ),
        )
        return tuple(samples[index] for index in order)

    def unresolved(self) -> tuple[GeometrySampleRef, ...]:
        return tuple(
            sample
            for sample in self.ordered_samples()
            if self.records[sample.key].status not in {"success", "exhausted"}
        )

    def record_attempt(self, key: str, *, positive: bool = False) -> None:
        record = self.records[key]
        record.attempts += 1
        if positive:
            record.positive_bootstraps += 1
        record.update_status()

    def record_refinement(self, key: str) -> None:
        record = self.records[key]
        record.refinements += 1
        record.update_status()

    def record_scene(self, key: str) -> None:
        record = self.records[key]
        record.final_scenes += 1
        record.update_status()

    def exhaust(self, key: str, reason: str) -> None:
        self.records[key].exhaust(reason)

    def coverage_resolved(self) -> bool:
        return all(
            record.status in {"success", "exhausted"}
            for record in self.records.values()
        )

    def to_dict(self) -> dict[str, dict]:
        return {key: record.to_dict() for key, record in self.records.items()}


@dataclass(frozen=True)
class GeometryEpoch(Generic[T]):
    epoch_id: int
    geometry_keys: tuple[str, ...]
    pairings: tuple[T, ...]

    @property
    def pairing_count(self) -> int:
        return len(self.pairings)


def pack_geometry_epochs(
    pairings: Sequence[T],
    *,
    geometry_key: Callable[[T], str],
    max_geometries: int,
    max_worlds: int,
    worlds_per_pairing: int,
) -> tuple[GeometryEpoch[T], ...]:
    """Pack whole pairing blocks without building a geometry Cartesian product."""
    if min(max_geometries, max_worlds, worlds_per_pairing) < 1:
        raise ValueError("Epoch limits must be positive")
    capacity = max_worlds // worlds_per_pairing
    if capacity < 1:
        raise ValueError("max_worlds cannot fit one pairing")
    grouped: dict[str, list[T]] = defaultdict(list)
    key_order = []
    for pairing in pairings:
        key = geometry_key(pairing)
        if key not in grouped:
            key_order.append(key)
        grouped[key].append(pairing)
    epochs: list[GeometryEpoch[T]] = []
    current: list[T] = []
    current_keys: list[str] = []

    def flush() -> None:
        if current:
            epochs.append(
                GeometryEpoch(len(epochs), tuple(current_keys), tuple(current))
            )
            current.clear()
            current_keys.clear()

    for key in key_order:
        pending = grouped[key]
        while pending:
            if key not in current_keys and len(current_keys) >= max_geometries:
                flush()
            remaining = capacity - len(current)
            if remaining == 0:
                flush()
                continue
            if key not in current_keys:
                current_keys.append(key)
            take = min(remaining, len(pending))
            current.extend(pending[:take])
            del pending[:take]
            if len(current) == capacity:
                flush()
    flush()
    return tuple(epochs)


from .selection import (
    GeometryAwareDeduplicator as GeometryAwareDeduplicator,
    relative_scene_distance as relative_scene_distance,
)
