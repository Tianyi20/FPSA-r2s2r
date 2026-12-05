"""Mixed-geometry batch packing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Generic, Sequence, TypeVar

T = TypeVar("T")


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
