"""Reusable source-contact traces keyed by archive seed and source geometry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from sim_newton_world.PhysicsDR.core import ObjectAsset
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.PhysicsDR.PoseTransfer.contact_trace import trace_contacts
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import (
    ContactCluster,
    TopologyMesh,
)

from .config import ContactConfig
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..GeometrySampling.models import ArchiveSeed


def contact_cache_key(
    seeds: Sequence[ArchiveSeed],
    assets: Mapping[str, ObjectAsset],
    config: ContactConfig,
) -> str:
    digest = hashlib.sha256()
    for seed in seeds:
        digest.update(str(seed.seed_id).encode("ascii"))
        for name, pose in sorted(seed.hypothesis.poses.items()):
            digest.update(name.encode("utf-8"))
            digest.update(np.asarray(pose, dtype=np.float64).tobytes())
    for name, asset in sorted(assets.items()):
        digest.update(name.encode("utf-8"))
        digest.update(asset.geometry_signature.encode("ascii"))
    digest.update(json.dumps(config.__dict__, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceContactEntry:
    seed_id: int
    source_poses: Mapping[str, np.ndarray]
    clusters: Mapping[str, tuple[ContactCluster, ...]]

    def pair(self, child: str, parent: str) -> tuple[ContactCluster, ...]:
        key = f"{child}->{parent}"
        if key in self.clusters:
            return self.clusters[key]
        return tuple(
            replace(
                value,
                child=child,
                parent=parent,
                normal_child_to_parent=-value.normal_child_to_parent,
                contact_normals=(
                    None if value.contact_normals is None else -value.contact_normals
                ),
                child_anchor=value.parent_anchor,
                parent_anchor=value.child_anchor,
            )
            for value in self.clusters.get(f"{parent}->{child}", ())
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "source_poses": {
                name: pose.tolist() for name, pose in self.source_poses.items()
            },
            "clusters": {
                name: [cluster.to_dict() for cluster in clusters]
                for name, clusters in self.clusters.items()
            },
        }


class SourceContactCache:
    def __init__(self, entries: Mapping[int, SourceContactEntry]) -> None:
        self.entries = dict(entries)

    def __getitem__(self, seed_id: int) -> SourceContactEntry:
        return self.entries[int(seed_id)]

    @classmethod
    def prepare(
        cls, *, evaluator, seeds, assets, object_names, required_pairs, config, cache
    ):
        from dataclasses import asdict

        physics = json.dumps(
            {
                "solver": asdict(evaluator.solver_config),
                "shape": asdict(evaluator.shape_config),
                "pairs": required_pairs,
            },
            sort_keys=True,
            default=str,
        )
        entries, missing = {}, []
        for seed in seeds:
            key = (contact_cache_key([seed], assets, config), physics)
            if key in cache:
                entries[seed.seed_id] = cache[key]
            else:
                missing.append((seed, key))
        for start in range(0, len(missing), 32):
            chunk = missing[start : start + 32]
            built = cls.build(
                evaluator=evaluator,
                seeds=[x[0] for x in chunk],
                assets=assets,
                object_names=object_names,
                required_pairs=required_pairs,
                config=config,
            )
            for seed, key in chunk:
                cache[key] = entries[seed.seed_id] = built[seed.seed_id]
        return cls(entries)

    @classmethod
    def build(
        cls,
        *,
        evaluator: NewtonBatchEvaluator,
        seeds: Sequence[ArchiveSeed],
        object_names: Sequence[str],
        required_pairs: Sequence[tuple[str, str]],
        assets: Mapping[str, ObjectAsset],
        config: ContactConfig,
    ) -> "SourceContactCache":
        if not seeds:
            raise ValueError("Cannot build a contact cache without archive seeds")
        source_meshes = {
            name: TopologyMesh.load(name, assets[name].source_path, assets[name].scale)
            for name in object_names
        }
        trace = trace_contacts(
            evaluator,
            [seed.hypothesis for seed in seeds],
            object_names,
            duration=config.diagnostic_duration,
            stable_window=config.stable_window,
            contact_pairs=required_pairs,
        )
        entries: dict[int, SourceContactEntry] = {}
        for input_index, seed in enumerate(seeds):
            source_poses = {
                name: pose.copy()
                for name, pose in trace.final_poses[input_index].items()
            }
            from .engine import _source_clusters

            clusters = _source_clusters(
                trace,
                source_meshes,
                config.__dict__,
                required_pairs,
                input_index=input_index,
            )
            entries[seed.seed_id] = SourceContactEntry(
                seed.seed_id, source_poses, clusters
            )
        return cls(entries)
