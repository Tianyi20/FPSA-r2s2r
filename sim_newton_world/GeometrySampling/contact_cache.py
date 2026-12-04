"""Reusable source-contact traces keyed by archive seed and source geometry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim_newton_world.PhysicsDR.core import ObjectAsset
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.PoseTransfer.contact_trace import trace_contacts
from sim_newton_world.PoseTransfer.contacts import (
    ContactCluster,
    SurfaceAnchor,
    TopologyMesh,
    attach_surface_anchors,
    cluster_contacts,
)

from .config import ContactConfig
from .models import ArchiveSeed


def contact_cache_key(
    seeds: Sequence[ArchiveSeed],
    assets: Mapping[str, ObjectAsset],
    config: ContactConfig,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"geometry-source-contact-cache-v3-joint-node")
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


def _anchor_from_dict(data: Mapping[str, Any]) -> SurfaceAnchor:
    return SurfaceAnchor(
        object_name=str(data["object_name"]),
        face_id=int(data["face_id"]),
        barycentric=np.asarray(data["barycentric"], dtype=np.float64),
        local_point=np.asarray(data["local_point"], dtype=np.float64),
        local_normal=np.asarray(data["local_normal"], dtype=np.float64),
        patch_face_ids=tuple(int(value) for value in data["patch_face_ids"]),
        mapping_distance=float(data["mapping_distance"]),
        global_patch_face_ids=tuple(
            int(value)
            for value in data.get("global_patch_face_ids", data["patch_face_ids"])
        ),
        is_plane=bool(data.get("is_plane", False)),
        patch_radius=float(data.get("patch_radius", 0.015)),
        global_patch_radius=float(
            data.get("global_patch_radius", data.get("patch_radius", 0.015))
        ),
        patch_normal_angle_deg=float(data.get("patch_normal_angle_deg", 35.0)),
        patch_global_normal_angle_deg=float(
            data.get("patch_global_normal_angle_deg", 60.0)
        ),
        patch_curvature_weight=float(data.get("patch_curvature_weight", 1.0)),
        patch_curvature_scale_deg=float(
            data.get("patch_curvature_scale_deg", 15.0)
        ),
        global_patch_extent_fraction=float(
            data.get("global_patch_extent_fraction", 0.0)
        ),
        stretch_quantile=float(data.get("stretch_quantile", 0.90)),
        stretch_ratio_min=float(data.get("stretch_ratio_min", 0.50)),
        stretch_ratio_max=float(data.get("stretch_ratio_max", 2.50)),
        fpsa_local_stretch=float(data.get("fpsa_local_stretch", 1.0)),
        fpsa_global_stretch=float(data.get("fpsa_global_stretch", 1.0)),
    )


def _cluster_from_dict(data: Mapping[str, Any]) -> ContactCluster:
    return ContactCluster(
        cluster_id=int(data["cluster_id"]),
        child=str(data["child"]),
        parent=str(data["parent"]),
        position=np.asarray(data["position"], dtype=np.float64),
        normal_child_to_parent=np.asarray(
            data["normal_child_to_parent"], dtype=np.float64
        ),
        mean_distance=float(data["mean_distance"]),
        max_penetration=float(data["max_penetration"]),
        mean_normal_force=(
            None
            if data.get("mean_normal_force") is None
            else float(data["mean_normal_force"])
        ),
        max_normal_force=(
            None
            if data.get("max_normal_force") is None
            else float(data["max_normal_force"])
        ),
        accumulated_normal_impulse=(
            None
            if data.get("accumulated_normal_impulse") is None
            else float(data["accumulated_normal_impulse"])
        ),
        persistence_steps=int(data["persistence_steps"]),
        persistence_fraction=float(data["persistence_fraction"]),
        sample_count=int(data["sample_count"]),
        contact_positions=(
            None if data.get("contact_positions") is None
            else np.asarray(data["contact_positions"], dtype=np.float64)
        ),
        contact_normals=(
            None if data.get("contact_normals") is None
            else np.asarray(data["contact_normals"], dtype=np.float64)
        ),
        child_anchor=_anchor_from_dict(data["child_anchor"]),
        parent_anchor=_anchor_from_dict(data["parent_anchor"]),
    )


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
                value, child=child, parent=parent,
                normal_child_to_parent=-value.normal_child_to_parent,
                contact_normals=(None if value.contact_normals is None else -value.contact_normals),
                child_anchor=value.parent_anchor, parent_anchor=value.child_anchor,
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
    def __init__(
        self, cache_key: str, entries: Mapping[int, SourceContactEntry]
    ) -> None:
        self.cache_key = str(cache_key)
        self.entries = dict(entries)

    def __getitem__(self, seed_id: int) -> SourceContactEntry:
        return self.entries[int(seed_id)]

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
            samples = tuple(
                sample for sample in trace.samples if sample.input_index == input_index
            )
            source_poses = {
                name: pose.copy()
                for name, pose in trace.final_poses[input_index].items()
            }
            clusters = {}
            for child, parent in required_pairs:
                values = cluster_contacts(
                    samples,
                    child=child,
                    parent=parent,
                    sampled_steps=trace.sampled_steps,
                    radius=config.cluster_radius,
                    normal_angle_deg=config.cluster_normal_angle_deg,
                    min_persistence_fraction=config.min_persistence_fraction,
                )
                anchored = attach_surface_anchors(
                    values,
                    source_meshes,
                    source_poses,
                    patch_radius=config.patch_radius,
                    child_patch_radius=config.child_patch_radius,
                    parent_patch_radius=config.parent_patch_radius,
                    global_patch_radius=config.global_patch_radius,
                    child_global_patch_radius=config.child_global_patch_radius,
                    parent_global_patch_radius=config.parent_global_patch_radius,
                    patch_normal_angle_deg=config.patch_normal_angle_deg,
                    patch_global_normal_angle_deg=(
                        config.patch_global_normal_angle_deg
                    ),
                    patch_curvature_weight=config.patch_curvature_weight,
                    patch_curvature_scale_deg=config.patch_curvature_scale_deg,
                    child_global_patch_extent_fraction=(
                        config.child_global_patch_extent_fraction
                    ),
                    parent_global_patch_extent_fraction=(
                        config.parent_global_patch_extent_fraction
                    ),
                    stretch_quantile=config.stretch_quantile,
                    stretch_ratio_min=config.stretch_ratio_min,
                    stretch_ratio_max=config.stretch_ratio_max,
                )
                clusters[f"{child}->{parent}"] = tuple(anchored)
            entries[seed.seed_id] = SourceContactEntry(
                seed.seed_id, source_poses, clusters
            )
        return cls(contact_cache_key(seeds, assets, config), entries)

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 3,
            "cache_key": self.cache_key,
            "entries": [self.entries[key].to_dict() for key in sorted(self.entries)],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(
        cls, path: str | Path, *, expected_key: str | None = None
    ) -> "SourceContactCache":
        path = Path(path).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("version", -1)) != 3:
            raise ValueError(f"Unsupported contact cache version: {path}")
        cache_key = str(payload["cache_key"])
        if expected_key is not None and cache_key != expected_key:
            raise ValueError("Source contact cache does not match seeds/assets/config")
        entries = {}
        for raw in payload["entries"]:
            entry = SourceContactEntry(
                seed_id=int(raw["seed_id"]),
                source_poses={
                    str(name): np.asarray(pose, dtype=np.float64)
                    for name, pose in raw["source_poses"].items()
                },
                clusters={
                    str(name): tuple(_cluster_from_dict(value) for value in values)
                    for name, values in raw["clusters"].items()
                },
            )
            entries[entry.seed_id] = entry
        return cls(cache_key, entries)
