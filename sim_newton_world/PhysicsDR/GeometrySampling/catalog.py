"""Reusable, manifest-backed geometry randomization catalogs.

The catalog is intentionally independent of CupOnRack.  Dataset-specific object
names and FPSA manifest locations are supplied by configuration, while loaded
``ObjectAsset`` instances remain compatible with PhysicsDR's existing geometry
override mechanism.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import yaml

from sim_newton_world.PhysicsDR.core import MeshCatalog, ObjectAsset
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import TopologyMesh
from sim_newton_world.PhysicsDR.PoseTransfer.fpsa_geometry import (
    FPSASample,
    build_fpsa_asset,
)


def _resolve_record_path(value: str, manifest_path: Path) -> Path:
    """Resolve a manifest path, including manifests moved with their dataset."""
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    local = manifest_path.parent / candidate.name
    if local.is_file():
        return local.resolve()
    # FPSA files normally live one directory below the manifest.
    matches = tuple(manifest_path.parent.glob(f"*/{candidate.name}"))
    if len(matches) == 1:
        return matches[0].resolve()
    return candidate.resolve()


def _normalized_descriptor(meta: Mapping[str, Any]) -> tuple[float, ...]:
    indices = tuple(int(value) for value in meta.get("grid_indices", ()))
    counts = tuple(int(value) for value in meta.get("grid_counts", ()))
    if len(indices) != len(counts):
        raise ValueError("FPSA grid_indices and grid_counts must have equal length")
    if any(count < 1 for count in counts):
        raise ValueError("FPSA grid_counts must be positive")
    return tuple(
        0.0 if count == 1 else index / (count - 1)
        for index, count in zip(indices, counts)
    )


@dataclass(frozen=True)
class GeometrySampleRef:
    """Lightweight, serializable reference to one geometry realization."""

    dataset: str
    object_name: str
    sample_id: int | None
    sample_name: str
    manifest_path: Path | None
    obj_path: Path
    coacd_path: Path
    meta_path: Path | None
    geometry_signature: str
    descriptor: tuple[float, ...] = ()
    label: str = "identity"
    identity: bool = False

    @property
    def key(self) -> str:
        sample = "identity" if self.sample_id is None else str(self.sample_id)
        return f"{self.dataset}:{self.object_name}:{sample}:{self.geometry_signature}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "object_name": self.object_name,
            "sample_id": self.sample_id,
            "sample_name": self.sample_name,
            "manifest_path": (
                None if self.manifest_path is None else str(self.manifest_path)
            ),
            "obj_path": str(self.obj_path),
            "coacd_path": str(self.coacd_path),
            "meta_path": None if self.meta_path is None else str(self.meta_path),
            "geometry_signature": self.geometry_signature,
            "descriptor": list(self.descriptor),
            "label": self.label,
            "identity": self.identity,
        }


@dataclass(frozen=True)
class LoadedGeometrySample:
    reference: GeometrySampleRef
    asset: ObjectAsset
    topology_mesh: TopologyMesh

    @property
    def runtime_geometry_signature(self) -> str:
        return self.asset.geometry_signature


class GeometryCatalog(Protocol):
    """Dataset-agnostic geometry catalog contract."""

    def list_samples(self, object_name: str) -> tuple[GeometrySampleRef, ...]: ...

    def identity(self, object_name: str) -> GeometrySampleRef: ...

    def load(self, reference: GeometrySampleRef) -> LoadedGeometrySample: ...


class FPSAGeometryCatalog:
    """Lazy FPSA catalog backed by one manifest per randomized object."""

    def __init__(
        self,
        *,
        dataset: str,
        mesh_catalog: MeshCatalog,
        base_assets: Mapping[str, ObjectAsset],
        manifest_paths: Mapping[str, str | Path],
    ) -> None:
        if not dataset:
            raise ValueError("dataset must be non-empty")
        self.dataset = str(dataset)
        self.mesh_catalog = mesh_catalog
        self.base_assets = dict(base_assets)
        self.manifest_paths = {
            name: Path(path).expanduser().resolve()
            for name, path in manifest_paths.items()
        }
        unknown = set(self.manifest_paths) - set(self.base_assets)
        if unknown:
            raise ValueError(
                f"FPSA manifests reference unknown objects: {sorted(unknown)}"
            )
        self._references: dict[str, tuple[GeometrySampleRef, ...]] = {}
        self._loaded: dict[str, LoadedGeometrySample] = {}
        self._source_topologies: dict[str, TopologyMesh] = {}

    def object_names(self) -> tuple[str, ...]:
        return tuple(self.base_assets)

    def list_samples(self, object_name: str) -> tuple[GeometrySampleRef, ...]:
        if object_name not in self.base_assets:
            raise KeyError(object_name)
        if object_name not in self.manifest_paths:
            return (self.identity(object_name),)
        cached = self._references.get(object_name)
        if cached is not None:
            return cached
        manifest_path = self.manifest_paths[object_name]
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        references = []
        seen_ids: set[int] = set()
        for line_number, line in enumerate(
            manifest_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if not bool(record.get("ok", False)):
                continue
            sample_id = int(record["sample_id"])
            if sample_id in seen_ids:
                raise ValueError(
                    f"{manifest_path}:{line_number}: duplicate sample_id={sample_id}"
                )
            seen_ids.add(sample_id)
            obj_path = _resolve_record_path(str(record["obj_path"]), manifest_path)
            coacd_path = _resolve_record_path(str(record["coacd_path"]), manifest_path)
            meta_path = _resolve_record_path(str(record["meta_path"]), manifest_path)
            for required in (obj_path, coacd_path, meta_path):
                if not required.is_file():
                    raise FileNotFoundError(required)
            metadata = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            if not isinstance(metadata, Mapping):
                raise ValueError(f"FPSA metadata must be a mapping: {meta_path}")
            digest = hashlib.sha256()
            digest.update(self.dataset.encode("utf-8"))
            digest.update(object_name.encode("utf-8"))
            digest.update(json.dumps(record, sort_keys=True).encode("utf-8"))
            digest.update(meta_path.read_bytes())
            references.append(
                GeometrySampleRef(
                    dataset=self.dataset,
                    object_name=object_name,
                    sample_id=sample_id,
                    sample_name=str(record["sample_name"]),
                    manifest_path=manifest_path,
                    obj_path=obj_path,
                    coacd_path=coacd_path,
                    meta_path=meta_path,
                    geometry_signature=digest.hexdigest(),
                    descriptor=_normalized_descriptor(metadata),
                    label=str(record.get("label", metadata.get("label", "fpsa"))),
                    identity=False,
                )
            )
        if not references:
            raise ValueError(f"No valid FPSA samples in {manifest_path}")
        references.sort(key=lambda value: int(value.sample_id))
        result = tuple(references)
        self._references[object_name] = result
        return result

    def identity(self, object_name: str) -> GeometrySampleRef:
        try:
            asset = self.base_assets[object_name]
        except KeyError as exc:
            raise KeyError(object_name) from exc
        return GeometrySampleRef(
            dataset=self.dataset,
            object_name=object_name,
            sample_id=None,
            sample_name="identity",
            manifest_path=None,
            obj_path=Path(asset.source_path).resolve(),
            coacd_path=Path(asset.coacd_path).resolve(),
            meta_path=None,
            geometry_signature=asset.geometry_signature,
            descriptor=(),
            label="identity",
            identity=True,
        )

    def load(self, reference: GeometrySampleRef) -> LoadedGeometrySample:
        if reference.dataset != self.dataset:
            raise ValueError(
                f"Geometry dataset mismatch: {reference.dataset!r} != {self.dataset!r}"
            )
        if reference.object_name not in self.base_assets:
            raise KeyError(reference.object_name)
        cached = self._loaded.get(reference.key)
        if cached is not None:
            return cached
        base_asset = self.base_assets[reference.object_name]
        if reference.identity:
            asset = base_asset
        else:
            if reference.sample_id is None:
                raise ValueError("A non-identity FPSA reference needs sample_id")
            sample = FPSASample(
                object_name=reference.object_name,
                sample_id=reference.sample_id,
                sample_name=reference.sample_name,
                obj_path=reference.obj_path,
                coacd_path=reference.coacd_path,
                meta_path=reference.meta_path or reference.obj_path,
            )
            asset = build_fpsa_asset(self.mesh_catalog, base_asset, sample)
        topology = TopologyMesh.load(
            reference.object_name, reference.obj_path, base_asset.scale
        )
        source_topology = self._source_topologies.get(reference.object_name)
        if source_topology is None:
            source_topology = TopologyMesh.load(
                reference.object_name, base_asset.source_path, base_asset.scale
            )
            self._source_topologies[reference.object_name] = source_topology
        source_topology.assert_correspondence(topology)
        loaded = LoadedGeometrySample(reference, asset, topology)
        self._loaded[reference.key] = loaded
        return loaded

    def preload(
        self, references: Sequence[GeometrySampleRef]
    ) -> tuple[LoadedGeometrySample, ...]:
        return tuple(self.load(reference) for reference in references)

    def manifest_snapshot(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "objects": {
                name: [sample.to_dict() for sample in self.list_samples(name)]
                for name in self.base_assets
            },
        }
