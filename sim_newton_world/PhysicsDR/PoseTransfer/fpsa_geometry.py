"""Load topology-preserving FPSA meshes into PhysicsDR geometry objects."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import trimesh

from sim_newton_world.PhysicsDR.core import MeshCatalog, ObjectAsset

from .contacts import TopologyMesh


@dataclass(frozen=True)
class FPSASample:
    object_name: str
    sample_id: int
    sample_name: str
    obj_path: Path
    coacd_path: Path
    meta_path: Path


def load_fpsa_sample(base_asset: ObjectAsset, sample_id: int) -> FPSASample:
    object_dir = Path(base_asset.source_path).parent
    manifest_path = object_dir / "fpsa_aug_outputs" / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    for line in manifest_path.open(encoding="utf-8"):
        record = json.loads(line)
        if int(record.get("sample_id", -1)) != sample_id:
            continue
        if not record.get("ok", False):
            raise RuntimeError(
                f"FPSA sample {base_asset.name}:{sample_id} failed: "
                f"{record.get('error', 'unknown error')}"
            )
        return FPSASample(
            object_name=base_asset.name,
            sample_id=sample_id,
            sample_name=str(record["sample_name"]),
            obj_path=Path(record["obj_path"]).expanduser().resolve(),
            coacd_path=Path(record["coacd_path"]).expanduser().resolve(),
            meta_path=Path(record["meta_path"]).expanduser().resolve(),
        )
    raise KeyError(f"No FPSA sample {sample_id} for {base_asset.name}")


def build_fpsa_asset(
    catalog: MeshCatalog, base_asset: ObjectAsset, sample: FPSASample
) -> ObjectAsset:
    if sample.object_name != base_asset.name:
        raise ValueError("FPSA sample and base asset names differ")
    mesh = trimesh.load(sample.obj_path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a triangle mesh at {sample.obj_path}")
    expected_coacd = sample.obj_path.with_name(f"{sample.obj_path.stem}_coacd.obj")
    if sample.coacd_path != expected_coacd:
        raise ValueError(
            f"FPSA CoACD path must be {expected_coacd}, got {sample.coacd_path}"
        )
    if not sample.coacd_path.is_file():
        raise FileNotFoundError(sample.coacd_path)
    return catalog._build_asset(
        base_asset.name,
        mesh,
        source_path=sample.obj_path,
        parameter_path=Path(base_asset.parameter_path),
        scale=base_asset.scale,
        translation=base_asset.translation,
        rotation_wxyz=base_asset.rotation_wxyz,
        pose_frame=base_asset.pose_frame,
        local_frame_convention=base_asset.local_frame_convention,
    )


def geometry_pair(
    catalog: MeshCatalog,
    base_assets: Mapping[str, ObjectAsset],
    sample_ids: Mapping[str, int] | None,
) -> tuple[
    dict[str, ObjectAsset],
    dict[str, TopologyMesh],
    dict[str, TopologyMesh],
    dict[str, FPSASample],
]:
    """Return target assets plus source/target correspondence meshes."""
    sample_ids = dict(sample_ids or {})
    target_assets: dict[str, ObjectAsset] = {}
    source_meshes: dict[str, TopologyMesh] = {}
    target_meshes: dict[str, TopologyMesh] = {}
    samples: dict[str, FPSASample] = {}
    for name, base_asset in base_assets.items():
        source_mesh = TopologyMesh.load(name, base_asset.source_path, base_asset.scale)
        source_meshes[name] = source_mesh
        if name not in sample_ids:
            target_assets[name] = base_asset
            target_meshes[name] = source_mesh
            continue
        sample = load_fpsa_sample(base_asset, int(sample_ids[name]))
        target_asset = build_fpsa_asset(catalog, base_asset, sample)
        target_mesh = TopologyMesh.load(name, sample.obj_path, base_asset.scale)
        source_mesh.assert_correspondence(target_mesh)
        target_assets[name] = target_asset
        target_meshes[name] = target_mesh
        samples[name] = sample
    return target_assets, source_meshes, target_meshes, samples
