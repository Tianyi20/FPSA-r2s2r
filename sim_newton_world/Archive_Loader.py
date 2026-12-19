"""Read-only replay of GeometrySampling archives using PhysicsDR asset loaders."""

from pathlib import Path
import json
import copy
import numpy as np
import newton
import warp as wp
from scipy.spatial.transform import Rotation
from .PhysicsDR.core import MeshCatalog, MeshConfig, ShapeConfig
from .PhysicsDR.PoseTransfer.fpsa_geometry import FPSASample, build_fpsa_asset

REPOSITORY = Path(__file__).resolve().parents[1]


class ArchiveLoader:
    def __init__(self, directory):
        self.directory = self.path(directory)
        self.records = [
            json.loads(line)
            for line in (self.directory / "scenes.jsonl").read_text().splitlines()
            if line.strip()
        ]
        self.by_id = {int(row["scene_id"]): row for row in self.records}
        if len(self.by_id) != len(self.records):
            raise ValueError("Duplicate archive scene IDs")
        self.run_config = json.loads((self.directory / "run_config.json").read_text())
        self.physics_path = self.path(self.run_config["physics_config"])
        self.physics = copy.deepcopy(self.run_config["physics_config_resolved"])
        self.shape = ShapeConfig.from_mapping(self.physics["shape"])
        self.catalog = MeshCatalog(
            MeshConfig.from_mapping(self.physics["meshes"], repository=REPOSITORY),
            read_only=True,
        )
        manifest = json.loads((self.directory / "geometry_manifest.json").read_text())
        self.refs = {}
        for entries in manifest["objects"].values():
            for ref in entries:
                sample = (
                    "identity" if ref["sample_id"] is None else str(ref["sample_id"])
                )
                key = f"{ref['dataset']}:{ref['object_name']}:{sample}:{ref['geometry_signature']}"
                self.refs[key] = ref
        self.base_assets = {}
        self.assets = {}

    @staticmethod
    def path(value):
        path = Path(value).expanduser()
        return (REPOSITORY / path if not path.is_absolute() else path).resolve()

    def load(self, scene_id):
        row = copy.deepcopy(self.by_id[int(scene_id)])
        assets, poses = {}, {}
        for name, key in row["geometry_keys"].items():
            ref = self.refs[key]
            if name not in self.base_assets:
                self.base_assets[name] = self.catalog.load([name])[name]
            if key not in self.assets:
                base = self.base_assets[name]
                self.assets[key] = (
                    base
                    if ref["identity"]
                    else build_fpsa_asset(
                        self.catalog,
                        base,
                        FPSASample(
                            name,
                            ref["sample_id"],
                            ref["sample_name"],
                            self.path(ref["obj_path"]),
                            self.path(ref["coacd_path"]),
                            self.path(ref["meta_path"]),
                        ),
                    )
                )
            asset = self.assets[key]
            expected = row["hypothesis"]["runtime_geometry_signatures"][name]
            if asset.geometry_signature != expected:
                raise ValueError(f"Archive geometry signature mismatch: {key}")
            pose = np.asarray(row["hypothesis"]["poses"][name], dtype=float)
            if (
                pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
            ):
                raise ValueError(f"Invalid pose: {name}")
            if (
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(pose[:3, :3]) < 0
            ):
                raise ValueError(f"Invalid rotation: {name}")
            assets[name], poses[name] = asset, pose
        return row, assets, poses

    @staticmethod
    def transform_cluster(poses, translation, yaw, pivot):
        """One common left transform preserves every object-relative pose."""
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        pivot = np.asarray(pivot)
        delta[:3, 3] = pivot + np.asarray(translation) - delta[:3, :3] @ pivot
        return {name: delta @ pose for name, pose in poses.items()}, delta

    def shape_config(self, **kwargs):
        s = self.shape
        params = dict(
            density=0.0,
            mu=s.friction,
            ke=s.ke,
            kd=s.kd,
            kf=s.kf,
            restitution=s.restitution,
            margin=s.margin,
            gap=s.gap,
            mu_torsional=s.mu_torsional,
            mu_rolling=s.mu_rolling,
        )
        params.update(kwargs)
        return newton.ModelBuilder.ShapeConfig(**params)

    def add_objects(self, builder, assets, poses):
        bodies, visuals = {}, {}
        for name, asset in assets.items():
            pose = poses[name]
            body = builder.add_body(
                xform=wp.transform(
                    wp.vec3(*pose[:3, 3]),
                    wp.quat(*Rotation.from_matrix(pose[:3, :3]).as_quat()),
                ),
                mass=asset.mass * self.shape.density,
                com=wp.vec3(*asset.com),
                inertia=wp.mat33(asset.inertia * self.shape.density),
                lock_inertia=True,
                label=name,
            )
            bodies[name] = body
            visuals[name] = builder.add_shape_mesh(
                body,
                mesh=asset.mesh,
                cfg=self.shape_config(has_shape_collision=False, is_visible=True),
                label=f"{name}/visual",
            )
            for i, mesh in enumerate(asset.convex_parts):
                builder.add_shape_convex_hull(
                    body,
                    mesh=mesh,
                    cfg=self.shape_config(
                        is_visible=False,
                        friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
                    ),
                    label=f"{name}/coacd_{i}",
                )
        return bodies, visuals
