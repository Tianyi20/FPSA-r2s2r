"""Configuration, scene-graph, mesh, and hypothesis primitives for QD sampling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import newton
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation


PLANE = "Plane"
OBJECT_NAMES = ("mug_tree", "manipulated_cup", "static_cup")
OBJECT_COLORS = {
    "mug_tree": (0.55, 0.34, 0.18),
    "manipulated_cup": (0.85, 0.15, 0.12),
    "static_cup": (0.82, 0.82, 0.82),
}


def vec3(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain three finite values")
    return array


def pose_matrix(position: Sequence[float], quaternion: Sequence[float]) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = position
    return matrix


def wp_transform(matrix: np.ndarray) -> wp.transform:
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return wp.transform(wp.vec3(*matrix[:3, 3]), wp.quat(*quaternion))


@dataclass(frozen=True)
class SearchBounds:
    translation: np.ndarray
    rotation: np.ndarray
    com_fraction: np.ndarray
    friction: tuple[float, float]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, name: str) -> "SearchBounds":
        friction = tuple(map(float, data.get("friction", (0.2, 1.2))))
        if len(friction) != 2 or friction[0] <= 0.0 or friction[0] >= friction[1]:
            raise ValueError(
                f"search.{name}.friction must be a positive increasing range"
            )
        return cls(
            translation=vec3(
                data.get("translation", (0.02,) * 3), name=f"{name}.translation"
            ),
            rotation=np.deg2rad(
                vec3(data.get("rotation_deg", (10.0,) * 3), name=f"{name}.rotation_deg")
            ),
            com_fraction=vec3(
                data.get("com_fraction", (0.1,) * 3), name=f"{name}.com_fraction"
            ),
            friction=(friction[0], friction[1]),
        )


@dataclass(frozen=True)
class ShapeConfig:
    density: float = 500.0
    restitution: float = 0.0
    margin: float = 0.0
    gap: float = 0.001
    mu_torsional: float = 0.0005
    mu_rolling: float = 0.00001
    ground_friction: float = 0.6
    contact_voxel_resolution: tuple[int, int, int] = (4, 4, 4)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ShapeConfig":
        resolution = tuple(map(int, data.get("contact_voxel_resolution", (4, 4, 4))))
        if len(resolution) != 3 or min(resolution) < 1:
            raise ValueError(
                "shape.contact_voxel_resolution must contain three positive integers"
            )
        return cls(
            density=float(data.get("density", 500.0)),
            restitution=float(data.get("restitution", 0.0)),
            margin=float(data.get("margin", 0.0)),
            gap=float(data.get("gap", 0.001)),
            mu_torsional=float(data.get("mu_torsional", 0.0005)),
            mu_rolling=float(data.get("mu_rolling", 0.00001)),
            ground_friction=float(data.get("ground_friction", 0.6)),
            contact_voxel_resolution=resolution,
        )


@dataclass(frozen=True)
class SolverConfig:
    fps: int = 60
    sim_substeps: int = 10
    duration: float = 2.0
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    iterations: int = 20
    line_search_iterations: int = 100
    nconmax: int = 1000
    njmax: int = 2000
    impratio: float = 1000.0
    rigid_contact_max_per_world: int = 1024
    collision_max_triangle_pairs_per_world: int = 8192

    @property
    def dt(self) -> float:
        return 1.0 / (self.fps * self.sim_substeps)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "SolverConfig":
        config = cls(
            fps=int(data.get("fps", 60)),
            sim_substeps=int(data.get("sim_substeps", 10)),
            duration=float(data.get("duration", 2.0)),
            gravity=tuple(map(float, data.get("gravity", (0.0, 0.0, -9.81)))),
            iterations=int(data.get("iterations", 20)),
            line_search_iterations=int(data.get("line_search_iterations", 100)),
            nconmax=int(data.get("nconmax", 1000)),
            njmax=int(data.get("njmax", 2000)),
            impratio=float(data.get("impratio", 1000.0)),
            rigid_contact_max_per_world=int(
                data.get("rigid_contact_max_per_world", 1024)
            ),
            collision_max_triangle_pairs_per_world=int(
                data.get("collision_max_triangle_pairs_per_world", 8192)
            ),
        )
        if config.fps < 1 or config.sim_substeps < 1 or config.duration <= 0.0:
            raise ValueError(
                "simulation fps, sim_substeps, and duration must be positive"
            )
        if len(config.gravity) != 3:
            raise ValueError("simulation.gravity must contain three values")
        return config


@dataclass(frozen=True)
class MotionObjectiveConfig:
    linear_scale_default: float = 0.05
    angular_scale_default: float = 0.5
    linear_scales: Mapping[str, float] = field(default_factory=dict)
    angular_scales: Mapping[str, float] = field(default_factory=dict)
    object_weights: Mapping[str, float] = field(default_factory=dict)
    rotation_weight: float = 1.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "MotionObjectiveConfig":
        config = cls(
            linear_scale_default=float(data.get("linear_scale_default", 0.05)),
            angular_scale_default=float(data.get("angular_scale_default", 0.5)),
            linear_scales={
                k: float(v) for k, v in data.get("linear_scales", {}).items()
            },
            angular_scales={
                k: float(v) for k, v in data.get("angular_scales", {}).items()
            },
            object_weights={
                k: float(v) for k, v in data.get("object_weights", {}).items()
            },
            rotation_weight=float(data.get("rotation_weight", 1.0)),
        )
        scales = [
            config.linear_scale_default,
            config.angular_scale_default,
            *config.linear_scales.values(),
            *config.angular_scales.values(),
        ]
        if any(not np.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError(
                "characteristic velocity scales must be finite and positive"
            )
        if config.rotation_weight < 0.0:
            raise ValueError("objective.rotation_weight must be non-negative")
        return config

    def linear_scale(self, name: str) -> float:
        return self.linear_scales.get(name, self.linear_scale_default)

    def angular_scale(self, name: str) -> float:
        return self.angular_scales.get(name, self.angular_scale_default)

    def weight(self, name: str) -> float:
        return self.object_weights.get(name, 1.0)


@dataclass(frozen=True)
class QDConfig:
    seed: int = 42
    iterations: int = 30
    emitters: int = 4
    batch_size: int = 16
    centroids: int = 256
    centroid_samples: int = 20_000
    sigma0: float = 0.15
    seed_spread: float = 0.2
    parent_elites: int = 8

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "QDConfig":
        config = cls(
            seed=int(data.get("seed", 42)),
            iterations=int(data.get("iterations", 30)),
            emitters=int(data.get("emitters", 4)),
            batch_size=int(data.get("batch_size", 16)),
            centroids=int(data.get("centroids", 256)),
            centroid_samples=int(data.get("centroid_samples", 20_000)),
            sigma0=float(data.get("sigma0", 0.15)),
            seed_spread=float(data.get("seed_spread", 0.2)),
            parent_elites=int(data.get("parent_elites", 8)),
        )
        integers = (
            config.iterations,
            config.emitters,
            config.batch_size,
            config.centroids,
            config.centroid_samples,
            config.parent_elites,
        )
        if min(integers) < 1 or config.sigma0 <= 0.0:
            raise ValueError("QD counts and sigma0 must be positive")
        return config


@dataclass(frozen=True)
class ValidationConfig:
    enabled: bool = True
    duration: float = 1.0
    tail_duration: float = 0.25
    sample_stride: int = 10
    batch_size: int = 16
    max_penetration: float = 0.005
    max_linear_speed: float = 0.01
    max_angular_speed: float = 0.1
    max_position_drift: float = 0.005
    max_rotation_drift_deg: float = 2.0
    min_contact_persistence: float = 0.8
    contact_distance: float = 0.002
    required_relation_types: tuple[str, ...] = ("stack", "hanging")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ValidationConfig":
        return cls(
            enabled=bool(data.get("enabled", True)),
            duration=float(data.get("duration", 1.0)),
            tail_duration=float(data.get("tail_duration", 0.25)),
            sample_stride=max(1, int(data.get("sample_stride", 10))),
            batch_size=max(1, int(data.get("batch_size", 16))),
            max_penetration=float(data.get("max_penetration", 0.005)),
            max_linear_speed=float(data.get("max_linear_speed", 0.01)),
            max_angular_speed=float(data.get("max_angular_speed", 0.1)),
            max_position_drift=float(data.get("max_position_drift", 0.005)),
            max_rotation_drift_deg=float(data.get("max_rotation_drift_deg", 2.0)),
            min_contact_persistence=float(data.get("min_contact_persistence", 0.8)),
            contact_distance=float(data.get("contact_distance", 0.002)),
            required_relation_types=tuple(
                data.get("required_relation_types", ("stack", "hanging"))
            ),
        )


@dataclass(frozen=True)
class MeshConfig:
    source: str
    reconstruction_dir: Path
    collision_representation: str = "coacd"
    coacd_threshold: float = 0.03
    coacd_preprocess_resolution: int = 100
    coacd_max_hull_vertices: int = 64
    render_collision_proxies: bool = False
    sdf_max_resolution: int = 128
    sdf_narrow_band_range: tuple[float, float] = (-0.01, 0.01)
    sdf_margin: float = 0.005
    sdf_texture_format: str = "uint16"
    sdf_cache_dir: Path = Path("~/.cache/fpsa_newton/sdf")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, repository: Path) -> "MeshConfig":
        reconstruction_dir = Path(data["reconstruction_dir"]).expanduser()
        if not reconstruction_dir.is_absolute():
            reconstruction_dir = repository / reconstruction_dir
        source = str(data.get("source", "reconstructed"))
        if source not in {"reconstructed", "pose_optimized"}:
            raise ValueError("meshes.source must be reconstructed or pose_optimized")
        collision_representation = str(
            data.get("collision_representation", "coacd")
        ).lower()
        if collision_representation not in {"coacd", "sdf"}:
            raise ValueError("meshes.collision_representation must be coacd or sdf")
        config = cls(
            source=source,
            reconstruction_dir=reconstruction_dir.resolve(),
            collision_representation=collision_representation,
            coacd_threshold=float(data.get("coacd_threshold", 0.03)),
            coacd_preprocess_resolution=int(
                data.get("coacd_preprocess_resolution", 100)
            ),
            coacd_max_hull_vertices=int(data.get("coacd_max_hull_vertices", 64)),
            render_collision_proxies=bool(data.get("render_collision_proxies", False)),
            sdf_max_resolution=int(data.get("sdf_max_resolution", 128)),
            sdf_narrow_band_range=tuple(
                map(float, data.get("sdf_narrow_band_range", (-0.01, 0.01)))
            ),
            sdf_margin=float(data.get("sdf_margin", 0.005)),
            sdf_texture_format=str(data.get("sdf_texture_format", "uint16")),
            sdf_cache_dir=Path(
                data.get("sdf_cache_dir", "~/.cache/fpsa_newton/sdf")
            ).expanduser(),
        )
        if config.coacd_threshold <= 0.0:
            raise ValueError("meshes.coacd_threshold must be positive")
        if config.coacd_preprocess_resolution < 1:
            raise ValueError("meshes.coacd_preprocess_resolution must be positive")
        if config.coacd_max_hull_vertices < 4:
            raise ValueError("meshes.coacd_max_hull_vertices must be at least 4")
        return config


@dataclass
class ObjectAsset:
    name: str
    mesh: newton.Mesh
    collision_meshes: tuple[newton.Mesh, ...]
    collision_representation: str
    render_collision_proxy: bool
    nominal_pose: np.ndarray
    extents: np.ndarray
    source_path: str
    collision_source_path: str


@dataclass
class WorldHypothesis:
    poses: dict[str, np.ndarray]
    com_offsets: dict[str, np.ndarray]
    frictions: dict[str, float]
    parent_record_id: int = -1

    def copy(self) -> "WorldHypothesis":
        return WorldHypothesis(
            poses={name: value.copy() for name, value in self.poses.items()},
            com_offsets={
                name: value.copy() for name, value in self.com_offsets.items()
            },
            frictions=dict(self.frictions),
            parent_record_id=self.parent_record_id,
        )


@dataclass(frozen=True)
class StagePlan:
    index: int
    unit: tuple[str, ...]
    conditioned_on: tuple[str, ...]
    references: Mapping[str, str]

    @property
    def name(self) -> str:
        return f"stage_{self.index + 1}_{'_'.join(self.unit)}"


@dataclass(frozen=True)
class DescriptorEntry:
    object_name: str
    reference_name: str


class GeometryProvider:
    """Extension point for future mesh reshaping."""

    def prepare(
        self, assets: Mapping[str, ObjectAsset], **context
    ) -> Mapping[str, ObjectAsset]:
        raise NotImplementedError


class IdentityGeometryProvider(GeometryProvider):
    def prepare(
        self, assets: Mapping[str, ObjectAsset], **context
    ) -> Mapping[str, ObjectAsset]:
        return assets


class MeshCatalog:
    def __init__(self, config: MeshConfig, *, device: wp.context.Device):
        self.config = config
        self.device = device

    def load(self) -> dict[str, ObjectAsset]:
        meshes = (
            self._load_reconstructed_meshes()
            if self.config.source == "reconstructed"
            else self._load_optimized_meshes()
        )
        return {name: self._build_asset(name, meshes[name]) for name in OBJECT_NAMES}

    def _load_reconstructed_meshes(self) -> dict[str, trimesh.Trimesh]:
        result = {}
        for name in OBJECT_NAMES:
            path = (
                self.config.reconstruction_dir
                / name
                / "mesh_World_frame"
                / "object_world.obj"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            mesh = trimesh.load(path, force="mesh", process=False)
            if not isinstance(mesh, trimesh.Trimesh):
                raise TypeError(f"Expected a triangle mesh at {path}")
            mesh.metadata["source_path"] = str(path)
            mesh.metadata["coacd_input_path"] = str(path)
            result[name] = mesh
        return result

    def _load_optimized_meshes(self) -> dict[str, trimesh.Trimesh]:
        path = self.config.reconstruction_dir / "result_multiobj_merged_optimized.glb"
        if not path.is_file():
            raise FileNotFoundError(path)
        scene = trimesh.load(path, force="scene", process=False)
        result = {}
        for node_name in scene.graph.nodes_geometry:
            object_name = next(
                (name for name in OBJECT_NAMES if name in node_name), None
            )
            if object_name is None:
                continue
            transform, geometry_name = scene.graph[node_name]
            mesh = scene.geometry[geometry_name].copy()
            mesh.apply_transform(transform)
            mesh.metadata["source_path"] = f"{path}::{node_name}"
            result[object_name] = mesh
        missing = sorted(set(OBJECT_NAMES) - result.keys())
        if missing:
            raise ValueError(f"Optimized GLB is missing named object nodes: {missing}")
        return result

    def _build_asset(self, name: str, mesh: trimesh.Trimesh) -> ObjectAsset:
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        pivot = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
        local_vertices = vertices - pivot
        extents = local_vertices.max(axis=0) - local_vertices.min(axis=0)
        normals = (
            np.asarray(mesh.vertex_normals, dtype=np.float32)
            if len(mesh.vertex_normals) == len(vertices)
            else None
        )
        newton_mesh = newton.Mesh(
            vertices=local_vertices,
            indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
            normals=normals,
            compute_inertia=True,
            is_solid=True,
            color=OBJECT_COLORS[name],
        )
        if self.config.collision_representation == "sdf":
            cache_dir = self.config.sdf_cache_dir.resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            newton_mesh.build_sdf(
                device=self.device,
                max_resolution=self.config.sdf_max_resolution,
                narrow_band_range=self.config.sdf_narrow_band_range,
                margin=self.config.sdf_margin,
                texture_format=self.config.sdf_texture_format,
                cache_dir=cache_dir,
            )
            collision_meshes = (newton_mesh,)
            collision_source_path = str(mesh.metadata.get("source_path", "unknown"))
        else:
            collision_source_path, collision_meshes = self._build_coacd_meshes(
                name, mesh, pivot
            )
        nominal_pose = np.eye(4, dtype=np.float64)
        nominal_pose[:3, 3] = pivot
        return ObjectAsset(
            name=name,
            mesh=newton_mesh,
            collision_meshes=collision_meshes,
            collision_representation=self.config.collision_representation,
            render_collision_proxy=self.config.render_collision_proxies,
            nominal_pose=nominal_pose,
            extents=extents.astype(np.float64),
            source_path=str(mesh.metadata.get("source_path", "unknown")),
            collision_source_path=collision_source_path,
        )

    def _build_coacd_meshes(
        self, name: str, mesh: trimesh.Trimesh, pivot: np.ndarray
    ) -> tuple[str, tuple[newton.Mesh, ...]]:
        from sim_newton_world.src.mesh_utils import coacd_convex_decomposition

        input_path = self._coacd_input_path(name, mesh)
        output_hint = input_path.with_name(f"{input_path.stem}_coacd.obj")
        metadata_path = output_hint.with_suffix(".meta.json")
        signature = self._coacd_signature(input_path)
        if output_hint.exists() and self._coacd_cache_is_stale(
            output_hint, metadata_path, signature
        ):
            output_hint.unlink()
        output_path = Path(
            coacd_convex_decomposition(
                str(input_path),
                threshold=self.config.coacd_threshold,
                preprocess_resolution=self.config.coacd_preprocess_resolution,
            )
        ).resolve()
        metadata_path.write_text(
            json.dumps(signature, indent=2, sort_keys=True), encoding="utf-8"
        )
        parts = self._load_coacd_parts(output_path)
        collision_meshes = tuple(
            newton.Mesh(
                vertices=np.asarray(part.vertices, dtype=np.float32) - pivot,
                indices=np.asarray(part.faces, dtype=np.int32).reshape(-1),
                compute_inertia=False,
                is_solid=True,
                maxhullvert=self.config.coacd_max_hull_vertices,
                color=OBJECT_COLORS[name],
            )
            for part in parts
        )
        print(
            f"[coacd] object={name}, parts={len(collision_meshes)}, "
            f"proxy={output_path}",
            flush=True,
        )
        return str(output_path), collision_meshes

    def _coacd_signature(self, input_path: Path) -> dict[str, Any]:
        source_stat = input_path.stat()
        return {
            "source_path": str(input_path),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "threshold": self.config.coacd_threshold,
            "preprocess_resolution": self.config.coacd_preprocess_resolution,
        }

    @staticmethod
    def _coacd_cache_is_stale(
        output_path: Path, metadata_path: Path, signature: Mapping[str, Any]
    ) -> bool:
        if output_path.stat().st_mtime_ns < int(signature["source_mtime_ns"]):
            return True
        if not metadata_path.exists():
            return False
        try:
            cached_signature = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return True
        return cached_signature != signature

    def _coacd_input_path(self, name: str, mesh: trimesh.Trimesh) -> Path:
        direct_path = mesh.metadata.get("coacd_input_path")
        if direct_path is not None:
            return Path(str(direct_path)).resolve()

        export_dir = self.config.reconstruction_dir / "physicsdr_coacd_inputs"
        export_dir.mkdir(parents=True, exist_ok=True)
        export_path = export_dir / f"{name}_pose_optimized.obj"
        source_path = Path(str(mesh.metadata["source_path"]).split("::", 1)[0])
        if (
            not export_path.exists()
            or export_path.stat().st_mtime < source_path.stat().st_mtime
        ):
            mesh.export(export_path)
        return export_path.resolve()

    @staticmethod
    def _load_coacd_parts(path: Path) -> tuple[trimesh.Trimesh, ...]:
        scene = trimesh.load(path, force="scene", process=False)
        if not isinstance(scene, trimesh.Scene):
            raise TypeError(f"Expected a scene of CoACD parts at {path}")

        parts = []
        for node_name in sorted(scene.graph.nodes_geometry):
            transform, geometry_name = scene.graph[node_name]
            geometry = scene.geometry[geometry_name].copy()
            geometry.apply_transform(transform)
            components = geometry.split(only_watertight=False)
            for component in components:
                if len(component.vertices) >= 4 and len(component.faces) >= 4:
                    parts.append(component)
        if not parts:
            raise ValueError(f"CoACD produced no valid convex parts at {path}")
        return tuple(parts)


class SceneGraphPlan:
    def __init__(self, graph_path: Path, plan_path: Path):
        graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        self.relations = tuple(graph_data.get("relations", ()))
        self.stages = tuple(
            self._stage(index, step) for index, step in enumerate(plan_data["steps"])
        )

    def _stage(self, index: int, step: Mapping[str, Any]) -> StagePlan:
        unit = tuple(step["unit"])
        conditioned = tuple(step.get("conditioned_on", ()))
        references = {}
        for name in unit:
            references[name] = next(
                (
                    relation["source"]
                    for relation in self.relations
                    if relation.get("directed", False)
                    and relation["target"] == name
                    and relation["source"] in conditioned
                ),
                conditioned[0] if conditioned else PLANE,
            )
        return StagePlan(index, unit, conditioned, references)

    def required_edges(
        self, relation_types: Iterable[str]
    ) -> tuple[tuple[str, str], ...]:
        accepted = set(relation_types)
        return tuple(
            (relation["source"], relation["target"])
            for relation in self.relations
            if relation["relation"] in accepted
        )


class HypothesisCodec:
    """Decode one normalized CMA-ME vector for the current graph unit."""

    PARAMETERS_PER_OBJECT = 10

    def __init__(
        self,
        plan: StagePlan,
        assets: Mapping[str, ObjectAsset],
        bounds: Mapping[str, SearchBounds],
    ):
        self.plan = plan
        self.assets = assets
        self.bounds = bounds
        self.solution_dim = self.PARAMETERS_PER_OBJECT * len(plan.unit)

    def decode(
        self, solution: np.ndarray, parent: WorldHypothesis | None
    ) -> WorldHypothesis:
        solution = np.asarray(solution, dtype=np.float64)
        if solution.shape != (self.solution_dim,):
            raise ValueError(
                f"Expected solution shape {(self.solution_dim,)}, got {solution.shape}"
            )
        hypothesis = (
            parent.copy()
            if parent is not None
            else WorldHypothesis(
                poses={
                    name: asset.nominal_pose.copy()
                    for name, asset in self.assets.items()
                },
                com_offsets={name: np.zeros(3) for name in self.assets},
                frictions={name: 0.5 for name in self.assets},
            )
        )
        for object_index, name in enumerate(self.plan.unit):
            start = object_index * self.PARAMETERS_PER_OBJECT
            values = np.clip(
                solution[start : start + self.PARAMETERS_PER_OBJECT], -1.0, 1.0
            )
            bounds = self.bounds[name]
            translation = values[:3] * bounds.translation
            rotation = values[3:6] * bounds.rotation
            com_offset = values[6:9] * bounds.com_fraction * self.assets[name].extents
            log_min, log_max = np.log(bounds.friction)
            friction = math.exp(
                0.5 * (log_min + log_max) + 0.5 * values[9] * (log_max - log_min)
            )

            reference = self.plan.references[name]
            reference_nominal = (
                np.eye(4) if reference == PLANE else self.assets[reference].nominal_pose
            )
            reference_sampled = (
                np.eye(4) if reference == PLANE else hypothesis.poses[reference]
            )
            nominal_relative = (
                np.linalg.inv(reference_nominal) @ self.assets[name].nominal_pose
            )
            sampled_relative = nominal_relative.copy()
            sampled_relative[:3, :3] = (
                Rotation.from_rotvec(rotation).as_matrix() @ nominal_relative[:3, :3]
            )
            sampled_relative[:3, 3] = nominal_relative[:3, 3] + translation
            hypothesis.poses[name] = reference_sampled @ sampled_relative
            hypothesis.com_offsets[name] = com_offset
            hypothesis.frictions[name] = friction
        return hypothesis


class PoseDescriptor:
    """Configurable pre-simulation relative-pose descriptor."""

    def __init__(
        self,
        entries: Sequence[DescriptorEntry],
        assets: Mapping[str, ObjectAsset],
        bounds: Mapping[str, SearchBounds],
    ):
        if not entries:
            raise ValueError("A pose descriptor needs at least one entry")
        self.entries = tuple(entries)
        self.assets = assets
        self.bounds = bounds
        self.dimension = 6 * len(entries)

    def measure(self, hypothesis: WorldHypothesis) -> np.ndarray:
        output = []
        for entry in self.entries:
            reference_pose = (
                np.eye(4)
                if entry.reference_name == PLANE
                else hypothesis.poses[entry.reference_name]
            )
            relative = (
                np.linalg.inv(reference_pose) @ hypothesis.poses[entry.object_name]
            )
            nominal_reference = (
                np.eye(4)
                if entry.reference_name == PLANE
                else self.assets[entry.reference_name].nominal_pose
            )
            nominal_relative = (
                np.linalg.inv(nominal_reference)
                @ self.assets[entry.object_name].nominal_pose
            )
            bounds = self.bounds[entry.object_name]
            translation = (
                relative[:3, 3] - nominal_relative[:3, 3]
            ) / bounds.translation
            rotation = (
                Rotation.from_matrix(
                    nominal_relative[:3, :3].T @ relative[:3, :3]
                ).as_rotvec()
                / bounds.rotation
            )
            output.extend((translation, rotation))
        return np.clip(np.concatenate(output), -1.0, 1.0)
