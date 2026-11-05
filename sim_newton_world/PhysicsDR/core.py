"""Configuration, scene-graph, mesh, and hypothesis primitives for QD sampling."""

from __future__ import annotations

import json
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
SAM3D_CAMERA_CONVENTION = np.diag((-1.0, -1.0, 1.0))
SAM3D_LOCAL_AXIS_ROTATION = Rotation.from_euler("x", 90.0, degrees=True).as_matrix()
SAM3D_FRAME_CONVENTION = "sam3d_object_local_rx90_scaled"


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


def sam3d_local_vertices(vertices: np.ndarray, scale: Sequence[float]) -> np.ndarray:
    """Convert result.obj vertices to the SAM3D object-local physics frame."""
    vertices = np.asarray(vertices, dtype=np.float64)
    scale = vec3(scale, name="SAM3D scale")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if np.any(scale <= 0.0):
        raise ValueError("SAM3D scale must be positive")
    return (vertices * scale) @ SAM3D_LOCAL_AXIS_ROTATION.T


def sam3d_nominal_pose(
    translation: Sequence[float],
    rotation_wxyz: Sequence[float],
    camera_to_world: np.ndarray,
) -> np.ndarray:
    """Recover the Newton-world nominal pose from raw SAM3D parameters."""
    translation = vec3(translation, name="SAM3D translation")
    quaternion = np.asarray(rotation_wxyz, dtype=np.float64)
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("SAM3D rotation must be a finite wxyz quaternion")
    if np.linalg.norm(quaternion) <= 0.0:
        raise ValueError("SAM3D rotation quaternion must be nonzero")
    if camera_to_world.shape != (4, 4) or not np.all(np.isfinite(camera_to_world)):
        raise ValueError("camera_to_world must be a finite 4x4 matrix")

    rotation = Rotation.from_quat(
        [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
    ).as_matrix()
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = (
        camera_to_world[:3, :3] @ SAM3D_CAMERA_CONVENTION @ rotation.T
    )
    pose[:3, 3] = (
        camera_to_world[:3, :3]
        @ SAM3D_CAMERA_CONVENTION
        @ translation
        + camera_to_world[:3, 3]
    )
    return pose


def compose_child_pose(
    parent_pose: np.ndarray,
    parent_nominal_pose: np.ndarray,
    child_pose: np.ndarray,
) -> np.ndarray:
    """Transport a settled child pose from the nominal to a sampled parent."""
    return (
        np.asarray(parent_pose, dtype=np.float64)
        @ np.linalg.inv(np.asarray(parent_nominal_pose, dtype=np.float64))
        @ np.asarray(child_pose, dtype=np.float64)
    )


@dataclass(frozen=True)
class SearchBounds:
    translation: np.ndarray
    rotation: np.ndarray
    com_fraction: np.ndarray

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, name: str) -> "SearchBounds":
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
        )


@dataclass(frozen=True)
class ShapeConfig:
    density: float = 500.0
    restitution: float = 0.0
    margin: float = 0.0
    gap: float = 0.001
    mu_torsional: float = 0.0005
    mu_rolling: float = 0.00001
    friction: float = 1.2
    contact_voxel_resolution: tuple[int, int, int] = (4, 4, 4)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ShapeConfig":
        resolution = tuple(map(int, data.get("contact_voxel_resolution", (4, 4, 4))))
        if len(resolution) != 3 or min(resolution) < 1:
            raise ValueError(
                "shape.contact_voxel_resolution must contain three positive integers"
            )
        config = cls(
            density=float(data.get("density", 500.0)),
            restitution=float(data.get("restitution", 0.0)),
            margin=float(data.get("margin", 0.0)),
            gap=float(data.get("gap", 0.001)),
            mu_torsional=float(data.get("mu_torsional", 0.0005)),
            mu_rolling=float(data.get("mu_rolling", 0.00001)),
            friction=float(data.get("friction", 1.2)),
            contact_voxel_resolution=resolution,
        )
        if config.friction <= 0.0:
            raise ValueError("shape.friction must be positive")
        return config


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
        )
        integers = (
            config.iterations,
            config.emitters,
            config.batch_size,
            config.centroids,
            config.centroid_samples,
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
    top_k_per_stage: int = 64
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
            top_k_per_stage=max(1, int(data.get("top_k_per_stage", 64))),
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
    camera_metadata_path: Path
    camera_index: int = 0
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
        camera_metadata_path = Path(
            data.get("camera_metadata_path", reconstruction_dir.parent / "da3_output.npz")
        ).expanduser()
        if not camera_metadata_path.is_absolute():
            camera_metadata_path = repository / camera_metadata_path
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
            camera_metadata_path=camera_metadata_path.resolve(),
            camera_index=int(data.get("camera_index", 0)),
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
        if config.camera_index < 0:
            raise ValueError("meshes.camera_index must be non-negative")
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
    parameter_path: str
    collision_source_path: str
    scale: np.ndarray
    sam3d_translation: np.ndarray
    sam3d_rotation_wxyz: np.ndarray
    camera_to_world: np.ndarray
    frame_convention: str
    world_reconstruction_error: float | None


@dataclass
class WorldHypothesis:
    poses: dict[str, np.ndarray]
    com_offsets: dict[str, np.ndarray]

    def copy(self) -> "WorldHypothesis":
        return WorldHypothesis(
            poses={name: value.copy() for name, value in self.poses.items()},
            com_offsets={
                name: value.copy() for name, value in self.com_offsets.items()
            },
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
        camera_to_world = self._load_camera_to_world()
        return {
            name: self._load_object(name, camera_to_world) for name in OBJECT_NAMES
        }

    def _load_camera_to_world(self) -> np.ndarray:
        path = self.config.camera_metadata_path
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as metadata:
            if "extrinsics" not in metadata:
                raise KeyError(f"{path} does not contain extrinsics")
            extrinsics = np.asarray(metadata["extrinsics"], dtype=np.float64)
            if extrinsics.ndim != 3 or extrinsics.shape[1:] != (4, 4):
                raise ValueError(
                    f"Expected extrinsics with shape (N, 4, 4), got {extrinsics.shape}"
                )
            if self.config.camera_index >= len(extrinsics):
                raise IndexError(
                    f"camera_index={self.config.camera_index} is outside "
                    f"{path} with {len(extrinsics)} cameras"
                )
            if "extrinsics_convention" in metadata:
                convention = str(metadata["extrinsics_convention"].item())
                if convention != "camera_to_world":
                    raise ValueError(
                        f"Expected camera_to_world extrinsics in {path}, got {convention}"
                    )
            camera_to_world = extrinsics[self.config.camera_index]
        if camera_to_world.shape != (4, 4):
            raise ValueError(
                f"Expected a 4x4 camera extrinsic, got {camera_to_world.shape}"
            )
        return camera_to_world

    def _load_object(
        self, name: str, camera_to_world: np.ndarray
    ) -> ObjectAsset:
        object_dir = self.config.reconstruction_dir / name
        source_path = object_dir / "result.obj"
        parameter_path = (
            object_dir / "params.npz"
            if self.config.source == "reconstructed"
            else object_dir / "pose_optimization" / "optimized_params.npz"
        )
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        if not parameter_path.is_file():
            raise FileNotFoundError(parameter_path)
        mesh = trimesh.load(source_path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected a triangle mesh at {source_path}")
        with np.load(parameter_path, allow_pickle=False) as parameters:
            scale = self._parameter_vector(parameters, "scale", 3, parameter_path)
            translation = self._parameter_vector(
                parameters, "translation", 3, parameter_path
            )
            rotation_wxyz = self._parameter_vector(
                parameters, "rotation", 4, parameter_path
            )
        return self._build_asset(
            name,
            mesh,
            source_path=source_path,
            parameter_path=parameter_path,
            scale=scale,
            translation=translation,
            rotation_wxyz=rotation_wxyz,
            camera_to_world=camera_to_world,
        )

    @staticmethod
    def _parameter_vector(
        parameters: Mapping[str, Any], key: str, size: int, path: Path
    ) -> np.ndarray:
        if key not in parameters:
            raise KeyError(f"{path} does not contain {key}")
        value = np.asarray(parameters[key], dtype=np.float64).reshape(-1)
        if value.shape != (size,) or not np.all(np.isfinite(value)):
            raise ValueError(f"{path}:{key} must contain {size} finite values")
        return value

    def _build_asset(
        self,
        name: str,
        mesh: trimesh.Trimesh,
        *,
        source_path: Path,
        parameter_path: Path,
        scale: np.ndarray,
        translation: np.ndarray,
        rotation_wxyz: np.ndarray,
        camera_to_world: np.ndarray,
    ) -> ObjectAsset:
        local_vertices = sam3d_local_vertices(mesh.vertices, scale).astype(np.float32)
        extents = local_vertices.max(axis=0) - local_vertices.min(axis=0)
        local_mesh = mesh.copy()
        local_mesh.vertices = local_vertices
        normals = np.asarray(local_mesh.vertex_normals, dtype=np.float32)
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
            collision_source_path = str(source_path)
        else:
            collision_source_path, collision_meshes = self._build_coacd_meshes(
                name, source_path, scale
            )
        nominal_pose = sam3d_nominal_pose(
            translation, rotation_wxyz, camera_to_world
        )
        reconstruction_error = (
            self._world_reconstruction_error(name, local_vertices, nominal_pose)
            if self.config.source == "reconstructed"
            else None
        )
        return ObjectAsset(
            name=name,
            mesh=newton_mesh,
            collision_meshes=collision_meshes,
            collision_representation=self.config.collision_representation,
            render_collision_proxy=self.config.render_collision_proxies,
            nominal_pose=nominal_pose,
            extents=extents.astype(np.float64),
            source_path=str(source_path),
            parameter_path=str(parameter_path),
            collision_source_path=collision_source_path,
            scale=scale.copy(),
            sam3d_translation=translation.copy(),
            sam3d_rotation_wxyz=rotation_wxyz.copy(),
            camera_to_world=np.asarray(camera_to_world, dtype=np.float64).copy(),
            frame_convention=SAM3D_FRAME_CONVENTION,
            world_reconstruction_error=reconstruction_error,
        )

    def _build_coacd_meshes(
        self, name: str, input_path: Path, scale: np.ndarray
    ) -> tuple[str, tuple[newton.Mesh, ...]]:
        from sim_newton_world.src.mesh_utils import coacd_convex_decomposition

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
                vertices=sam3d_local_vertices(part.vertices, scale).astype(np.float32),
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

    def _world_reconstruction_error(
        self, name: str, local_vertices: np.ndarray, nominal_pose: np.ndarray
    ) -> float | None:
        world_path = (
            self.config.reconstruction_dir
            / name
            / "mesh_World_frame"
            / "object_world.obj"
        )
        if not world_path.is_file():
            return None
        world_mesh = trimesh.load(world_path, force="mesh", process=False)
        if not isinstance(world_mesh, trimesh.Trimesh):
            return None
        world_vertices = np.asarray(world_mesh.vertices, dtype=np.float64)
        if len(world_vertices) != len(local_vertices):
            return None
        reconstructed = (
            np.asarray(local_vertices, dtype=np.float64) @ nominal_pose[:3, :3].T
            + nominal_pose[:3, 3]
        )
        return float(np.max(np.linalg.norm(reconstructed - world_vertices, axis=1)))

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

    PARAMETERS_PER_OBJECT = 9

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
            local_delta = np.eye(4, dtype=np.float64)
            local_delta[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
            local_delta[:3, 3] = translation
            sampled_relative = nominal_relative @ local_delta
            hypothesis.poses[name] = reference_sampled @ sampled_relative
            hypothesis.com_offsets[name] = com_offset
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
            local_delta = np.linalg.inv(nominal_relative) @ relative
            bounds = self.bounds[entry.object_name]
            translation = local_delta[:3, 3] / bounds.translation
            rotation = (
                Rotation.from_matrix(local_delta[:3, :3]).as_rotvec()
                / bounds.rotation
            )
            output.extend((translation, rotation))
        return np.clip(np.concatenate(output), -1.0, 1.0)
