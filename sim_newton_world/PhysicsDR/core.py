"""Configuration, scene-graph, mesh, and hypothesis primitives for QD sampling."""

from __future__ import annotations

import colorsys
import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import newton
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

from .scene_graph_utils import expand_conditioning_objects


PLANE = "Plane"
UNTEXTURED_MESH_COLOR = (0.6, 0.6, 0.6)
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


def _full_texture_hash(texture: np.ndarray) -> int:
    """Hash all pixels so distinct object textures cannot share a render cache."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(np.asarray(texture.shape, dtype=np.int64).tobytes())
    digest.update(texture.dtype.str.encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(texture)))
    return int.from_bytes(digest.digest(), "big")


def _collision_proxy_debug_color(
    object_name: str, part_index: int
) -> tuple[float, float, float]:
    """Return a stable, non-semantic debug color for one collision proxy."""
    digest = hashlib.blake2b(
        f"{object_name}/{part_index}".encode("utf-8"), digest_size=2
    ).digest()
    hue = int.from_bytes(digest, "big") / 65536.0
    return colorsys.hsv_to_rgb(hue, 0.72, 0.9)


def _texture_data(mesh: trimesh.Trimesh) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract per-vertex UVs and the diffuse texture loaded from an OBJ/MTL."""
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None, None
    candidate_uvs = getattr(visual, "uv", None)
    if candidate_uvs is None or len(candidate_uvs) != len(mesh.vertices):
        return None, None
    material = getattr(visual, "material", None)
    image = getattr(material, "image", None)
    if image is None:
        return None, None
    return (
        np.asarray(candidate_uvs, dtype=np.float32),
        np.asarray(image.convert("RGB"), dtype=np.uint8),
    )


def newton_world_pose(
    translation: Sequence[float], rotation_wxyz: Sequence[float]
) -> np.ndarray:
    """Build a Newton-world pose from params.npz translation and wxyz rotation."""
    translation = vec3(translation, name="Newton-world translation")
    quaternion = np.asarray(rotation_wxyz, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("Newton-world rotation must be a finite wxyz quaternion")
    if np.linalg.norm(quaternion) <= 0.0:
        raise ValueError("Newton-world rotation quaternion must be nonzero")

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_quat(
        [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
    ).as_matrix()
    pose[:3, 3] = translation
    return pose


def sam3d_camera_pose_to_newton_world(
    camera_to_world: np.ndarray,
    translation: Sequence[float],
    rotation_wxyz: Sequence[float],
) -> np.ndarray:
    """Convert the SAM3D optimizer's camera-space pose to Newton world space.

    The SAM3D export applies the quaternion matrix to row vectors, flips the
    camera X/Y axes, and then applies the calibrated camera-to-world transform.
    The object's Rx(90°) and scale are already included in the local mesh.
    """
    camera_to_world = np.asarray(camera_to_world, dtype=np.float64)
    if (camera_to_world.shape != (4, 4) or not np.all(np.isfinite(camera_to_world))
            or not np.allclose(camera_to_world[3], [0, 0, 0, 1])):
        raise ValueError("camera_to_world must be a finite 4x4 rigid transform")
    camera_rotation = camera_to_world[:3, :3]
    if (not np.allclose(camera_rotation.T @ camera_rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(camera_rotation), 1.0, atol=1e-5)):
        raise ValueError("camera_to_world rotation must be orthonormal and right-handed")
    sam3d_pose = newton_world_pose(translation, rotation_wxyz)
    camera_axes = camera_rotation @ np.diag([-1.0, -1.0, 1.0])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = camera_axes @ sam3d_pose[:3, :3].T
    pose[:3, 3] = camera_axes @ sam3d_pose[:3, 3] + camera_to_world[:3, 3]
    return pose


@dataclass(frozen=True)
class SearchBounds:
    translation: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, name: str) -> "SearchBounds":
        if "com_fraction" in data:
            warnings.warn(
                f"{name}.com_fraction is obsolete and will be ignored; "
                "hypotheses now optimize pose only",
                UserWarning,
                stacklevel=2,
            )
        return cls(
            translation=vec3(
                data.get("translation", (0.02,) * 3), name=f"{name}.translation"
            ),
            rotation=np.deg2rad(
                vec3(data.get("rotation_deg", (10.0,) * 3), name=f"{name}.rotation_deg")
            ),
        )


@dataclass(frozen=True)
class ShapeConfig:
    density: float = 500.0
    ke: float = 2500.0
    kd: float = 100.0
    kf: float = 1000.0
    restitution: float = 0.0
    margin: float = 0.0
    gap: float = 0.001
    mu_torsional: float = 0.0005
    mu_rolling: float = 0.000011
    friction: float = 1.2

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ShapeConfig":
        config = cls(
            density=float(data.get("density", 500.0)),
            ke=float(data.get("ke", 2500.0)),
            kd=float(data.get("kd", 100.0)),
            kf=float(data.get("kf", 1000.0)),
            restitution=float(data.get("restitution", 0.0)),
            margin=float(data.get("margin", 0.0)),
            gap=float(data.get("gap", 0.001)),
            mu_torsional=float(data.get("mu_torsional", 0.0005)),
            mu_rolling=float(data.get("mu_rolling", 0.000011)),
            friction=float(data.get("friction", 1.2)),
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
    dof_damping: float = 0.0
    batch_cache_max_entries: int = 1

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
            dof_damping=float(data.get("dof_damping", 0.0)),
            batch_cache_max_entries=int(data.get("batch_cache_max_entries", 1)),
        )
        if config.fps < 1 or config.sim_substeps < 1 or config.duration <= 0.0:
            raise ValueError(
                "simulation fps, sim_substeps, and duration must be positive"
            )
        if len(config.gravity) != 3:
            raise ValueError("simulation.gravity must contain three values")
        if not np.isfinite(config.dof_damping) or config.dof_damping < 0.0:
            raise ValueError("simulation.dof_damping must be finite and non-negative")
        if config.batch_cache_max_entries < 0:
            raise ValueError("simulation.batch_cache_max_entries must be non-negative")
        return config


@dataclass(frozen=True)
class MotionObjectiveConfig:
    linear_scale_default: float = 0.05
    angular_scale_default: float = 0.5
    linear_scales: Mapping[str, float] = field(default_factory=dict)
    angular_scales: Mapping[str, float] = field(default_factory=dict)
    rotation_weight: float = 1.0
    max_penetration: float = 0.005
    drift_weight: float = 1.0
    position_drift_scale: float = 0.02
    rotation_drift_scale_deg: float = 10.0
    drift_rotation_weight: float = 1.0
    initial_penetration_window: float = 0.1
    terminal_contact_window: float = 0.1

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
            rotation_weight=float(data.get("rotation_weight", 1.0)),
            max_penetration=float(data.get("max_penetration", 0.005)),
            drift_weight=float(data.get("drift_weight", 1.0)),
            position_drift_scale=float(data.get("position_drift_scale", 0.02)),
            rotation_drift_scale_deg=float(data.get("rotation_drift_scale_deg", 10.0)),
            drift_rotation_weight=float(data.get("drift_rotation_weight", 1.0)),
            initial_penetration_window=float(
                data.get("initial_penetration_window", 0.1)
            ),
            terminal_contact_window=float(
                data.get("terminal_contact_window", 0.1)
            ),
        )
        scales = [
            config.linear_scale_default,
            config.angular_scale_default,
            config.position_drift_scale,
            config.rotation_drift_scale_deg,
            *config.linear_scales.values(),
            *config.angular_scales.values(),
        ]
        if any(not np.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("objective scales must be finite and positive")
        non_negative = {
            "rotation_weight": config.rotation_weight,
            "max_penetration": config.max_penetration,
            "drift_weight": config.drift_weight,
            "drift_rotation_weight": config.drift_rotation_weight,
        }
        for name, value in non_negative.items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"objective.{name} must be finite and non-negative")
        windows = {
            "initial_penetration_window": config.initial_penetration_window,
            "terminal_contact_window": config.terminal_contact_window,
        }
        for name, value in windows.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"objective.{name} must be finite and positive")
        return config

    def linear_scale(self, name: str) -> float:
        return self.linear_scales.get(name, self.linear_scale_default)

    def angular_scale(self, name: str) -> float:
        return self.angular_scales.get(name, self.angular_scale_default)


@dataclass(frozen=True)
class QDEarlyStopConfig:
    enabled: bool = False
    top_k: int = 16
    min_iterations: int = 30
    patience: int = 5
    min_delta: float = 0.05
    min_best_quality: float = 0.8

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "QDEarlyStopConfig":
        config = cls(
            enabled=bool(data.get("enabled", False)),
            top_k=int(data.get("top_k", 16)),
            min_iterations=int(data.get("min_iterations", 30)),
            patience=int(data.get("patience", 5)),
            min_delta=float(data.get("min_delta", 0.05)),
            min_best_quality=float(data.get("min_best_quality", 0.8)),
        )
        if min(config.top_k, config.min_iterations, config.patience) < 1:
            raise ValueError(
                "qd.early_stop top_k, min_iterations, and patience must be positive"
            )
        if not np.isfinite(config.min_delta) or config.min_delta < 0.0:
            raise ValueError("qd.early_stop.min_delta must be finite and non-negative")
        if not np.isfinite(config.min_best_quality):
            raise ValueError("qd.early_stop.min_best_quality must be finite")
        return config


@dataclass(frozen=True)
class PhysicsFeedbackConfig:
    enabled: bool = False
    sigma: float = 0.05
    bound_slack: float = 0.0

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PhysicsFeedbackConfig":
        allowed = {"enabled", "sigma", "bound_slack"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown qd.physics_feedback fields: {sorted(unknown)}")
        config = cls(
            enabled=bool(data.get("enabled", False)),
            sigma=float(data.get("sigma", 0.05)),
            bound_slack=float(data.get("bound_slack", 0.0)),
        )
        if not np.isfinite(config.sigma) or config.sigma <= 0.0:
            raise ValueError("qd.physics_feedback.sigma must be finite and positive")
        if not np.isfinite(config.bound_slack) or config.bound_slack < 0.0:
            raise ValueError(
                "qd.physics_feedback.bound_slack must be finite and non-negative"
            )
        return config


@dataclass(frozen=True)
class QDConfig:
    seed: int = 42
    iterations: int = 30
    single_object_emitters: int = 128
    multi_object_emitters: int = 64
    emitter_batch_size: int = 16
    grid_cells: int = 256
    es_sigma0: float = 0.15
    iso_sigma: float = 0.15
    line_sigma: float = 0.1
    x0_spread: float = 0.2
    early_stop: QDEarlyStopConfig = field(default_factory=QDEarlyStopConfig)
    physics_feedback: PhysicsFeedbackConfig = field(
        default_factory=PhysicsFeedbackConfig
    )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "QDConfig":
        allowed = {
            "seed",
            "iterations",
            "single_object_emitters",
            "multi_object_emitters",
            "emitter_batch_size",
            "grid_cells",
            "es_sigma0",
            "iso_sigma",
            "line_sigma",
            "x0_spread",
            "early_stop",
            "physics_feedback",
        }
        # Historical run_config.json snapshots may contain the former rollout
        # batch limit. Ignore it so saved archives can still be replayed.
        unknown = set(data) - allowed - {"max_worlds_per_batch"}
        if unknown:
            raise ValueError(f"Unknown qd fields: {sorted(unknown)}")

        config = cls(
            seed=int(data.get("seed", 42)),
            iterations=int(data.get("iterations", 30)),
            single_object_emitters=int(data.get("single_object_emitters", 128)),
            multi_object_emitters=int(data.get("multi_object_emitters", 64)),
            emitter_batch_size=int(data.get("emitter_batch_size", 16)),
            grid_cells=int(data.get("grid_cells", 256)),
            es_sigma0=float(data.get("es_sigma0", 0.15)),
            iso_sigma=float(data.get("iso_sigma", 0.15)),
            line_sigma=float(data.get("line_sigma", 0.1)),
            x0_spread=float(data.get("x0_spread", 0.2)),
            early_stop=QDEarlyStopConfig.from_mapping(data.get("early_stop", {})),
            physics_feedback=PhysicsFeedbackConfig.from_mapping(
                data.get("physics_feedback", {})
            ),
        )
        counts = (
            config.iterations,
            config.emitter_batch_size,
            config.grid_cells,
        )
        if min(counts) < 1:
            raise ValueError("QD iteration, batch, and grid counts must be positive")
        if min(config.single_object_emitters, config.multi_object_emitters) < 4:
            raise ValueError("QD stages require at least four emitters")
        if (
            config.physics_feedback.enabled
            and min(config.single_object_emitters, config.multi_object_emitters) < 5
        ):
            raise ValueError(
                "Physics feedback requires at least five emitters per QD stage"
            )
        sigmas = (config.es_sigma0, config.iso_sigma, config.line_sigma)
        if any(not np.isfinite(value) or value <= 0.0 for value in sigmas):
            raise ValueError("QD emitter sigmas must be finite and positive")
        if not np.isfinite(config.x0_spread) or config.x0_spread < 0.0:
            raise ValueError("qd.x0_spread must be finite and non-negative")
        return config


@dataclass(frozen=True)
class DiversityConfig:
    """Pose coordinates retained as QD diversity for each descriptor object.

    The descriptor source is deliberately not configurable: it is always the
    pre-simulation sampled pose. The stage sampler selects which optimized
    objects contribute descriptor entries.
    """

    translation_axes: tuple[int, ...] = (0, 1, 2)
    rotation_axes: tuple[int, ...] = ()

    @property
    def dimensions_per_object(self) -> int:
        return len(self.translation_axes) + len(self.rotation_axes)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "DiversityConfig":
        # ``relative_poses`` appeared in saved configs before stage membership
        # became an invariant. Ignore it so archived runs remain viewable.
        unknown = set(data) - {"translation", "rotation", "relative_poses"}
        if unknown:
            raise ValueError(
                "diversity only accepts translation and rotation axes; "
                f"unknown fields: {sorted(unknown)}"
            )
        config = cls(
            translation_axes=_descriptor_axes(
                data.get("translation", ("x", "y", "z")),
                name="diversity.translation",
            ),
            rotation_axes=_descriptor_axes(
                data.get("rotation", ()), name="diversity.rotation"
            ),
        )
        if config.dimensions_per_object == 0:
            raise ValueError(
                "diversity must retain at least one translation or rotation axis"
            )
        return config


def _descriptor_axes(value: Any, *, name: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list containing x, y, and/or z")
    lookup = {"x": 0, "y": 1, "z": 2}
    labels = tuple(str(axis).lower() for axis in value)
    invalid = [axis for axis in labels if axis not in lookup]
    if invalid:
        raise ValueError(f"{name} contains invalid axes: {invalid}")
    if len(labels) != len(set(labels)):
        raise ValueError(f"{name} must not contain duplicate axes")
    return tuple(lookup[axis] for axis in labels)


@dataclass(frozen=True)
class ValidationConfig:
    enabled: bool = True
    duration: float = 1.0
    batch_size: int = 16
    top_k_per_stage: int = 10
    quality_threshold: float = 0.8
    max_composites: int = 4096
    objective_all_objects: bool = False
    composition_strategy: str = "cartesian"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ValidationConfig":
        config = cls(
            enabled=bool(data.get("enabled", True)),
            duration=float(data.get("duration", 1.0)),
            batch_size=max(1, int(data.get("batch_size", 16))),
            top_k_per_stage=max(1, int(data.get("top_k_per_stage", 10))),
            max_composites=max(1, int(data.get("max_composites", 4096))),
            quality_threshold=float(data.get("quality_threshold", 0.8)),
            objective_all_objects=bool(data.get("objective_all_objects", False)),
            composition_strategy=str(data.get("composition_strategy", "cartesian")),
        )
        if config.composition_strategy not in ("cartesian", "grouped"):
            raise ValueError("validation.composition_strategy must be cartesian or grouped")
        if not np.isfinite(config.duration) or config.duration <= 0.0:
            raise ValueError("validation.duration must be finite and positive")
        if not np.isfinite(config.quality_threshold) or not (
            0.0 < config.quality_threshold <= 1.0
        ):
            raise ValueError(
                "validation.quality_threshold must be greater than 0 and at most 1"
            )
        return config


@dataclass(frozen=True)
class VisualizationConfig:
    enabled: bool = False
    source: str = "archive_top_elites"
    top_k: int = 10
    headless: bool = True
    video_fps: int = 30
    save_video: bool = True
    archive_heatmaps: bool = False
    quality_landscape: bool = False
    landscape_grid_size: int = 100
    landscape_bandwidth_bins: float = 4.0
    landscape_min_density: float = 0.10
    landscape_export_png: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "VisualizationConfig":
        allowed = {
            "enabled",
            "source",
            "top_k",
            "headless",
            "video_fps",
            "save_video",
            "archive_heatmaps",
            "quality_landscape",
            "landscape_grid_size",
            "landscape_bandwidth_bins",
            "landscape_min_density",
            "landscape_export_png",
        }
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown visualization fields: {sorted(unknown)}")

        source = str(data.get("source", "archive_top_elites"))
        source_aliases = {
            "archive_top": "archive_top_elites",
            "archive_top10": "archive_top_elites",
            "archive_top_elites": "archive_top_elites",
            "physics_feedback_ask": "physics_feedback_ask",
        }
        if source not in source_aliases:
            raise ValueError(
                "visualization.source must be archive_top_elites or "
                "physics_feedback_ask"
            )

        config = cls(
            enabled=bool(data.get("enabled", False)),
            source=source_aliases[source],
            top_k=int(data.get("top_k", 10)),
            headless=bool(data.get("headless", True)),
            video_fps=int(data.get("video_fps", 30)),
            save_video=bool(data.get("save_video", True)),
            archive_heatmaps=bool(data.get("archive_heatmaps", False)),
            quality_landscape=bool(data.get("quality_landscape", False)),
            landscape_grid_size=int(data.get("landscape_grid_size", 100)),
            landscape_bandwidth_bins=float(
                data.get("landscape_bandwidth_bins", 4.0)
            ),
            landscape_min_density=float(data.get("landscape_min_density", 0.10)),
            landscape_export_png=bool(data.get("landscape_export_png", True)),
        )
        if config.top_k < 1:
            raise ValueError("visualization.top_k must be positive")
        if config.video_fps < 1:
            raise ValueError("visualization.video_fps must be positive")
        if config.landscape_grid_size < 20:
            raise ValueError("visualization.landscape_grid_size must be at least 20")
        if (
            not np.isfinite(config.landscape_bandwidth_bins)
            or config.landscape_bandwidth_bins <= 0.0
        ):
            raise ValueError(
                "visualization.landscape_bandwidth_bins must be finite and positive"
            )
        if (
            not np.isfinite(config.landscape_min_density)
            or config.landscape_min_density <= 0.0
        ):
            raise ValueError(
                "visualization.landscape_min_density must be finite and positive"
            )
        return config


@dataclass(frozen=True)
class MeshConfig:
    reconstruction_dir: Path
    coacd_threshold: float = 0.03
    coacd_preprocess_resolution: int = 100
    coacd_max_hull_vertices: int = 64
    render_collision_proxies: bool = False
    pose_source: str = "raw"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, repository: Path) -> "MeshConfig":
        reconstruction_dir = Path(data["reconstruction_dir"]).expanduser()
        if not reconstruction_dir.is_absolute():
            reconstruction_dir = repository / reconstruction_dir
        config = cls(
            reconstruction_dir=reconstruction_dir.resolve(),
            coacd_threshold=float(data.get("coacd_threshold", 0.03)),
            coacd_preprocess_resolution=int(
                data.get("coacd_preprocess_resolution", 100)
            ),
            coacd_max_hull_vertices=int(data.get("coacd_max_hull_vertices", 64)),
            render_collision_proxies=bool(data.get("render_collision_proxies", False)),
            pose_source=str(data.get("pose_source", "raw")),
        )
        if config.pose_source not in {"raw", "optimized"}:
            raise ValueError("meshes.pose_source must be raw or optimized")
        if config.coacd_threshold <= 0.0:
            raise ValueError("meshes.coacd_threshold must be positive")
        if config.coacd_preprocess_resolution < 1:
            raise ValueError("meshes.coacd_preprocess_resolution must be positive")
        if config.coacd_max_hull_vertices < 4:
            raise ValueError("meshes.coacd_max_hull_vertices must be at least 4")
        return config


def _signature_blob(digest: Any, label: str, value: Any) -> None:
    """Add one unambiguous, length-delimited value to a geometry digest."""
    encoded_label = label.encode("utf-8")
    digest.update(len(encoded_label).to_bytes(8, "little"))
    digest.update(encoded_label)
    digest.update(len(value).to_bytes(8, "little"))
    digest.update(value)


def _signature_array(
    digest: Any,
    label: str,
    value: Any | None,
    *,
    dtype: np.dtype | type | None = None,
) -> None:
    if value is None:
        _signature_blob(digest, label, b"<none>")
        return
    array = np.asarray(value, dtype=dtype)
    if array.dtype.hasobject:
        raise TypeError(f"{label} cannot contain Python objects")
    if array.dtype.byteorder == ">" or (
        array.dtype.byteorder == "=" and not np.little_endian
    ):
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    array = np.ascontiguousarray(array)
    metadata = json.dumps(
        {"dtype": array.dtype.str, "shape": array.shape},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    _signature_blob(digest, f"{label}.metadata", metadata)
    _signature_blob(digest, f"{label}.data", memoryview(array).cast("B"))


def _signature_scalar(digest: Any, label: str, value: Any | None) -> None:
    _signature_blob(
        digest,
        label,
        json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8"),
    )


def _freeze_mesh_arrays(mesh: newton.Mesh) -> None:
    """Make the authored numpy data owned by a Newton mesh read-only."""
    for attribute in ("vertices", "indices", "normals", "uvs", "texture"):
        value = getattr(mesh, attribute, None)
        if isinstance(value, np.ndarray):
            value.setflags(write=False)


def _update_mesh_signature(
    digest: Any,
    label: str,
    mesh: newton.Mesh,
    *,
    include_render_attributes: bool,
) -> None:
    _signature_array(digest, f"{label}.vertices", mesh.vertices, dtype=np.float32)
    _signature_array(digest, f"{label}.indices", mesh.indices, dtype=np.int32)
    _signature_array(digest, f"{label}.normals", mesh.normals, dtype=np.float32)
    _signature_array(digest, f"{label}.uvs", mesh.uvs, dtype=np.float32)
    _signature_scalar(digest, f"{label}.is_solid", bool(mesh.is_solid))
    _signature_scalar(digest, f"{label}.maxhullvert", int(mesh.maxhullvert))
    _signature_scalar(
        digest,
        f"{label}.enable_surface_velocity",
        bool(mesh.enable_surface_velocity),
    )
    if not include_render_attributes:
        return

    color = getattr(mesh, "color", None)
    _signature_array(
        digest,
        f"{label}.color",
        None if color is None else np.asarray(color),
        dtype=np.float32,
    )
    for attribute in ("roughness", "metallic", "opacity"):
        value = getattr(mesh, attribute, None)
        _signature_scalar(
            digest,
            f"{label}.{attribute}",
            None if value is None else float(value),
        )
    _signature_array(
        digest,
        f"{label}.texture_transform",
        getattr(mesh, "texture_transform", None),
        dtype=np.float64,
    )
    texture = getattr(mesh, "texture", None)
    if isinstance(texture, np.ndarray):
        _signature_scalar(digest, f"{label}.texture_kind", "array")
        _signature_array(digest, f"{label}.texture", texture)
    elif texture is None:
        _signature_scalar(digest, f"{label}.texture_kind", None)
    else:
        texture_path = Path(str(texture)).expanduser()
        if texture_path.is_file():
            _signature_scalar(digest, f"{label}.texture_kind", "file")
            _signature_blob(digest, f"{label}.texture", texture_path.read_bytes())
        else:
            _signature_scalar(digest, f"{label}.texture_kind", "identifier")
            _signature_scalar(digest, f"{label}.texture", str(texture))


@dataclass(frozen=True, eq=False)
class ObjectGeometry:
    """Immutable geometry and inertial data shared by one or more hypotheses."""

    mesh: newton.Mesh
    convex_parts: tuple[newton.Mesh, ...]
    mass: float
    com: np.ndarray
    inertia: np.ndarray
    extents: np.ndarray
    render_collision_proxies: bool = False
    signature: str = field(init=False)

    def __post_init__(self) -> None:
        convex_parts = tuple(self.convex_parts)
        if not convex_parts:
            raise ValueError("ObjectGeometry.convex_parts must not be empty")
        mass = float(self.mass)
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("ObjectGeometry.mass must be finite and positive")
        com = self._readonly_vector(self.com, (3,), "com")
        inertia = self._readonly_vector(self.inertia, (3, 3), "inertia")
        extents = self._readonly_vector(self.extents, (3,), "extents")
        if np.any(extents < 0.0):
            raise ValueError("ObjectGeometry.extents must be non-negative")

        _freeze_mesh_arrays(self.mesh)
        for part in convex_parts:
            _freeze_mesh_arrays(part)

        object.__setattr__(self, "convex_parts", convex_parts)
        object.__setattr__(self, "mass", mass)
        object.__setattr__(self, "com", com)
        object.__setattr__(self, "inertia", inertia)
        object.__setattr__(self, "extents", extents)
        object.__setattr__(
            self, "render_collision_proxies", bool(self.render_collision_proxies)
        )
        object.__setattr__(self, "signature", self._compute_signature())

    @staticmethod
    def _readonly_vector(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
        array = np.array(value, dtype=np.float64, copy=True)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError(
                f"ObjectGeometry.{name} must be a finite array with shape {shape}"
            )
        array.setflags(write=False)
        return array

    def _compute_signature(self) -> str:
        digest = hashlib.sha256()
        _signature_scalar(digest, "geometry_signature_version", 1)
        _update_mesh_signature(
            digest, "visual_mesh", self.mesh, include_render_attributes=True
        )
        _signature_scalar(digest, "convex_part_count", len(self.convex_parts))
        for part_index, part in enumerate(self.convex_parts):
            _update_mesh_signature(
                digest,
                f"convex_parts.{part_index}",
                part,
                include_render_attributes=self.render_collision_proxies,
            )
        _signature_array(digest, "mass", self.mass, dtype=np.float64)
        _signature_array(digest, "com", self.com, dtype=np.float64)
        _signature_array(digest, "inertia", self.inertia, dtype=np.float64)
        _signature_array(digest, "extents", self.extents, dtype=np.float64)
        _signature_scalar(
            digest, "render_collision_proxies", self.render_collision_proxies
        )
        return digest.hexdigest()

    @property
    def geometry_signature(self) -> str:
        """Descriptive alias used by batch-topology code."""
        return self.signature

    @property
    def visual_mesh(self) -> newton.Mesh:
        return self.mesh


@dataclass
class ObjectAsset:
    name: str
    geometry: ObjectGeometry
    nominal_pose: np.ndarray
    source_path: str
    parameter_path: str
    coacd_path: str
    scale: np.ndarray
    translation: np.ndarray
    rotation_wxyz: np.ndarray
    pose_frame: str
    local_frame_convention: str
    world_reconstruction_error: float | None

    @property
    def mesh(self) -> newton.Mesh:
        return self.geometry.mesh

    @property
    def convex_parts(self) -> tuple[newton.Mesh, ...]:
        return self.geometry.convex_parts

    @property
    def mass(self) -> float:
        return self.geometry.mass

    @property
    def com(self) -> np.ndarray:
        return self.geometry.com

    @property
    def inertia(self) -> np.ndarray:
        return self.geometry.inertia

    @property
    def extents(self) -> np.ndarray:
        return self.geometry.extents

    @property
    def render_collision_proxies(self) -> bool:
        return self.geometry.render_collision_proxies

    @property
    def geometry_signature(self) -> str:
        return self.geometry.signature


@dataclass
class WorldHypothesis:
    poses: dict[str, np.ndarray]
    geometries: Mapping[str, ObjectGeometry] = field(default_factory=dict)

    def copy(self) -> "WorldHypothesis":
        return WorldHypothesis(
            poses={name: value.copy() for name, value in self.poses.items()},
            geometries=dict(self.geometries),
        )


@dataclass(frozen=True)
class StagePlan:
    """
    优化对象：unit
    仿真时固定的条件对象：conditioned_on（不参与 pose 坐标变换）
    """

    index: int
    unit: tuple[str, ...]
    conditioned_on: tuple[str, ...]
    explicit_required_contacts: tuple[tuple[str, str], ...] | None = None
    explicit_allowed_contacts: tuple[tuple[str, str], ...] | None = None

    @property
    def name(self) -> str:
        return f"stage_{self.index + 1}_{'_'.join(self.unit)}"

    @property
    def required_contact_pairs(self) -> tuple[tuple[str, str], ...]:
        if self.explicit_required_contacts is not None:
            return self.explicit_required_contacts
        return tuple(
            (object_name, parent_name)
            for object_name in self.unit
            for parent_name in self.conditioned_on
        )

    @property
    def allowed_contact_pairs(self) -> tuple[tuple[str, str], ...]:
        if self.explicit_allowed_contacts is not None:
            return self.explicit_allowed_contacts
        return tuple(
            (self.unit[first], self.unit[second])
            for first in range(len(self.unit))
            for second in range(first + 1, len(self.unit))
        )

    def contact_constraints(
        self, collision_objects: Sequence[str]
    ) -> "ContactConstraints":
        """Classify contacts involving this stage's optimized objects."""
        objects = tuple(dict.fromkeys(collision_objects))
        missing = (set(self.unit) | set(self.conditioned_on)) - set(objects)
        if missing:
            raise ValueError(
                f"{self.name}: contact objects are not simulated: {sorted(missing)}"
            )

        required = self.required_contact_pairs
        allowed = self.allowed_contact_pairs
        classified = {frozenset(pair) for pair in (*required, *allowed)}
        forbidden = []
        seen = set()
        for unit_name in self.unit:
            for other_name in objects:
                key = frozenset((unit_name, other_name))
                if unit_name == other_name or key in classified or key in seen:
                    continue
                forbidden.append((unit_name, other_name))
                seen.add(key)
        return ContactConstraints(required, allowed, tuple(forbidden))


@dataclass(frozen=True)
class ContactConstraints:
    required: tuple[tuple[str, str], ...]
    allowed: tuple[tuple[str, str], ...]
    forbidden: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DescriptorEntry:
    object_name: str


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
    def __init__(self, config: MeshConfig, *, read_only: bool = False):
        self.config = config
        self.read_only = read_only

    def load(self, object_names: Sequence[str]) -> dict[str, ObjectAsset]:
        names = tuple(dict.fromkeys(object_names))
        if not names:
            raise ValueError("Cannot load an empty object catalog")
        if len(names) != len(tuple(object_names)):
            raise ValueError("Object catalog names must be unique")
        if PLANE in names:
            raise ValueError(f"{PLANE!r} is a fixed root, not a mesh object")
        required_files = ["result.obj", "params.npz"]
        if self.config.pose_source == "optimized":
            required_files.append("pose_optimization/optimized_params.npz")
        missing = [
            self.config.reconstruction_dir / name / filename
            for name in names
            for filename in required_files
            if not (self.config.reconstruction_dir / name / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing MV-SAM3D reconstruction files:\n" + "\n".join(map(str, missing))
            )
        return {name: self._load_object(name) for name in names}

    def _load_object(self, name: str) -> ObjectAsset:
        object_dir = self.config.reconstruction_dir / name
        source_path = object_dir / "result.obj"
        parameter_path = object_dir / "params.npz"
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
            pose_frame = self._parameter_string(
                parameters, "pose_frame", parameter_path
            )
            rotation_convention = self._parameter_string(
                parameters, "rotation_convention", parameter_path
            )
            local_frame_convention = self._parameter_string(
                parameters, "local_frame_convention", parameter_path
            )
            if self.config.pose_source == "optimized":
                if "camera_to_world" not in parameters:
                    raise ValueError(f"{parameter_path}: optimized pose requires camera_to_world")
                camera_to_world = np.asarray(parameters["camera_to_world"], dtype=np.float64)
        if pose_frame != "newton_world":
            raise ValueError(
                f"{parameter_path}:pose_frame must be 'newton_world', got "
                f"{pose_frame!r}"
            )
        if rotation_convention != "wxyz":
            raise ValueError(
                f"{parameter_path}:rotation_convention must be 'wxyz', got "
                f"{rotation_convention!r}"
            )
        if local_frame_convention != SAM3D_FRAME_CONVENTION:
            raise ValueError(
                f"{parameter_path}:local_frame_convention must be "
                f"{SAM3D_FRAME_CONVENTION!r}, got {local_frame_convention!r}"
            )
        if self.config.pose_source == "optimized":
            parameter_path = object_dir / "pose_optimization" / "optimized_params.npz"
            if not parameter_path.is_file():
                raise FileNotFoundError(parameter_path)
            with np.load(parameter_path, allow_pickle=False) as parameters:
                scale = self._parameter_vector(parameters, "scale", 3, parameter_path)
                optimized_pose = sam3d_camera_pose_to_newton_world(
                    camera_to_world,
                    self._parameter_vector(parameters, "translation", 3, parameter_path),
                    self._parameter_vector(parameters, "rotation", 4, parameter_path),
                )
            translation = optimized_pose[:3, 3]
            rotation_wxyz = Rotation.from_matrix(optimized_pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return self._build_asset(
            name,
            mesh,
            source_path=source_path,
            parameter_path=parameter_path,
            scale=scale,
            translation=translation,
            rotation_wxyz=rotation_wxyz,
            pose_frame=pose_frame,
            local_frame_convention=local_frame_convention,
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

    @staticmethod
    def _parameter_string(parameters: Mapping[str, Any], key: str, path: Path) -> str:
        if key not in parameters:
            raise KeyError(f"{path} does not contain {key}")
        value = np.asarray(parameters[key])
        if value.size != 1:
            raise ValueError(f"{path}:{key} must contain one string")
        return str(value.reshape(()).item())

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
        pose_frame: str,
        local_frame_convention: str,
    ) -> ObjectAsset:
        local_vertices = sam3d_local_vertices(mesh.vertices, scale).astype(np.float32)
        extents = local_vertices.max(axis=0) - local_vertices.min(axis=0)
        local_mesh = mesh.copy()
        local_mesh.vertices = local_vertices
        normals = np.asarray(local_mesh.vertex_normals, dtype=np.float32)
        uvs, texture = _texture_data(local_mesh)
        newton_mesh = newton.Mesh(
            vertices=local_vertices,
            indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
            normals=normals,
            uvs=uvs,
            compute_inertia=False,
            is_solid=True,
            color=(1.0, 1.0, 1.0) if texture is not None else UNTEXTURED_MESH_COLOR,
            texture=texture,
        )
        if texture is not None:
            # Newton samples only part of in-memory textures for its default
            # hash.  These atlas images have similar borders, so use every
            # pixel to prevent the white and red cups from sharing a material.
            newton_mesh._texture_hash = _full_texture_hash(texture)
        coacd_path, convex_parts, mass, com, inertia = self._build_coacd_meshes(
            name, source_path, scale
        )
        nominal_pose = newton_world_pose(translation, rotation_wxyz)
        # object_world.obj was exported with the raw SAM3D pose. It cannot
        # serve as a reconstruction oracle for an optimized initialization.
        reconstruction_error = (
            self._world_reconstruction_error(name, local_vertices, nominal_pose)
            if self.config.pose_source == "raw" else None
        )
        return ObjectAsset(
            name=name,
            geometry=ObjectGeometry(
                mesh=newton_mesh,
                convex_parts=convex_parts,
                mass=mass,
                com=com,
                inertia=inertia,
                extents=extents,
                render_collision_proxies=self.config.render_collision_proxies,
            ),
            nominal_pose=nominal_pose,
            source_path=str(source_path),
            parameter_path=str(parameter_path),
            coacd_path=coacd_path,
            scale=scale.copy(),
            translation=translation.copy(),
            rotation_wxyz=rotation_wxyz.copy(),
            pose_frame=pose_frame,
            local_frame_convention=local_frame_convention,
            world_reconstruction_error=reconstruction_error,
        )

    def _build_coacd_meshes(
        self, name: str, input_path: Path, scale: np.ndarray
    ) -> tuple[str, tuple[newton.Mesh, ...], float, np.ndarray, np.ndarray]:
        from sim_newton_world.src.mesh_utils import coacd_convex_decomposition

        output_hint = input_path.with_name(f"{input_path.stem}_coacd.obj")
        if self.read_only:
            if not output_hint.is_file():
                raise FileNotFoundError(output_hint)
            output_path = output_hint.resolve()
        else:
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
        local_parts = tuple(
            trimesh.Trimesh(
                vertices=sam3d_local_vertices(part.vertices, scale),
                faces=part.faces,
                process=False,
            )
            for part in parts
        )
        inertial_mesh = trimesh.util.concatenate(local_parts)
        if not inertial_mesh.is_watertight or not inertial_mesh.is_volume:
            raise ValueError(
                f"CoACD inertial mesh is not a watertight volume: {output_path}"
            )
        properties = inertial_mesh.mass_properties
        convex_parts = tuple(
            newton.Mesh(
                vertices=np.asarray(part.vertices, dtype=np.float32),
                indices=np.asarray(part.faces, dtype=np.int32).reshape(-1),
                compute_inertia=False,
                is_solid=True,
                maxhullvert=self.config.coacd_max_hull_vertices,
                color=_collision_proxy_debug_color(name, part_index),
            )
            for part_index, part in enumerate(local_parts)
        )
        print(
            f"[coacd] object={name}, parts={len(convex_parts)}, "
            f"proxy={output_path}",
            flush=True,
        )
        return (
            str(output_path),
            convex_parts,
            float(properties["mass"]),
            np.asarray(properties["center_mass"], dtype=np.float64),
            np.asarray(properties["inertia"], dtype=np.float64),
        )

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
    def __init__(
        self,
        optimization_plan_path: Path,
        *,
        relations_path: Path | None = None,
        touch_policy: str = "strong",
        required_contact_pairs: Sequence[Sequence[str]] = (),
    ):
        if touch_policy not in {"strong", "required", "allowed"}:
            raise ValueError("touch_policy must be strong, required, or allowed")
        self.touch_policy = touch_policy
        self.required_contact_overrides = set()
        for pair in required_contact_pairs:
            if (isinstance(pair, str) or len(pair) != 2
                    or not all(isinstance(name, str) and name for name in pair)
                    or pair[0] == pair[1]):
                raise ValueError(f"Invalid required contact pair: {pair!r}")
            self.required_contact_overrides.add(frozenset(pair))
        self.relations = (json.loads(relations_path.read_text(encoding="utf-8"))["relations"]
                          if relations_path is not None else None)
        if self.relations is None and (touch_policy != "strong" or self.required_contact_overrides):
            raise ValueError("Contact overrides require scene_graph.relations_path")
        if self.relations is not None:
            graph_pairs = {frozenset((edge["source"], edge["target"])) for edge in self.relations}
            unknown = self.required_contact_overrides - graph_pairs
            if unknown:
                raise ValueError(f"Required contact pairs missing from scene graph: {sorted(map(sorted, unknown))}")
        plan_data = json.loads(optimization_plan_path.read_text(encoding="utf-8"))
        steps = plan_data.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError(
                f"{optimization_plan_path}: steps must be a non-empty list"
            )
        stages = []
        joint_members = {}
        for index, step in enumerate(steps):
            stage = self._stage(index, step, joint_members)
            stages.append(stage)
            if len(stage.unit) > 1:
                joint_id = "joint:" + "+".join(sorted(stage.unit))
                joint_members[joint_id] = stage.unit
        self.stages = tuple(stages)
        self.object_names = self._object_names()
        assigned_required = {
            frozenset(pair) for stage in self.stages for pair in stage.required_contact_pairs
        }
        requested_required = set(self.required_contact_overrides)
        if self.touch_policy == "required":
            requested_required.update(
                frozenset((edge["source"], edge["target"]))
                for edge in self.relations if edge["relation"] == "touch"
            )
        unassigned = requested_required - assigned_required
        if unassigned:
            raise ValueError(f"Required contact pairs are absent from all optimization stages: {sorted(map(sorted, unassigned))}")
        declared_order = plan_data.get("optimization_order")
        if declared_order is not None:
            expected_order = [list(stage.unit) for stage in self.stages]
            if declared_order != expected_order:
                raise ValueError(
                    f"{optimization_plan_path}: optimization_order does not match steps"
                )

    def contact_constraints(
        self, collision_objects: Sequence[str]
    ) -> ContactConstraints:
        """Classify full-scene pairs, with Required/Allowed taking precedence."""
        objects = tuple(dict.fromkeys(collision_objects))
        object_set = set(objects)
        plan_objects = {
            name
            for stage in self.stages
            for name in (*stage.unit, *stage.conditioned_on)
        }
        missing = plan_objects - object_set
        if missing:
            raise ValueError(
                f"Optimization-plan contact objects are not simulated: {sorted(missing)}"
            )
        required = self._unique_pairs(
            pair for stage in self.stages for pair in stage.required_contact_pairs
        )
        required_keys = {frozenset(pair) for pair in required}
        allowed = self._unique_pairs(
            pair
            for stage in self.stages
            for pair in stage.allowed_contact_pairs
            if frozenset(pair) not in required_keys
        )
        classified = required_keys | {frozenset(pair) for pair in allowed}
        optimized = {name for stage in self.stages for name in stage.unit}
        forbidden = self._unique_pairs(
            (objects[first], objects[second])
            for first in range(len(objects))
            for second in range(first + 1, len(objects))
            if (objects[first] in optimized or objects[second] in optimized)
            and frozenset((objects[first], objects[second])) not in classified
        )
        return ContactConstraints(required, allowed, forbidden)

    def _stage(
        self, index: int, step: Mapping[str, Any],
        joint_members: Mapping[str, tuple[str, ...]],
    ) -> StagePlan:
        unit = tuple(step["unit"])
        conditioned = tuple(step.get("conditioned_on", ()))
        if not unit or len(unit) != len(set(unit)):
            raise ValueError(
                f"Optimization step {index}: unit must be non-empty and unique"
            )
        if PLANE in unit:
            raise ValueError(
                f"Optimization step {index}: {PLANE!r} cannot be optimized"
            )
        if len(conditioned) != len(set(conditioned)):
            raise ValueError(
                f"Optimization step {index}: conditioned_on entries must be unique"
            )
        conditioned = expand_conditioning_objects(conditioned, joint_members, step_index=index)
        overlap = set(unit) & set(conditioned)
        if overlap:
            raise ValueError(
                f"Optimization step {index}: unit and conditioned_on overlap: "
                f"{sorted(overlap)}"
            )

        if self.relations is None:
            return StagePlan(index, unit, conditioned)
        active = set(unit) | set(conditioned)
        required = []
        allowed = []
        for relation in self.relations:
            source, target = relation["source"], relation["target"]
            if not {source, target} <= active or not ({source, target} & set(unit)):
                continue
            pair = (target, source)
            required_touch = relation["relation"] == "touch" and (
                self.touch_policy == "required"
                or (self.touch_policy == "strong" and relation.get("coupling_strength") == "strong")
            )
            if (frozenset(pair) in self.required_contact_overrides
                    or relation["relation"] in ("stack", "lean", "hanging")
                    or required_touch):
                required.append(pair)
            else:
                allowed.append(pair)
        required = self._unique_pairs(required)
        required_keys = {frozenset(pair) for pair in required}
        allowed = self._unique_pairs(pair for pair in allowed if frozenset(pair) not in required_keys)
        return StagePlan(index, unit, conditioned, required, allowed)

    def _object_names(self) -> tuple[str, ...]:
        names = []
        seen = set()
        for stage in self.stages:
            for name in (*stage.unit, *stage.conditioned_on):
                if name != PLANE and name not in seen:
                    names.append(name)
                    seen.add(name)
        optimized = [name for stage in self.stages for name in stage.unit]
        duplicates = sorted(
            name for name in set(optimized) if optimized.count(name) > 1
        )
        if duplicates:
            raise ValueError(
                f"Objects may appear in only one optimization unit: {duplicates}"
            )
        return tuple(names)

    @staticmethod
    def _unique_pairs(
        pairs: Iterable[tuple[str, str]],
    ) -> tuple[tuple[str, str], ...]:
        unique = []
        seen = set()
        for pair in pairs:
            key = frozenset(pair)
            if len(key) != 2:
                raise ValueError(f"Contact pair must contain two objects: {pair}")
            if key not in seen:
                unique.append(pair)
                seen.add(key)
        return tuple(unique)


class HypothesisCodec:
    """Encode poses relative to a reference; without bounds, use metres/radians.

    References define coordinates only. Encoding and decoding never clip poses.
    """

    POSE_PARAMETERS = 6

    def __init__(
        self,
        plan: StagePlan,
        assets: Mapping[str, ObjectAsset],
        bounds: Mapping[str, SearchBounds] | None = None,
        *,
        reference_poses: Mapping[str, np.ndarray] | None = None,
    ):
        self.plan = plan
        self.assets = assets
        self.bounds = bounds
        self.reference_poses = _resolve_reference_poses(assets, reference_poses)
        self.parameters_per_object = self.POSE_PARAMETERS
        self.solution_dim = self.parameters_per_object * len(plan.unit)

    def decode(self, solution: np.ndarray) -> WorldHypothesis:
        """Decode coordinates without imposing an emitter's proposal bounds."""
        solution = np.asarray(solution, dtype=np.float64)
        if solution.shape != (self.solution_dim,):
            raise ValueError(
                f"Expected solution shape {(self.solution_dim,)}, got {solution.shape}"
            )
        if not np.all(np.isfinite(solution)):
            raise ValueError("Solution must contain only finite values")
        hypothesis = WorldHypothesis(
            poses={name: pose.copy() for name, pose in self.reference_poses.items()},
        )
        for object_index, name in enumerate(self.plan.unit):
            start = object_index * self.parameters_per_object
            values = solution[start : start + self.parameters_per_object]
            bounds = None if self.bounds is None else self.bounds[name]
            translation = values[:3] * (1.0 if bounds is None else bounds.translation)
            rotation = values[3:6] * (1.0 if bounds is None else bounds.rotation)

            local_delta = np.eye(4, dtype=np.float64)
            local_delta[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
            local_delta[:3, 3] = translation
            hypothesis.poses[name] = self.reference_poses[name] @ local_delta
        return hypothesis

    def encode(self, hypothesis: WorldHypothesis) -> np.ndarray:
        """Encode local pose deltas, optionally normalized, without clipping."""
        solution = np.empty(self.solution_dim, dtype=np.float64)
        for object_index, name in enumerate(self.plan.unit):
            if name not in hypothesis.poses:
                raise ValueError(f"Hypothesis has no pose for {name}")
            start = object_index * self.parameters_per_object
            bounds = None if self.bounds is None else self.bounds[name]
            local_delta = np.linalg.inv(self.reference_poses[name]) @ np.asarray(
                hypothesis.poses[name], dtype=np.float64
            )
            if local_delta.shape != (4, 4) or not np.all(np.isfinite(local_delta)):
                raise ValueError(
                    f"Hypothesis pose for {name} must be a finite 4x4 matrix"
                )
            solution[start : start + 3] = local_delta[:3, 3] / (
                1.0 if bounds is None else bounds.translation
            )
            solution[start + 3 : start + 6] = (
                Rotation.from_matrix(local_delta[:3, :3]).as_rotvec()
                / (1.0 if bounds is None else bounds.rotation)
            )
        return solution


class PoseDescriptor:
    """Recover local pose deltas from stage-specific reference poses."""

    def __init__(
        self,
        entries: Sequence[DescriptorEntry],
        assets: Mapping[str, ObjectAsset],
        bounds: Mapping[str, SearchBounds],
        diversity: DiversityConfig | None = None,
        *,
        reference_poses: Mapping[str, np.ndarray] | None = None,
    ):
        if not entries:
            raise ValueError("A pose descriptor needs at least one entry")
        self.entries = tuple(entries)
        self.assets = assets
        self.bounds = bounds
        self.reference_poses = _resolve_reference_poses(assets, reference_poses)
        self.diversity = diversity or DiversityConfig()
        self.dimension = self.diversity.dimensions_per_object * len(entries)

    def measure(self, hypothesis: WorldHypothesis) -> np.ndarray:
        output = []
        for entry in self.entries:
            nominal_pose = self.reference_poses[entry.object_name]
            local_delta = (
                np.linalg.inv(nominal_pose) @ hypothesis.poses[entry.object_name]
            )
            bounds = self.bounds[entry.object_name]
            translation = local_delta[:3, 3] / bounds.translation
            if self.diversity.translation_axes:
                output.append(translation[list(self.diversity.translation_axes)])
            if self.diversity.rotation_axes:
                rotation = (
                    Rotation.from_matrix(local_delta[:3, :3]).as_rotvec()
                    / bounds.rotation
                )
                output.append(rotation[list(self.diversity.rotation_axes)])
        return np.clip(np.concatenate(output), -1.0, 1.0)


def _resolve_reference_poses(
    assets: Mapping[str, ObjectAsset],
    overrides: Mapping[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    unknown = set(overrides or ()) - set(assets)
    if unknown:
        raise ValueError(f"Unknown reference-pose objects: {sorted(unknown)}")
    references = {}
    for name, asset in assets.items():
        pose = np.asarray(
            overrides[name] if overrides and name in overrides else asset.nominal_pose,
            dtype=np.float64,
        )
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError(f"Reference pose for {name} must be a finite 4x4 matrix")
        references[name] = pose.copy()
    return references
