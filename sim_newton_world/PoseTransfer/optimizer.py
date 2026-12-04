"""Local, multi-hypothesis SE(3) optimization with contact relocation."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, replace
from functools import wraps
from collections import OrderedDict
from typing import Mapping, Sequence

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.core import ObjectGeometry

from .contacts import (
    ContactCluster,
    SurfaceAnchor,
    TopologyMesh,
    detect_planar_support,
    fit_contact_plane,
    grow_contact_patch,
    transform_directions,
    transform_points,
)


def apply_local_delta(reference_pose: np.ndarray, delta: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix()
    pose[:3, 3] = delta[:3]
    return reference_pose @ pose


def pose_distance(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(first) @ second
    return (
        float(np.linalg.norm(delta[:3, 3])),
        float(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec())),
    )


@dataclass(frozen=True)
class OptimizerConfig:
    # Explicit baseline; the experiment YAML selects warp. Never auto-fallback.
    backend: str = "cpu"
    gpu_batch_size: int = 128
    collision_metric_samples: int = 4
    refinement_gap_tolerance: float = 0.00025
    refinement_normal_tolerance_deg: float = 3.0
    hypothesis_count: int = 256
    outer_iterations: int = 4
    max_nfev: int = 100
    gap_scale: float = 0.001
    normal_scale: float = 0.25
    relocation_scale: float = 0.015
    relocation_weight: float = 0.25
    collision_allowance: float = 0.0005
    collision_scale: float = 0.001
    collision_weight: float = 10.0
    translation_bound: float = 0.05
    rotation_bound_deg: float = 45.0
    null_translation: float = 0.003
    null_rotation_deg: float = 3.0
    patch_samples_per_face: int = 4
    patch_face_limit: int = 96
    global_samples_per_face: int = 1
    global_patch_face_limit: int = 256
    global_samples_per_contact: int = 96
    global_region_scales: tuple[float, ...] = (0.375, 0.625, 1.0)
    multi_combination_limit: int = 4096
    twist_samples: int = 12
    geometric_match_limit: int = 8192
    max_refinement_candidates: int = 256
    matching_normal_weight: float = 1.0
    contact_gap_tolerance: float = 0.002
    contact_normal_tolerance_deg: float = 15.0
    collision_vertex_limit: int = 96
    dedup_translation: float = 0.002
    dedup_rotation_deg: float = 2.0
    planar_coplanarity_tolerance: float = 0.002
    planar_normal_tolerance_deg: float = 15.0
    max_contact_modes: int = 16

    def __post_init__(self):
        object.__setattr__(self, "global_region_scales", tuple(self.global_region_scales))
        if self.backend not in ("cpu", "warp"):
            raise ValueError("optimizer.backend must be cpu or warp")
        if min(self.gpu_batch_size, self.hypothesis_count, self.max_refinement_candidates,
               self.outer_iterations, self.max_nfev, self.twist_samples) < 1:
            raise ValueError("Optimizer budgets and iteration counts must be positive")
        if self.collision_metric_samples < 0:
            raise ValueError("collision_metric_samples must be nonnegative")
        if any(not np.isfinite(value) or value <= 0 for value in
               (self.refinement_gap_tolerance, self.refinement_normal_tolerance_deg)):
            raise ValueError("Refinement tolerances must be finite and positive")


@dataclass(frozen=True)
class PatchSamples:
    points: np.ndarray
    normals: np.ndarray
    relocation: np.ndarray
    face_ids: np.ndarray


@dataclass(frozen=True)
class ContactTarget:
    cluster: ContactCluster
    child: PatchSamples
    parent: PatchSamples
    child_global: PatchSamples
    parent_global: PatchSamples
    child_anchor: SurfaceAnchor
    parent_anchor: SurfaceAnchor
    child_mesh: TopologyMesh
    parent_mesh: TopologyMesh | None
    mandatory: bool = True


@dataclass(frozen=True)
class _ConvexPart:
    vertices: np.ndarray
    equations: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray


@dataclass(frozen=True)
class ConvexCollisionModel:
    parts: tuple[_ConvexPart, ...]
    vertices: np.ndarray

    @classmethod
    def from_geometry(
        cls, geometry: ObjectGeometry, *, vertex_limit: int
    ) -> "ConvexCollisionModel":
        parts = []
        vertices = []
        for mesh in geometry.convex_parts:
            value = np.asarray(mesh.vertices, dtype=np.float64)
            if len(value) < 4:
                continue
            try:
                hull = ConvexHull(value)
            except Exception:
                continue
            parts.append(
                _ConvexPart(
                    vertices=value,
                    equations=np.asarray(hull.equations, dtype=np.float64),
                    minimum=value.min(axis=0),
                    maximum=value.max(axis=0),
                )
            )
            vertices.append(value)
        if not parts:
            raise ValueError("Collision geometry has no valid convex parts")
        # Keep every proxy vertex for collision filtering.  Sampling a handful
        # across dozens of CoACD parts can entirely miss a penetrating part.
        unique = np.unique(np.concatenate(vertices, axis=0), axis=0)
        return cls(tuple(parts), unique)


@dataclass(frozen=True)
class FixedObject:
    """A collision participant held fixed during the child's 6DoF solve.

    The analytic world ground is represented by pose=None, collision=None.
    Mesh objects must supply both their world pose and collision geometry.
    """

    pose: np.ndarray | None
    collision: ConvexCollisionModel | None

    def __post_init__(self):
        if (self.pose is None) != (self.collision is None):
            raise ValueError("Fixed mesh objects require both pose and collision")


ParentPoses = np.ndarray | Mapping[str, np.ndarray | None] | None
CollisionEnvironment = ConvexCollisionModel | Mapping[str, FixedObject] | None


def _target_parent_pose(target: ContactTarget, poses: ParentPoses) -> np.ndarray | None:
    return poses[target.cluster.parent] if isinstance(poses, Mapping) else poses


def collision_penetrations(
    child_pose: np.ndarray,
    child_model: ConvexCollisionModel,
    parent_pose: ParentPoses,
    environment: CollisionEnvironment,
) -> np.ndarray:
    """One residual per obstacle, including those with no selected anchor."""
    if isinstance(environment, Mapping):
        return np.asarray([
            approximate_penetration(child_pose, child_model, value.pose, value.collision)
            for value in environment.values()
        ])
    return np.asarray([
        approximate_penetration(child_pose, child_model, parent_pose, environment)
    ])


def _point_penetrations(points: np.ndarray, parts: Sequence[_ConvexPart]) -> np.ndarray:
    output = np.zeros(len(points), dtype=np.float64)
    for part in parts:
        in_box = np.all(points >= part.minimum, axis=1) & np.all(
            points <= part.maximum, axis=1
        )
        if not np.any(in_box):
            continue
        selected = np.flatnonzero(in_box)
        equations = part.equations
        signed = points[selected] @ equations[:, :3].T + equations[:, 3]
        maximum = np.max(signed, axis=1)
        inside = maximum <= 0.0
        if np.any(inside):
            ids = selected[inside]
            output[ids] = np.maximum(output[ids], -maximum[inside])
    return output


def approximate_penetration(
    child_pose: np.ndarray,
    child_model: ConvexCollisionModel,
    parent_pose: ParentPoses,
    parent_model: CollisionEnvironment,
) -> float:
    if isinstance(parent_model, Mapping):
        return float(np.max(collision_penetrations(
            child_pose, child_model, parent_pose, parent_model
        ), initial=0.0))
    child_world = transform_points(child_pose, child_model.vertices)
    if parent_model is None:
        return float(max(0.0, -np.min(child_world[:, 2])))
    if parent_pose is None:
        raise ValueError("A non-plane parent needs a pose")
    child_to_parent = np.linalg.inv(parent_pose) @ child_pose
    parent_to_child = np.linalg.inv(child_to_parent)
    maximum = 0.0
    parent_minimum = np.asarray([part.minimum for part in parent_model.parts])
    parent_maximum = np.asarray([part.maximum for part in parent_model.parts])
    for child_part in child_model.parts:
        child_in_parent = transform_points(child_to_parent, child_part.vertices)
        child_minimum = child_in_parent.min(axis=0)
        child_maximum = child_in_parent.max(axis=0)
        overlaps = np.flatnonzero(
            np.all(parent_maximum >= child_minimum, axis=1)
            & np.all(parent_minimum <= child_maximum, axis=1)
        )
        for parent_index in overlaps:
            parent_part = parent_model.parts[int(parent_index)]
            first = _point_penetrations(child_in_parent, (parent_part,))
            maximum = max(maximum, float(np.max(first, initial=0.0)))
            parent_in_child = transform_points(
                parent_to_child, parent_part.vertices
            )
            second = _point_penetrations(parent_in_child, (child_part,))
            maximum = max(maximum, float(np.max(second, initial=0.0)))
    return maximum


_PATCH_SAMPLE_CACHE = OrderedDict()


def _cached_patch_samples(function):
    @wraps(function)
    def cached(anchor, mesh, config, *, global_region=False, relocation_origin=None):
        key = (id(mesh), anchor.is_plane, anchor.face_id,
               np.asarray(anchor.local_point).tobytes(), np.asarray(anchor.local_normal).tobytes(),
               tuple(anchor.patch_face_ids), tuple(anchor.global_patch_face_ids),
               config, global_region,
               None if relocation_origin is None else np.asarray(relocation_origin).tobytes())
        if key in _PATCH_SAMPLE_CACHE:
            _PATCH_SAMPLE_CACHE.move_to_end(key)
            return _PATCH_SAMPLE_CACHE[key][1]
        result = function(anchor, mesh, config, global_region=global_region,
                          relocation_origin=relocation_origin)
        for value in vars(result).values():
            value.setflags(write=False)
        # Hold the mesh with the value to prevent Python id reuse collisions.
        _PATCH_SAMPLE_CACHE[key] = (mesh, result)
        while len(_PATCH_SAMPLE_CACHE) > 2048:
            _PATCH_SAMPLE_CACHE.popitem(last=False)
        return result
    return cached


@_cached_patch_samples
def _patch_samples(
    anchor: SurfaceAnchor,
    mesh: TopologyMesh | None,
    config: OptimizerConfig,
    *,
    global_region: bool = False,
    relocation_origin: np.ndarray | None = None,
) -> PatchSamples:
    if anchor.is_plane:
        offsets = np.linspace(-config.relocation_scale, config.relocation_scale, 5)
        points = np.asarray(
            [
                anchor.local_point + np.asarray((x, y, 0.0))
                for x in offsets
                for y in offsets
            ]
        )
        normals = np.repeat(anchor.local_normal[None], len(points), axis=0)
        return PatchSamples(
            points,
            normals,
            np.linalg.norm(points - anchor.local_point, axis=1),
            np.full(len(points), -1, dtype=np.int64),
        )
    if mesh is None:
        raise ValueError("A mesh-backed anchor needs a target mesh")

    source_face_ids = (
        anchor.global_patch_face_ids or anchor.patch_face_ids
        if global_region
        else anchor.patch_face_ids
    )
    face_ids = np.asarray(source_face_ids or (anchor.face_id,), dtype=np.int64)
    face_limit = (
        config.global_patch_face_limit if global_region else config.patch_face_limit
    )
    if len(face_ids) > face_limit:
        # Region growing returns faces in increasing surface/curvature cost.
        face_ids = face_ids[:face_limit]
    barycentrics = [np.asarray((1.0 / 3.0,) * 3)]
    samples_per_face = (
        config.global_samples_per_face
        if global_region
        else config.patch_samples_per_face
    )
    if samples_per_face >= 2:
        barycentrics.extend(
            np.asarray(value)
            for value in ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5))
        )
    points = [anchor.local_point]
    normals = [anchor.local_normal]
    sample_face_ids = [anchor.face_id]
    for face_id in face_ids:
        triangle = mesh.vertices[mesh.faces[face_id]]
        for barycentric in barycentrics[:samples_per_face]:
            points.append(barycentric @ triangle)
            normal = barycentric @ mesh.vertex_normals[mesh.faces[face_id]]
            normal /= np.linalg.norm(normal)
            normals.append(normal)
            sample_face_ids.append(int(face_id))
    point_array = np.asarray(points, dtype=np.float64)
    origin = anchor.local_point if relocation_origin is None else relocation_origin
    return PatchSamples(
        points=point_array,
        normals=np.asarray(normals, dtype=np.float64),
        relocation=np.linalg.norm(point_array - origin, axis=1),
        face_ids=np.asarray(sample_face_ids, dtype=np.int64),
    )


def build_contact_targets(
    clusters: Sequence[ContactCluster],
    target_meshes: dict[str, TopologyMesh],
    config: OptimizerConfig,
    source_meshes: Mapping[str, TopologyMesh] | None = None,
    *,
    mandatory: bool = True,
) -> list[ContactTarget]:
    source_meshes = source_meshes or {}
    output = []
    for cluster in clusters:
        if cluster.child_anchor is None or cluster.parent_anchor is None:
            raise ValueError("Contact clusters must have source surface anchors")
        child_anchor = cluster.child_anchor.transfer(
            target_meshes[cluster.child], source_meshes.get(cluster.child)
        )
        parent_anchor = (
            cluster.parent_anchor
            if cluster.parent == "Plane"
            else cluster.parent_anchor.transfer(
                target_meshes[cluster.parent], source_meshes.get(cluster.parent)
            )
        )
        child_mesh = target_meshes[cluster.child]
        parent_mesh = (
            None if cluster.parent == "Plane" else target_meshes[cluster.parent]
        )
        output.append(
            ContactTarget(
                cluster=cluster,
                child=_patch_samples(child_anchor, child_mesh, config),
                parent=_patch_samples(parent_anchor, parent_mesh, config),
                child_global=_patch_samples(
                    child_anchor, child_mesh, config, global_region=True
                ),
                parent_global=_patch_samples(
                    parent_anchor, parent_mesh, config, global_region=True
                ),
                child_anchor=child_anchor,
                parent_anchor=parent_anchor,
                child_mesh=child_mesh,
                parent_mesh=parent_mesh,
                mandatory=mandatory,
            )
        )
    return output


@dataclass(frozen=True)
class SelectedContact:
    """Final relocated contact pair selected for one optimized hypothesis."""

    cluster_id: int
    child_point_world: np.ndarray
    parent_point_world: np.ndarray
    child_normal_world: np.ndarray
    parent_normal_world: np.ndarray
    child_relocation: float
    parent_relocation: float
    parent_object: str = ""
    child_object: str = ""

    def to_dict(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "child_point_world": self.child_point_world.tolist(),
            "parent_point_world": self.parent_point_world.tolist(),
            "child_normal_world": self.child_normal_world.tolist(),
            "parent_normal_world": self.parent_normal_world.tolist(),
            "child_relocation": self.child_relocation,
            "parent_relocation": self.parent_relocation,
            "parent_object": self.parent_object,
            "child_object": self.child_object,
        }


@dataclass(frozen=True)
class PoseCandidate:
    candidate_id: int
    pose: np.ndarray
    contact_subset: tuple[int, ...]
    gap_errors: tuple[float, ...]
    normal_errors_deg: tuple[float, ...]
    relocation_distances: tuple[float, ...]
    max_penetration: float
    pose_translation_delta: float
    pose_rotation_delta_deg: float
    objective_cost: float
    optimization_runtime: float
    success: bool
    message: str
    selected_contacts: tuple[SelectedContact, ...] = ()
    strategy: str = "legacy_local"
    contact_mode_id: str = ""
    initial_gap_errors: tuple[float, ...] = ()
    initial_normal_errors_deg: tuple[float, ...] = ()
    contact_feasible: bool = False
    global_region_scale: float = 1.0
    contact_relation_mode: str = "parent_only"
    anchor_subset: tuple[str, ...] = ()
    collision_objects: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "pose": self.pose.tolist(),
            "contact_subset": list(self.contact_subset),
            "gap_errors": list(self.gap_errors),
            "normal_errors_deg": list(self.normal_errors_deg),
            "relocation_distances": list(self.relocation_distances),
            "max_penetration": self.max_penetration,
            "pose_translation_delta": self.pose_translation_delta,
            "pose_rotation_delta_deg": self.pose_rotation_delta_deg,
            "objective_cost": self.objective_cost,
            "optimization_runtime": self.optimization_runtime,
            "success": self.success,
            "message": self.message,
            "selected_contacts": [
                contact.to_dict() for contact in self.selected_contacts
            ],
            "strategy": self.strategy,
            "contact_mode_id": self.contact_mode_id,
            "initial_gap_errors": list(self.initial_gap_errors),
            "initial_normal_errors_deg": list(self.initial_normal_errors_deg),
            "contact_feasible": self.contact_feasible,
            "global_region_scale": self.global_region_scale,
            "contact_relation_mode": self.contact_relation_mode,
            "anchor_subset": list(self.anchor_subset),
            "collision_objects": list(self.collision_objects),
        }


def _select_relocations(
    targets: Sequence[ContactTarget],
    pose: np.ndarray,
    parent_pose: ParentPoses,
    config: OptimizerConfig,
    *,
    rank: int = 0,
) -> list[tuple[int, int]]:
    selected = []
    for target in targets:
        child_world = transform_points(pose, target.child.points)
        child_normals = transform_directions(pose, target.child.normals)
        parent_world, parent_normals = _world_patch(
            target.parent, _target_parent_pose(target, parent_pose)
        )
        gaps = np.linalg.norm(
            child_world[:, None, :] - parent_world[None, :, :], axis=2
        )
        normal_residual = np.linalg.norm(
            child_normals[:, None, :] + parent_normals[None, :, :], axis=2
        )
        relocation = (
            target.child.relocation[:, None] ** 2
            + target.parent.relocation[None, :] ** 2
        )
        score = (
            (gaps / config.gap_scale) ** 2
            + config.matching_normal_weight
            * (normal_residual / config.normal_scale) ** 2
            + config.relocation_weight
            * relocation
            / (config.relocation_scale**2)
        )
        order = np.argsort(score, axis=None)
        flat = int(order[min(rank, len(order) - 1)])
        selected.append(tuple(int(value) for value in np.unravel_index(flat, score.shape)))
    return selected


def _contact_residuals(
    pose: np.ndarray,
    parent_pose: ParentPoses,
    targets: Sequence[ContactTarget],
    selected: Sequence[tuple[int, int]],
    config: OptimizerConfig,
) -> list[np.ndarray]:
    residuals = []
    for target, (child_index, parent_index) in zip(targets, selected):
        child_point = transform_points(
            pose, target.child.points[child_index][None]
        )[0]
        child_normal = transform_directions(
            pose, target.child.normals[child_index][None]
        )[0]
        fixed_pose = _target_parent_pose(target, parent_pose)
        if fixed_pose is None:
            parent_point = target.parent.points[parent_index]
            parent_normal = target.parent.normals[parent_index]
        else:
            parent_point = transform_points(
                fixed_pose, target.parent.points[parent_index][None]
            )[0]
            parent_normal = transform_directions(
                fixed_pose, target.parent.normals[parent_index][None]
            )[0]
        weight = math.sqrt(max(target.cluster.importance, 1.0e-6))
        residuals.append(weight * (child_point - parent_point) / config.gap_scale)
        residuals.append(weight * (child_normal + parent_normal) / config.normal_scale)
    return residuals


@dataclass(frozen=True)
class _ContactSeed:
    pose: np.ndarray
    selections: tuple[tuple[int, int], ...]
    strategy: str
    mode_id: str
    initial_gaps: tuple[float, ...]
    initial_normals_deg: tuple[float, ...]
    score: float
    global_region_scale: float = 1.0


def _world_patch(
    samples: PatchSamples, pose: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    if pose is None:
        return samples.points, samples.normals
    return transform_points(pose, samples.points), transform_directions(
        pose, samples.normals
    )


def _contact_measurements(
    targets: Sequence[ContactTarget],
    selections: Sequence[tuple[int, int]],
    pose: np.ndarray,
    parent_pose: ParentPoses,
    *,
    global_region: bool,
) -> tuple[
    tuple[float, ...],
    tuple[float, ...],
    tuple[float, ...],
    tuple[SelectedContact, ...],
]:
    gaps = []
    normal_errors = []
    relocations = []
    contacts = []
    for target, (child_index, parent_index) in zip(targets, selections):
        child_samples = target.child_global if global_region else target.child
        parent_samples = target.parent_global if global_region else target.parent
        child_points, child_normals = _world_patch(child_samples, pose)
        parent_points, parent_normals = _world_patch(parent_samples, _target_parent_pose(target, parent_pose))
        child_point = child_points[child_index]
        parent_point = parent_points[parent_index]
        child_normal = child_normals[child_index]
        parent_normal = parent_normals[parent_index]
        gap = float(np.linalg.norm(child_point - parent_point))
        compatibility = float(
            np.clip(-np.dot(child_normal, parent_normal), -1.0, 1.0)
        )
        normal_error = float(np.rad2deg(np.arccos(compatibility)))
        child_relocation = float(child_samples.relocation[child_index])
        parent_relocation = float(parent_samples.relocation[parent_index])
        gaps.append(gap)
        normal_errors.append(normal_error)
        relocations.append(math.hypot(child_relocation, parent_relocation))
        contacts.append(
            SelectedContact(
                cluster_id=target.cluster.cluster_id,
                child_point_world=child_point,
                parent_point_world=parent_point,
                child_normal_world=child_normal,
                parent_normal_world=parent_normal,
                child_relocation=child_relocation,
                parent_relocation=parent_relocation,
                parent_object=target.cluster.parent,
                child_object=target.cluster.child,
            )
        )
    return tuple(gaps), tuple(normal_errors), tuple(relocations), tuple(contacts)


def _diverse_indices(samples: PatchSamples, limit: int) -> list[int]:
    count = len(samples.points)
    if count <= limit:
        return list(range(count))
    point_scale = max(float(np.ptp(samples.points, axis=0).max()), 1.0e-6)
    features = np.concatenate(
        (samples.points / point_scale, 0.35 * samples.normals), axis=1
    )
    chosen = [int(np.argmin(samples.relocation))]
    minimum = np.linalg.norm(features - features[chosen[0]], axis=1)
    while len(chosen) < limit:
        next_index = int(np.argmax(minimum))
        if next_index in chosen:
            break
        chosen.append(next_index)
        minimum = np.minimum(
            minimum,
            np.linalg.norm(features - features[next_index], axis=1),
        )
    return chosen


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source /= np.linalg.norm(source)
    target /= np.linalg.norm(target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if cosine > 1.0 - 1.0e-10:
        return np.eye(3)
    if cosine < -1.0 + 1.0e-10:
        basis = np.eye(3)[int(np.argmin(np.abs(source)))]
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(math.pi * axis).as_matrix()
    axis = np.cross(source, target)
    axis /= np.linalg.norm(axis)
    return Rotation.from_rotvec(math.acos(cosine) * axis).as_matrix()


def _single_contact_pose(
    target: ContactTarget,
    child_index: int,
    parent_index: int,
    reference_pose: np.ndarray,
    parent_pose: ParentPoses,
    twist: float,
) -> np.ndarray:
    child_point = target.child_global.points[child_index]
    child_normal_world = reference_pose[:3, :3] @ target.child_global.normals[
        child_index
    ]
    parent_points, parent_normals = _world_patch(target.parent_global, _target_parent_pose(target, parent_pose))
    parent_point = parent_points[parent_index]
    desired_normal = -parent_normals[parent_index]
    aligned_rotation = (
        _rotation_between(child_normal_world, desired_normal)
        @ reference_pose[:3, :3]
    )
    twist_rotation = Rotation.from_rotvec(twist * desired_normal).as_matrix()
    rotation = twist_rotation @ aligned_rotation
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = parent_point - rotation @ child_point
    return pose


def _mode_id(
    targets: Sequence[ContactTarget],
    selections: Sequence[tuple[int, int]],
    suffix: str = "",
) -> str:
    values = []
    for target, (child_index, parent_index) in zip(targets, selections):
        values.append(
            f"{target.cluster.cluster_id}:"
            f"{int(target.child_global.face_ids[child_index])}>"
            f"{int(target.parent_global.face_ids[parent_index])}"
        )
    return "|".join(values) + suffix


def _single_contact_seeds(
    target: ContactTarget,
    reference_pose: np.ndarray,
    parent_pose: ParentPoses,
    config: OptimizerConfig,
) -> list[_ContactSeed]:
    child_indices = _diverse_indices(
        target.child_global, config.global_samples_per_contact
    )
    parent_indices = _diverse_indices(
        target.parent_global, config.global_samples_per_contact
    )
    pairs = [
        (child_index, parent_index)
        for child_index in child_indices
        for parent_index in parent_indices
    ]
    pairs.sort(
        key=lambda value: (
            target.child_global.relocation[value[0]]
            + target.parent_global.relocation[value[1]],
            value,
        )
    )
    twists = np.linspace(0.0, 2.0 * math.pi, config.twist_samples, endpoint=False)
    seed_limit = min(
        len(pairs) * len(twists),
        max(config.hypothesis_count * 8, config.hypothesis_count),
    )
    seeds = []
    for child_index, parent_index in pairs:
        for twist_index, twist in enumerate(twists):
            pose = _single_contact_pose(
                target,
                child_index,
                parent_index,
                reference_pose,
                parent_pose,
                float(twist),
            )
            selections = ((child_index, parent_index),)
            gaps, normals, _, _ = _contact_measurements(
                (target,), selections, pose, parent_pose, global_region=True
            )
            seeds.append(
                _ContactSeed(
                    pose=pose,
                    selections=selections,
                    strategy="single_point_normal_twist",
                    mode_id=_mode_id(
                        (target,), selections, f"@twist{twist_index:03d}"
                    ),
                    initial_gaps=gaps,
                    initial_normals_deg=normals,
                    score=float(
                        target.child_global.relocation[child_index]
                        + target.parent_global.relocation[parent_index]
                    ),
                )
            )
            if len(seeds) >= seed_limit:
                return seeds
    return seeds


def _correspondence_descriptor(
    targets: Sequence[ContactTarget],
    selection: Sequence[int],
    *,
    child: bool,
    scale: float,
    parent_pose: ParentPoses = None,
) -> np.ndarray:
    samples = [
        target.child_global if child else target.parent_global for target in targets
    ]
    points = np.asarray(
        [sample.points[index] for sample, index in zip(samples, selection)]
    )
    normals = np.asarray(
        [sample.normals[index] for sample, index in zip(samples, selection)]
    )
    if not child:
        world = [
            _world_patch(sample, _target_parent_pose(target, parent_pose))
            for target, sample in zip(targets, samples)
        ]
        points = np.asarray([value[0][index] for value, index in zip(world, selection)])
        normals = -np.asarray([value[1][index] for value, index in zip(world, selection)])
    values = []
    for first, second in itertools.combinations(range(len(targets)), 2):
        offset = points[second] - points[first]
        distance = float(np.linalg.norm(offset))
        direction = offset / max(distance, 1.0e-9)
        values.extend(
            (
                distance / scale,
                float(np.dot(normals[first], normals[second])),
                float(np.dot(normals[first], direction)),
                float(np.dot(normals[second], direction)),
            )
        )
    return np.asarray(values, dtype=np.float64)


def _bounded_combinations(
    choices: Sequence[Sequence[int]], limit: int
) -> list[tuple[int, ...]]:
    """Cover a Cartesian product deterministically without materializing it."""
    shape = tuple(len(values) for values in choices)
    total = math.prod(shape)
    if total <= limit:
        return list(itertools.product(*choices))
    if limit < 1 or not choices or any(size == 0 for size in shape):
        return []
    # Integer mixed-radix decoding also handles products exceeding int64 and
    # avoids float linspace rounding the last sample out of the valid range.
    output = []
    for index in range(limit):
        flat = index * (total - 1) // max(limit - 1, 1)
        coordinates = []
        for values in reversed(choices):
            flat, coordinate = divmod(flat, len(values))
            coordinates.append(int(values[coordinate]))
        output.append(tuple(reversed(coordinates)))
    return output



def _multi_contact_pose(
    targets: Sequence[ContactTarget],
    selections: Sequence[tuple[int, int]],
    parent_pose: ParentPoses,
) -> np.ndarray:
    child_points = np.asarray(
        [target.child_global.points[child] for target, (child, _) in zip(targets, selections)]
    )
    child_normals = np.asarray(
        [target.child_global.normals[child] for target, (child, _) in zip(targets, selections)]
    )
    parent_points = []
    desired_normals = []
    for target, (_, parent) in zip(targets, selections):
        points, normals = _world_patch(target.parent_global, _target_parent_pose(target, parent_pose))
        parent_points.append(points[parent])
        desired_normals.append(-normals[parent])
    parent_points = np.asarray(parent_points)
    desired_normals = np.asarray(desired_normals)
    child_center = child_points.mean(axis=0)
    parent_center = parent_points.mean(axis=0)
    child_vectors = child_points - child_center
    parent_vectors = parent_points - parent_center
    child_lengths = np.linalg.norm(child_vectors, axis=1, keepdims=True)
    parent_lengths = np.linalg.norm(parent_vectors, axis=1, keepdims=True)
    child_directions = np.divide(
        child_vectors,
        child_lengths,
        out=np.zeros_like(child_vectors),
        where=child_lengths > 1.0e-9,
    )
    parent_directions = np.divide(
        parent_vectors,
        parent_lengths,
        out=np.zeros_like(parent_vectors),
        where=parent_lengths > 1.0e-9,
    )
    source_vectors = np.concatenate((child_directions, child_normals), axis=0)
    target_vectors = np.concatenate((parent_directions, desired_normals), axis=0)
    weights = np.concatenate(
        (
            np.full(len(targets), 25.0),
            np.ones(len(targets)),
        )
    )
    rotation = Rotation.align_vectors(
        target_vectors, source_vectors, weights=weights
    )[0].as_matrix()
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[:3, 3] = parent_center - rotation @ child_center
    return pose


def _multi_contact_seeds(
    targets: Sequence[ContactTarget],
    parent_pose: ParentPoses,
    config: OptimizerConfig,
) -> list[_ContactSeed]:
    per_contact = max(2, config.global_samples_per_contact)
    child_choices = [
        _diverse_indices(target.child_global, per_contact) for target in targets
    ]
    parent_choices = [
        _diverse_indices(target.parent_global, per_contact) for target in targets
    ]
    child_combinations = _bounded_combinations(
        child_choices, config.multi_combination_limit
    )
    parent_combinations = _bounded_combinations(
        parent_choices, config.multi_combination_limit
    )
    # A two-contact rigid fit splits an inter-contact distance mismatch across
    # the two points.  Scaling by twice the hard gap tolerance therefore ranks
    # geometrically attachable correspondences ahead of normal-only matches.
    scale = max(2.0 * config.contact_gap_tolerance, 1.0e-6)
    child_descriptors = np.asarray(
        [
            _correspondence_descriptor(
                targets, selection, child=True, scale=scale
            )
            for selection in child_combinations
        ]
    )
    parent_descriptors = np.asarray(
        [
            _correspondence_descriptor(
                targets, selection, child=False, scale=scale, parent_pose=parent_pose
            )
            for selection in parent_combinations
        ]
    )
    seed_pool_limit = min(
        config.geometric_match_limit,
        max(config.hypothesis_count * 8, config.hypothesis_count),
    )
    match_limit = min(config.geometric_match_limit, seed_pool_limit * 2)
    matches: list[tuple[float, int, int]] = []
    chunk_size = 128
    distance_columns = np.arange(0, child_descriptors.shape[1], 4)
    normal_columns = np.setdiff1d(
        np.arange(child_descriptors.shape[1]), distance_columns
    )
    for start in range(0, len(child_descriptors), chunk_size):
        stop = min(start + chunk_size, len(child_descriptors))
        delta = np.abs(
            child_descriptors[start:stop, None, :]
            - parent_descriptors[None, :, :]
        )
        distance_error = np.max(delta[..., distance_columns], axis=2)
        normal_error = np.linalg.norm(delta[..., normal_columns], axis=2)
        errors = (
            100.0 * np.maximum(distance_error - 1.0, 0.0)
            + normal_error
            + 0.01 * distance_error
        )
        count = min(match_limit, errors.size)
        local = np.argpartition(errors, count - 1, axis=None)[:count]
        for flat in local:
            child_index, parent_index = np.unravel_index(
                int(flat), errors.shape
            )
            matches.append(
                (
                    float(errors[child_index, parent_index]),
                    start + int(child_index),
                    int(parent_index),
                )
            )
    matches.sort(key=lambda value: (value[0], value[1], value[2]))
    matches = matches[:match_limit]
    seeds = []
    seen_modes = set()
    for descriptor_error, child_combo_index, parent_combo_index in matches:
        selections = tuple(
            (int(child_index), int(parent_index))
            for child_index, parent_index in zip(
                child_combinations[child_combo_index],
                parent_combinations[parent_combo_index],
            )
        )
        mode_id = _mode_id(targets, selections)
        if mode_id in seen_modes:
            continue
        try:
            pose = _multi_contact_pose(targets, selections, parent_pose)
        except (ValueError, np.linalg.LinAlgError):
            continue
        gaps, normals, _, _ = _contact_measurements(
            targets, selections, pose, parent_pose, global_region=True
        )
        score = descriptor_error + sum(gaps) / scale
        score += sum(math.radians(value) for value in normals)
        seeds.append(
            _ContactSeed(
                pose=pose,
                selections=selections,
                strategy="global_multi_contact_matching",
                mode_id=mode_id,
                initial_gaps=gaps,
                initial_normals_deg=normals,
                score=score,
            )
        )
        seen_modes.add(mode_id)
        if len(seeds) >= seed_pool_limit:
            break
    return seeds


def _local_anchor(
    anchor: SurfaceAnchor,
    samples: PatchSamples,
    sample_index: int,
    mesh: TopologyMesh | None,
) -> SurfaceAnchor:
    if anchor.is_plane:
        return replace(anchor, local_point=samples.points[sample_index].copy())
    assert mesh is not None
    face_id = int(samples.face_ids[sample_index])
    allowed = anchor.global_patch_face_ids or anchor.patch_face_ids
    patch = grow_contact_patch(
        mesh,
        face_id,
        radius=anchor.patch_radius,
        normal_angle_deg=anchor.patch_normal_angle_deg,
        global_normal_angle_deg=anchor.patch_global_normal_angle_deg,
        curvature_weight=anchor.patch_curvature_weight,
        curvature_scale_deg=anchor.patch_curvature_scale_deg,
        allowed_face_ids=allowed,
    )
    return replace(
        anchor,
        face_id=face_id,
        local_point=samples.points[sample_index].copy(),
        local_normal=samples.normals[sample_index].copy(),
        patch_face_ids=patch,
    )


def _localized_targets(
    targets: Sequence[ContactTarget],
    selections: Sequence[tuple[int, int]],
    config: OptimizerConfig,
) -> list[ContactTarget]:
    output = []
    for target, (child_index, parent_index) in zip(targets, selections):
        child_anchor = _local_anchor(
            target.child_anchor,
            target.child_global,
            child_index,
            target.child_mesh,
        )
        parent_anchor = _local_anchor(
            target.parent_anchor,
            target.parent_global,
            parent_index,
            target.parent_mesh,
        )
        output.append(
            replace(
                target,
                child=_patch_samples(
                    child_anchor,
                    target.child_mesh,
                    config,
                    relocation_origin=target.child_anchor.local_point,
                ),
                parent=_patch_samples(
                    parent_anchor,
                    target.parent_mesh,
                    config,
                    relocation_origin=target.parent_anchor.local_point,
                ),
            )
        )
    return output


def _scaled_global_anchor(
    anchor: SurfaceAnchor,
    mesh: TopologyMesh | None,
    scale: float,
) -> SurfaceAnchor:
    """Return one nested global-region level without leaving source topology."""
    if anchor.is_plane or mesh is None or scale >= 1.0:
        return anchor
    maximum_faces = anchor.global_patch_face_ids or anchor.patch_face_ids
    radius = max(anchor.patch_radius, anchor.global_patch_radius * scale)
    faces = grow_contact_patch(
        mesh,
        anchor.face_id,
        radius=radius,
        normal_angle_deg=anchor.patch_normal_angle_deg,
        global_normal_angle_deg=anchor.patch_global_normal_angle_deg,
        curvature_weight=anchor.patch_curvature_weight,
        curvature_scale_deg=anchor.patch_curvature_scale_deg,
        allowed_face_ids=maximum_faces,
    )
    return replace(
        anchor,
        global_patch_face_ids=faces,
        global_patch_radius=radius,
    )


def _scaled_global_targets(
    targets: Sequence[ContactTarget],
    scale: float,
    config: OptimizerConfig,
) -> list[ContactTarget]:
    output = []
    for target in targets:
        child_anchor = _scaled_global_anchor(
            target.child_anchor, target.child_mesh, scale
        )
        parent_anchor = _scaled_global_anchor(
            target.parent_anchor, target.parent_mesh, scale
        )
        output.append(
            replace(
                target,
                child_anchor=child_anchor,
                parent_anchor=parent_anchor,
                child_global=_patch_samples(
                    child_anchor,
                    target.child_mesh,
                    config,
                    global_region=True,
                    relocation_origin=target.child_anchor.local_point,
                ),
                parent_global=_patch_samples(
                    parent_anchor,
                    target.parent_mesh,
                    config,
                    global_region=True,
                    relocation_origin=target.parent_anchor.local_point,
                ),
            )
        )
    return output


def _global_region_scales(config: OptimizerConfig) -> tuple[float, ...]:
    values = tuple(float(value) for value in config.global_region_scales)
    if not values or any(not np.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("optimizer.global_region_scales must be positive")
    if any(first >= second for first, second in zip(values, values[1:])):
        raise ValueError("optimizer.global_region_scales must be strictly increasing")
    if values[-1] != 1.0 or any(value > 1.0 for value in values):
        raise ValueError("optimizer.global_region_scales must end at 1.0")
    return values


def _is_contact_feasible(
    gaps: Sequence[float],
    normal_errors: Sequence[float],
    penetration: float,
    config: OptimizerConfig,
) -> bool:
    return bool(
        gaps
        and max(gaps) <= config.contact_gap_tolerance
        and max(normal_errors) <= config.contact_normal_tolerance_deg
        and penetration <= config.collision_allowance + config.collision_scale
    )


def _planar_support_candidate(
    targets: Sequence[ContactTarget],
    reference_pose: np.ndarray,
    child_collision: ConvexCollisionModel,
    config: OptimizerConfig,
    parent_pose: ParentPoses,
    parent_collision: CollisionEnvironment,
) -> PoseCandidate | None:
    start = time.perf_counter()
    # Source physics establishes eligibility. Recheck the transferred parent
    # patches because FPSA may have bent a previously planar support surface.
    parent_patches = [
        _world_patch(target.parent_global, _target_parent_pose(target, parent_pose)) for target in targets
    ]
    parent_points = np.concatenate([patch[0] for patch in parent_patches])
    plane = fit_contact_plane(
        parent_points,
        np.concatenate([patch[1] for patch in parent_patches]),
        distance_tolerance=config.planar_coplanarity_tolerance,
        normal_tolerance_deg=config.planar_normal_tolerance_deg,
    )
    if plane is None:
        return None
    parent_normal = plane.normal
    pose = reference_pose.copy()
    child_world = transform_points(pose, child_collision.vertices)
    support_distance = float(np.min((child_world - plane.point) @ parent_normal))
    pose[:3, 3] -= support_distance * parent_normal
    best = None
    for target in targets:
        points, normals = _world_patch(target.child_global, pose)
        normal_errors = np.rad2deg(
            np.arccos(np.clip(-normals @ parent_normal, -1.0, 1.0))
        )
        scores = (
            np.abs((points - plane.point) @ parent_normal) / config.gap_scale
            + normal_errors / 45.0
        )
        index = int(np.argmin(scores))
        value = (float(scores[index]), target, index, points[index], normals[index])
        if best is None or value[0] < best[0]:
            best = value
    assert best is not None
    _, target, index, child_point, child_normal = best
    signed_gap = float((child_point - plane.point) @ parent_normal)
    parent_point = child_point - signed_gap * parent_normal
    # A finite parent surface cannot be extended to an infinite support plane.
    distances = []
    for value in targets:
        if value.parent_mesh is None:
            distances.append(0.0)
        else:
            fixed_pose = _target_parent_pose(value, parent_pose)
            if fixed_pose is None:
                return None
            parent_local = transform_points(
                np.linalg.inv(fixed_pose), parent_point[None]
            )
            face_ids = np.unique(value.parent_global.face_ids)
            triangles = value.parent_mesh.vertices[value.parent_mesh.faces[face_ids]]
            closest = trimesh.triangles.closest_point(
                triangles, np.repeat(parent_local, len(triangles), axis=0)
            )
            distances.append(
                float(np.linalg.norm(closest - parent_local, axis=1).min())
            )
    if min(distances) > config.contact_gap_tolerance:
        return None
    gap = abs(signed_gap)
    normal_error = float(
        np.rad2deg(
            np.arccos(np.clip(-np.dot(child_normal, parent_normal), -1.0, 1.0))
        )
    )
    penetration = approximate_penetration(
        pose, child_collision, parent_pose, parent_collision
    )
    translation_delta, rotation_delta = pose_distance(reference_pose, pose)
    feasible = _is_contact_feasible(
        (gap,), (normal_error,), penetration, config
    )
    return PoseCandidate(
        candidate_id=0,
        pose=pose,
        contact_subset=tuple(target.cluster.cluster_id for target in targets),
        gap_errors=(gap,),
        normal_errors_deg=(normal_error,),
        relocation_distances=(float(target.child_global.relocation[index]),),
        max_penetration=penetration,
        pose_translation_delta=translation_delta,
        pose_rotation_delta_deg=math.degrees(rotation_delta),
        objective_cost=(gap / config.gap_scale) ** 2,
        optimization_runtime=time.perf_counter() - start,
        success=True,
        message="physics-contact planar support alignment",
        selected_contacts=(
            SelectedContact(
                cluster_id=target.cluster.cluster_id,
                child_point_world=child_point,
                parent_point_world=parent_point,
                child_normal_world=child_normal,
                parent_normal_world=parent_normal,
                child_relocation=float(target.child_global.relocation[index]),
                parent_relocation=0.0,
                parent_object=target.cluster.parent,
                child_object=target.cluster.child,
            ),
        ),
        strategy="planar_support_alignment",
        contact_mode_id=f"plane:{target.cluster.cluster_id}:{index}",
        initial_gap_errors=(gap,),
        initial_normal_errors_deg=(normal_error,),
        contact_feasible=feasible,
        global_region_scale=1.0,
    )


def _refine_contact_seed(
    candidate_id: int,
    seed: _ContactSeed,
    targets: Sequence[ContactTarget],
    reference_pose: np.ndarray,
    parent_pose: ParentPoses,
    child_collision: ConvexCollisionModel,
    parent_collision: CollisionEnvironment,
    config: OptimizerConfig,
) -> PoseCandidate:
    start = time.perf_counter()
    # A single point-normal seed is already an exact analytic solution for its
    # chosen correspondence.  If it also satisfies the proxy collision gate,
    # running an independent SciPy solve can only pull it away from contact in
    # order to trade against the collision soft loss.  Keep the exact pose and
    # reserve iterative refinement for multi-contact or initially infeasible
    # seeds.  This is also the common high-cardinality path for 128+ modes.
    if len(targets) == 1:
        gaps, normal_errors, relocations, contacts = _contact_measurements(
            targets,
            seed.selections,
            seed.pose,
            parent_pose,
            global_region=True,
        )
        penetration = approximate_penetration(
            seed.pose, child_collision, parent_pose, parent_collision
        )
        feasible = _is_contact_feasible(
            gaps, normal_errors, penetration, config
        )
        if feasible:
            translation_delta, rotation_delta = pose_distance(
                reference_pose, seed.pose
            )
            contact_cost = sum(
                (gap / config.gap_scale) ** 2
                + (math.radians(normal) / config.normal_scale) ** 2
                for gap, normal in zip(gaps, normal_errors)
            )
            collision_cost = (
                max(0.0, penetration - config.collision_allowance)
                / config.collision_scale
            ) ** 2 * config.collision_weight
            return PoseCandidate(
                candidate_id=candidate_id,
                pose=seed.pose,
                contact_subset=(targets[0].cluster.cluster_id,),
                gap_errors=gaps,
                normal_errors_deg=normal_errors,
                relocation_distances=relocations,
                max_penetration=penetration,
                pose_translation_delta=translation_delta,
                pose_rotation_delta_deg=math.degrees(rotation_delta),
                objective_cost=float(contact_cost + collision_cost),
                optimization_runtime=time.perf_counter() - start,
                success=True,
                message="analytic point-normal alignment; no SciPy refinement",
                selected_contacts=contacts,
                strategy=seed.strategy,
                contact_mode_id=seed.mode_id,
                initial_gap_errors=seed.initial_gaps,
                initial_normal_errors_deg=seed.initial_normals_deg,
                contact_feasible=True,
                global_region_scale=seed.global_region_scale,
            )
    local_targets = _localized_targets(targets, seed.selections, config)
    selected = [(0, 0) for _ in local_targets]
    lower = np.asarray(
        [-config.translation_bound] * 3
        + [-math.radians(config.rotation_bound_deg)] * 3
    )
    upper = -lower
    delta = np.zeros(6, dtype=np.float64)
    result = None
    optimized_selection = None

    def solve(current_selected, value):
        def residual(candidate_delta: np.ndarray) -> np.ndarray:
            pose = apply_local_delta(seed.pose, candidate_delta)
            values = _contact_residuals(
                pose, parent_pose, local_targets, current_selected, config
            )
            penetrations = collision_penetrations(
                pose, child_collision, parent_pose, parent_collision
            )
            values.append(
                math.sqrt(config.collision_weight)
                * np.maximum(0.0, penetrations - config.collision_allowance)
                / config.collision_scale
            )
            return np.concatenate(values)

        return least_squares(
            residual,
            value,
            bounds=(lower, upper),
            max_nfev=config.max_nfev,
            method="trf",
        )

    for _ in range(config.outer_iterations):
        result = solve(selected, delta)
        optimized_selection = tuple(selected)
        delta = result.x
        pose = apply_local_delta(seed.pose, delta)
        updated = _select_relocations(
            local_targets, pose, parent_pose, config
        )
        if updated == selected:
            break
        selected = updated
    if result is None or tuple(selected) != optimized_selection:
        result = solve(selected, delta)
        delta = result.x
    pose = apply_local_delta(seed.pose, delta)
    gaps, normal_errors, relocations, contacts = _contact_measurements(
        local_targets, selected, pose, parent_pose, global_region=False
    )
    penetration = approximate_penetration(
        pose, child_collision, parent_pose, parent_collision
    )
    translation_delta, rotation_delta = pose_distance(reference_pose, pose)
    feasible = _is_contact_feasible(
        gaps, normal_errors, penetration, config
    )
    return PoseCandidate(
        candidate_id=candidate_id,
        pose=pose,
        contact_subset=tuple(target.cluster.cluster_id for target in targets),
        gap_errors=gaps,
        normal_errors_deg=normal_errors,
        relocation_distances=relocations,
        max_penetration=penetration,
        pose_translation_delta=translation_delta,
        pose_rotation_delta_deg=math.degrees(rotation_delta),
        objective_cost=float(result.cost),
        optimization_runtime=time.perf_counter() - start,
        success=bool(result.success and np.all(np.isfinite(pose))),
        message=str(result.message),
        selected_contacts=contacts,
        strategy=seed.strategy,
        contact_mode_id=seed.mode_id,
        initial_gap_errors=seed.initial_gaps,
        initial_normal_errors_deg=seed.initial_normals_deg,
        contact_feasible=feasible,
        global_region_scale=seed.global_region_scale,
    )


def contact_target_modes(
    targets: Sequence[ContactTarget], *, limit: int
) -> list[tuple[ContactTarget, ...]]:
    """Always schedule parent-only and full intra-node modes before subsets.

    Bound combinatorics by the shared budget. Intermediate optional subsets
    are considered in increasing cardinality without constructing a powerset.
    """
    mandatory = tuple(target for target in targets if target.mandatory)
    optional = tuple(target for target in targets if not target.mandatory)
    if not mandatory:
        raise ValueError("At least one mandatory Parent Node contact is required")
    if limit < 1 or (optional and limit < 2):
        raise ValueError("Hypothesis/refinement budget must cover both contact modes")
    modes = [mandatory]
    if not optional:
        return modes
    modes.append(mandatory + optional)
    for size in range(1, len(optional)):
        for subset in itertools.combinations(optional, size):
            if len(modes) >= limit:
                return modes
            modes.append(mandatory + subset)
    return modes


def optimize_pose_hypotheses(
    targets: Sequence[ContactTarget],
    reference_pose: np.ndarray,
    parent_pose: ParentPoses = None,
    child_collision: ConvexCollisionModel | None = None,
    parent_collision: CollisionEnvironment = None,
    config: OptimizerConfig = OptimizerConfig(),
    *,
    fixed_objects: Mapping[str, FixedObject] | None = None,
    mode_diagnostics: list[dict] | None = None,
    batch_engine=None,
    geometries: Mapping | None = None,
) -> list[PoseCandidate]:
    """Optimize only the child's six pose variables against fixed objects.

    All mandatory inter-node anchors occur in every proactively scheduled
    mode. Optional intra-node anchors affect contact loss only when selected;
    the complete fixed_objects map always participates in collision loss.
    The positional single-parent interface remains supported for old callers.
    """
    if not targets or child_collision is None:
        raise ValueError("Contact targets and child collision geometry are required")
    children = {target.cluster.child for target in targets}
    if len(children) != 1:
        raise ValueError("A 6DoF optimization can only move one child object")
    if fixed_objects is not None:
        if children & set(fixed_objects):
            raise ValueError("The optimized child cannot be a fixed object")
        missing = {target.cluster.parent for target in targets} - set(fixed_objects)
        if missing:
            raise ValueError(f"Missing fixed objects for contact targets: {sorted(missing)}")
        parent_pose = {name: value.pose for name, value in fixed_objects.items()}
        parent_collision = dict(fixed_objects)
    elif len({target.cluster.parent for target in targets}) > 1 or any(
        not target.mandatory for target in targets
    ):
        raise ValueError("Multiple counterparts and optional contacts require fixed_objects")

    if config.backend == "warp":
        if batch_engine is None or geometries is None:
            raise ValueError("Warp optimization requires batch_engine and geometries; no CPU fallback is performed")
        from .gpu_optimizer import SolveRequest
        if fixed_objects is None:
            parent_name = targets[0].cluster.parent
            fixed_objects = {parent_name: FixedObject(parent_pose, parent_collision)}
        name = next(iter(children))
        request = SolveRequest(list(targets), {name: reference_pose}, {name: child_collision},
                               dict(fixed_objects), config, dict(geometries),
                               mode_diagnostics if mode_diagnostics is not None else [])
        return [PoseCandidate(**{key: value for key, value in vars(candidate).items() if key != "poses"})
                for candidate in batch_engine.solve([request])[0]]

    # Pair-local cluster ids may overlap. Assign unique optimizer ids while
    # preserving the original object-qualified anchor ids in the report.
    anchor_keys = {
        index: f"{target.cluster.child}->{target.cluster.parent}:{target.cluster.cluster_id}"
        for index, target in enumerate(targets)
    }
    targets = [replace(target, cluster=replace(target.cluster, cluster_id=index))
               for index, target in enumerate(targets)]
    budget = min(config.hypothesis_count, config.max_refinement_candidates)
    modes = contact_target_modes(targets, limit=min(config.max_contact_modes, budget))
    output = []
    for index, mode in enumerate(modes):
        allocated = budget // len(modes) + int(index < budget % len(modes))
        mode_config = replace(config, hypothesis_count=allocated,
                              max_refinement_candidates=allocated)
        relation = "parent_only" if all(target.mandatory for target in mode) else "parent_plus_intra_node"
        candidates = _optimize_contact_mode(
            mode, reference_pose, parent_pose, child_collision, parent_collision, mode_config
        )
        keys = tuple(anchor_keys[target.cluster.cluster_id] for target in mode)
        if mode_diagnostics is not None:
            mode_diagnostics.append({
                "mode": relation, "anchors": list(keys), "budget": allocated,
                "generated_count": len(candidates),
                "contact_gate_pass_count": sum(value.contact_feasible for value in candidates),
            })
        for candidate in candidates:
            output.append(replace(
                candidate, candidate_id=len(output), contact_relation_mode=relation,
                anchor_subset=keys, contact_mode_id=f"subset{index}:{candidate.contact_mode_id}",
                collision_objects=tuple(fixed_objects) if fixed_objects is not None else tuple(
                    dict.fromkeys(target.cluster.parent for target in targets)
                ),
            ))
    return output


def _optimize_contact_mode(
    targets: Sequence[ContactTarget],
    reference_pose: np.ndarray,
    parent_pose: ParentPoses,
    child_collision: ConvexCollisionModel,
    parent_collision: CollisionEnvironment,
    config: OptimizerConfig,
) -> list[PoseCandidate]:
    if not targets:
        raise ValueError("At least one contact target is required")
    # Collapsing a common plane across different objects could satisfy only
    # one counterpart while silently dropping another selected relationship.
    # Retain the planar shortcut for repeated support patches of one object.
    support = None
    if all(target.mandatory for target in targets) and len(
        {target.cluster.parent for target in targets}
    ) == 1:
        support = detect_planar_support(
            [target.cluster for target in targets],
            distance_tolerance=config.planar_coplanarity_tolerance,
            normal_tolerance_deg=config.planar_normal_tolerance_deg,
        )
    if support is not None:
        candidate = _planar_support_candidate(
            targets, reference_pose, child_collision, config,
            parent_pose, parent_collision,
        )
        if candidate is not None and candidate.contact_feasible:
            return [candidate]
    penetration_limit = config.collision_allowance + config.collision_scale

    def seed_rank(seed: _ContactSeed) -> tuple[float, float, float]:
        penetration = approximate_penetration(
            seed.pose, child_collision, parent_pose, parent_collision
        )
        contact_violation = sum(
            max(0.0, gap / config.contact_gap_tolerance - 1.0)
            for gap in seed.initial_gaps
        ) + sum(
            max(
                0.0,
                normal / config.contact_normal_tolerance_deg - 1.0,
            )
            for normal in seed.initial_normals_deg
        )
        collision_violation = max(
            0.0, penetration / max(penetration_limit, 1.0e-9) - 1.0
        )
        return contact_violation + collision_violation, penetration, seed.score

    scales = _global_region_scales(config)
    candidates: list[PoseCandidate] = []
    seen_modes: set[str] = set()
    remaining_refinements = min(
        config.max_refinement_candidates, config.hypothesis_count
    )
    for level_index, scale in enumerate(scales):
        level_targets = _scaled_global_targets(targets, scale, config)
        seeds = (
            _single_contact_seeds(
                level_targets[0], reference_pose, parent_pose, config
            )
            if len(level_targets) == 1
            else _multi_contact_seeds(level_targets, parent_pose, config)
        )
        unique_seeds = []
        for seed in seeds:
            if seed.mode_id in seen_modes:
                continue
            seen_modes.add(seed.mode_id)
            unique_seeds.append(replace(seed, global_region_scale=scale))
        unique_seeds.sort(key=seed_rank)
        levels_left = len(scales) - level_index
        level_budget = math.ceil(remaining_refinements / levels_left)
        selected_seeds = unique_seeds[:level_budget]
        for seed in selected_seeds:
            candidates.append(
                _refine_contact_seed(
                    len(candidates),
                    seed,
                    level_targets,
                    reference_pose,
                    parent_pose,
                    child_collision,
                    parent_collision,
                    config,
                )
            )
        remaining_refinements -= len(selected_seeds)
        if (
            sum(value.contact_feasible for value in candidates)
            >= config.hypothesis_count
            or remaining_refinements <= 0
        ):
            break
    return candidates


def filter_and_deduplicate(
    candidates: Sequence[PoseCandidate], config: OptimizerConfig
) -> list[PoseCandidate]:
    feasible = [
        candidate
        for candidate in candidates
        if candidate.success
        and candidate.gap_errors
        and max(candidate.gap_errors) <= config.contact_gap_tolerance
        and candidate.normal_errors_deg
        and max(candidate.normal_errors_deg)
        <= config.contact_normal_tolerance_deg
        and candidate.max_penetration
        <= config.collision_allowance + config.collision_scale
    ]
    ordered = sorted(
        feasible,
        key=lambda value: (
            0 if value.strategy == "global_multi_contact_matching" else 1,
            value.contact_subset,
            value.objective_cost,
        ),
    )
    output = []
    rotation_limit = math.radians(config.dedup_rotation_deg)
    for candidate in ordered:
        if all(
            not (
                (distance := pose_distance(existing.pose, candidate.pose))[0]
                < config.dedup_translation
                and distance[1] < rotation_limit
            )
            for existing in output
        ):
            output.append(candidate)
        if len(output) >= config.hypothesis_count:
            break
    return output
