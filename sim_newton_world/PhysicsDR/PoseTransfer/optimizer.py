"""Local, multi-hypothesis SE(3) optimization with contact relocation."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from functools import wraps
from collections import OrderedDict
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR.core import ObjectGeometry

from .contacts import (
    ContactCluster,
    SurfaceAnchor,
    TopologyMesh,
    grow_contact_patch,
    transform_directions,
    transform_points,
)


def pose_distance(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    delta = np.linalg.inv(first) @ second
    return (
        float(np.linalg.norm(delta[:3, 3])),
        float(np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec())),
    )


@dataclass(frozen=True)
class OptimizerConfig:
    backend: str = "warp"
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
        object.__setattr__(
            self, "global_region_scales", tuple(self.global_region_scales)
        )
        if self.backend != "warp":
            raise ValueError("Only optimizer.backend=warp is supported")
        if (
            min(
                self.gpu_batch_size,
                self.hypothesis_count,
                self.max_refinement_candidates,
                self.outer_iterations,
                self.max_nfev,
                self.twist_samples,
            )
            < 1
        ):
            raise ValueError("Optimizer budgets and iteration counts must be positive")
        if self.collision_metric_samples < 0:
            raise ValueError("collision_metric_samples must be nonnegative")
        if any(
            not np.isfinite(value) or value <= 0
            for value in (
                self.refinement_gap_tolerance,
                self.refinement_normal_tolerance_deg,
            )
        ):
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
        return np.asarray(
            [
                approximate_penetration(
                    child_pose, child_model, value.pose, value.collision
                )
                for value in environment.values()
            ]
        )
    return np.asarray(
        [approximate_penetration(child_pose, child_model, parent_pose, environment)]
    )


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
        return float(
            np.max(
                collision_penetrations(
                    child_pose, child_model, parent_pose, parent_model
                ),
                initial=0.0,
            )
        )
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
            parent_in_child = transform_points(parent_to_child, parent_part.vertices)
            second = _point_penetrations(parent_in_child, (child_part,))
            maximum = max(maximum, float(np.max(second, initial=0.0)))
    return maximum


_PATCH_SAMPLE_CACHE = OrderedDict()


def _cached_patch_samples(function):
    @wraps(function)
    def cached(anchor, mesh, config, *, global_region=False, relocation_origin=None):
        key = (
            id(mesh),
            anchor.is_plane,
            anchor.face_id,
            np.asarray(anchor.local_point).tobytes(),
            np.asarray(anchor.local_normal).tobytes(),
            tuple(anchor.patch_face_ids),
            tuple(anchor.global_patch_face_ids),
            config,
            global_region,
            None
            if relocation_origin is None
            else np.asarray(relocation_origin).tobytes(),
        )
        if key in _PATCH_SAMPLE_CACHE:
            _PATCH_SAMPLE_CACHE.move_to_end(key)
            return _PATCH_SAMPLE_CACHE[key][1]
        result = function(
            anchor,
            mesh,
            config,
            global_region=global_region,
            relocation_origin=relocation_origin,
        )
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
        parent_points, parent_normals = _world_patch(
            parent_samples, _target_parent_pose(target, parent_pose)
        )
        child_point = child_points[child_index]
        parent_point = parent_points[parent_index]
        child_normal = child_normals[child_index]
        parent_normal = parent_normals[parent_index]
        gap = float(np.linalg.norm(child_point - parent_point))
        compatibility = float(np.clip(-np.dot(child_normal, parent_normal), -1.0, 1.0))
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


def contact_target_modes(
    targets: Sequence[ContactTarget], *, limit: int
) -> list[tuple[ContactTarget, ...]]:
    """Enumerate both parent and intra-node contact subsets within the budget.

    Each moving child needs a parent anchor to seed its pose, not every source
    cluster. Rollout still checks the scene graph's required contact relations.
    """
    mandatory = tuple(target for target in targets if target.mandatory)
    optional = tuple(target for target in targets if not target.mandatory)
    if not mandatory:
        raise ValueError("At least one mandatory Parent Node contact is required")
    if limit < 1 or (optional and limit < 2):
        raise ValueError("Hypothesis/refinement budget must cover both contact modes")
    modes = [mandatory]
    if optional:
        modes.append(mandatory + optional)
    children = {t.cluster.child for t in mandatory}
    seen = {frozenset(id(t) for t in mode) for mode in modes}
    # Lazy enumeration: full and parent-only fits remain available, followed by
    # smaller subsets of ALL clusters, including mixtures of parent/intra-node.
    for size in range(len(children), len(targets)):
        for subset in itertools.combinations(targets, size):
            if len(modes) >= limit:
                return modes
            if not children.issubset(t.cluster.child for t in subset if t.mandatory):
                continue
            key = frozenset(id(t) for t in subset)
            if key not in seen:
                modes.append(subset)
                seen.add(key)
    return modes


def optimize_pose_hypotheses(
    targets,
    reference_pose,
    *,
    child_collision,
    fixed_objects,
    config=OptimizerConfig(),
    mode_diagnostics=None,
    batch_engine=None,
    geometries=None,
):
    """Single-member adapter to the shared Warp engine."""
    if batch_engine is None or geometries is None:
        raise ValueError("Warp optimization requires batch_engine and geometries")
    from .gpu_optimizer import SolveRequest

    name = targets[0].cluster.child
    return batch_engine.solve(
        [
            SolveRequest(
                list(targets),
                {name: reference_pose},
                {name: child_collision},
                dict(fixed_objects),
                config,
                dict(geometries),
                mode_diagnostics if mode_diagnostics is not None else [],
            )
        ]
    )[0]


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
        and max(candidate.normal_errors_deg) <= config.contact_normal_tolerance_deg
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
