"""Contact clustering and topology-preserving surface anchoring."""

from __future__ import annotations

from functools import cached_property, lru_cache, wraps
from collections import OrderedDict

import heapq
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from sim_newton_world.PhysicsDR.core import sam3d_local_vertices

from .contact_trace import NativeContactSample


def transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ pose[:3, :3].T + pose[:3, 3]


def transform_directions(pose: np.ndarray, directions: np.ndarray) -> np.ndarray:
    return np.asarray(directions, dtype=np.float64) @ pose[:3, :3].T


@dataclass(frozen=True)
class TopologyMesh:
    name: str
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    face_normals: np.ndarray
    vertex_normals: np.ndarray
    face_adjacency: np.ndarray
    face_centroids: np.ndarray
    face_curvatures: np.ndarray

    @cached_property
    def adjacency(self):
        adjacency = {}
        for first, second in self.face_adjacency:
            adjacency.setdefault(int(first), []).append(int(second))
            adjacency.setdefault(int(second), []).append(int(first))
        return {key: tuple(value) for key, value in adjacency.items()}

    @cached_property
    def patch_cache(self):
        return OrderedDict()

    @classmethod
    def load(cls, name, path, scale):
        path = Path(path).expanduser().resolve()
        stat = path.stat()
        return _cached_topology(cls, name, path, tuple(scale), stat.st_mtime_ns, stat.st_size)

    @classmethod
    def _load_uncached(
        cls, name: str, path: str | Path, scale: Sequence[float]
    ) -> "TopologyMesh":
        path = Path(path).expanduser().resolve()
        mesh = trimesh.load(path, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"Expected a triangle mesh at {path}")
        vertices = sam3d_local_vertices(mesh.vertices, scale)
        local = trimesh.Trimesh(
            vertices=vertices, faces=np.asarray(mesh.faces), process=False
        )
        faces = np.asarray(mesh.faces, dtype=np.int64)
        face_normals = np.asarray(local.face_normals, dtype=np.float64)
        face_adjacency = np.asarray(local.face_adjacency, dtype=np.int64)
        curvature_sums = np.zeros(len(faces), dtype=np.float64)
        curvature_counts = np.zeros(len(faces), dtype=np.int64)
        if len(face_adjacency):
            first = face_adjacency[:, 0]
            second = face_adjacency[:, 1]
            cosine = np.clip(
                np.einsum("ij,ij->i", face_normals[first], face_normals[second]),
                -1.0,
                1.0,
            )
            dihedral = np.arccos(cosine)
            np.add.at(curvature_sums, first, dihedral)
            np.add.at(curvature_sums, second, dihedral)
            np.add.at(curvature_counts, first, 1)
            np.add.at(curvature_counts, second, 1)
        face_curvatures = np.divide(
            curvature_sums,
            curvature_counts,
            out=np.zeros_like(curvature_sums),
            where=curvature_counts > 0,
        )
        return cls(
            name=name,
            path=path,
            vertices=np.asarray(vertices, dtype=np.float64),
            faces=faces,
            face_normals=face_normals,
            vertex_normals=np.asarray(local.vertex_normals, dtype=np.float64),
            face_adjacency=face_adjacency,
            face_centroids=np.asarray(vertices[faces].mean(axis=1), dtype=np.float64),
            face_curvatures=face_curvatures,
        )

    def assert_correspondence(self, other: "TopologyMesh") -> None:
        if self.vertices.shape != other.vertices.shape:
            raise ValueError(
                f"{self.name}: FPSA vertex count changed from "
                f"{len(self.vertices)} to {len(other.vertices)}"
            )
        if not np.array_equal(self.faces, other.faces):
            raise ValueError(
                f"{self.name}: FPSA face topology/order differs between "
                f"{self.path} and {other.path}"
            )

    def point(self, face_id: int, barycentric: Sequence[float]) -> np.ndarray:
        barycentric = np.asarray(barycentric, dtype=np.float64)
        return barycentric @ self.vertices[self.faces[int(face_id)]]


@dataclass(frozen=True)
class SurfaceStretch:
    """Robust local FPSA stretch measured on topology-corresponding edges."""

    ratio: float
    median: float
    quantile: float
    sample_count: int


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    order = np.argsort(values)
    ordered_values = values[order]
    ordered_weights = weights[order]
    cumulative = np.cumsum(ordered_weights)
    threshold = float(quantile) * float(cumulative[-1])
    index = min(
        int(np.searchsorted(cumulative, threshold, side="left")), len(values) - 1
    )
    return float(ordered_values[index])


def estimate_surface_stretch(
    source: TopologyMesh,
    target: TopologyMesh,
    face_ids: Sequence[int],
    *,
    quantile: float = 0.90,
    minimum: float = 0.50,
    maximum: float = 2.50,
) -> SurfaceStretch:
    """Estimate local target/source surface stretch without FPSA metadata.

    FPSA preserves vertex and face ordering, so ratios of corresponding mesh
    edge lengths are a direct measurement of local deformation. A high, but
    non-maximum, weighted quantile covers anisotropic stretching without letting
    one degenerate edge make the contact-search radius explode.
    """
    source.assert_correspondence(target)
    if not 0.0 < quantile <= 1.0:
        raise ValueError("Surface-stretch quantile must be in (0, 1]")
    if not 0.0 < minimum <= maximum:
        raise ValueError("Surface-stretch bounds must satisfy 0 < min <= max")
    selected = np.asarray(
        tuple(dict.fromkeys(int(value) for value in face_ids)), dtype=np.int64
    )
    if not len(selected):
        return SurfaceStretch(1.0, 1.0, quantile, 0)
    if np.any(selected < 0) or np.any(selected >= len(source.faces)):
        raise IndexError("Surface-stretch patch contains an invalid face id")

    triangles = source.faces[selected]
    edges = np.concatenate(
        (triangles[:, (0, 1)], triangles[:, (1, 2)], triangles[:, (2, 0)]),
        axis=0,
    )
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    source_lengths = np.linalg.norm(
        source.vertices[edges[:, 0]] - source.vertices[edges[:, 1]], axis=1
    )
    target_lengths = np.linalg.norm(
        target.vertices[edges[:, 0]] - target.vertices[edges[:, 1]], axis=1
    )
    valid = (
        np.isfinite(source_lengths)
        & np.isfinite(target_lengths)
        & (source_lengths > np.finfo(np.float64).eps)
    )
    if not np.any(valid):
        return SurfaceStretch(1.0, 1.0, quantile, 0)
    weights = source_lengths[valid]
    ratios = target_lengths[valid] / weights
    finite = np.isfinite(ratios) & (ratios > 0.0)
    if not np.any(finite):
        return SurfaceStretch(1.0, 1.0, quantile, 0)
    ratios = ratios[finite]
    weights = weights[finite]
    median = _weighted_quantile(ratios, weights, 0.50)
    robust = _weighted_quantile(ratios, weights, quantile)
    return SurfaceStretch(
        ratio=float(np.clip(robust, minimum, maximum)),
        median=median,
        quantile=quantile,
        sample_count=len(ratios),
    )


@dataclass(frozen=True)
class SurfaceAnchor:
    object_name: str
    face_id: int
    barycentric: np.ndarray
    local_point: np.ndarray
    local_normal: np.ndarray
    patch_face_ids: tuple[int, ...]
    mapping_distance: float
    global_patch_face_ids: tuple[int, ...] = ()
    is_plane: bool = False
    patch_radius: float = 0.015
    global_patch_radius: float = 0.015
    patch_normal_angle_deg: float = 35.0
    patch_global_normal_angle_deg: float = 60.0
    patch_curvature_weight: float = 1.0
    patch_curvature_scale_deg: float = 15.0
    global_patch_extent_fraction: float = 0.0
    stretch_quantile: float = 0.90
    stretch_ratio_min: float = 0.50
    stretch_ratio_max: float = 2.50
    fpsa_local_stretch: float = 1.0
    fpsa_global_stretch: float = 1.0

    def transfer(
        self,
        target: TopologyMesh,
        source: TopologyMesh | None = None,
    ) -> "SurfaceAnchor":
        if self.is_plane:
            return self
        if self.object_name != target.name:
            raise ValueError(
                f"Anchor for {self.object_name!r} cannot transfer to {target.name!r}"
            )
        point = target.point(self.face_id, self.barycentric)
        normal = self.barycentric @ target.vertex_normals[
            target.faces[self.face_id]
        ]
        normal /= np.linalg.norm(normal)
        global_source_ids = self.global_patch_face_ids or self.patch_face_ids
        local_stretch = SurfaceStretch(1.0, 1.0, self.stretch_quantile, 0)
        global_stretch = local_stretch
        if source is not None:
            if self.object_name != source.name:
                raise ValueError(
                    f"Anchor for {self.object_name!r} cannot use source "
                    f"mesh {source.name!r}"
                )
            local_stretch = estimate_surface_stretch(
                source,
                target,
                self.patch_face_ids,
                quantile=self.stretch_quantile,
                minimum=self.stretch_ratio_min,
                maximum=self.stretch_ratio_max,
            )
            global_stretch = estimate_surface_stretch(
                source,
                target,
                global_source_ids,
                quantile=self.stretch_quantile,
                minimum=self.stretch_ratio_min,
                maximum=self.stretch_ratio_max,
            )
        target_patch_radius = self.patch_radius * local_stretch.ratio
        target_global_radius = max(
            target_patch_radius,
            self.global_patch_radius * global_stretch.ratio,
        )
        global_target_ids = grow_contact_patch(
            target,
            self.face_id,
            radius=target_global_radius,
            normal_angle_deg=self.patch_normal_angle_deg,
            global_normal_angle_deg=self.patch_global_normal_angle_deg,
            curvature_weight=self.patch_curvature_weight,
            curvature_scale_deg=self.patch_curvature_scale_deg,
            allowed_face_ids=global_source_ids,
        )
        return replace(
            self,
            local_point=point,
            local_normal=normal,
            patch_face_ids=grow_contact_patch(
                target,
                self.face_id,
                radius=target_patch_radius,
                normal_angle_deg=self.patch_normal_angle_deg,
                global_normal_angle_deg=self.patch_global_normal_angle_deg,
                curvature_weight=self.patch_curvature_weight,
                curvature_scale_deg=self.patch_curvature_scale_deg,
                allowed_face_ids=self.patch_face_ids,
            ),
            global_patch_face_ids=global_target_ids,
            mapping_distance=0.0,
            patch_radius=target_patch_radius,
            global_patch_radius=target_global_radius,
            fpsa_local_stretch=local_stretch.ratio,
            fpsa_global_stretch=global_stretch.ratio,
        )

    def to_dict(self) -> dict:
        return {
            "object_name": self.object_name,
            "face_id": self.face_id,
            "barycentric": self.barycentric.tolist(),
            "local_point": self.local_point.tolist(),
            "local_normal": self.local_normal.tolist(),
            "patch_face_ids": list(self.patch_face_ids),
            "global_patch_face_ids": list(
                self.global_patch_face_ids or self.patch_face_ids
            ),
            "mapping_distance": self.mapping_distance,
            "is_plane": self.is_plane,
            "patch_radius": self.patch_radius,
            "global_patch_radius": self.global_patch_radius,
            "patch_normal_angle_deg": self.patch_normal_angle_deg,
            "patch_global_normal_angle_deg": self.patch_global_normal_angle_deg,
            "patch_curvature_weight": self.patch_curvature_weight,
            "patch_curvature_scale_deg": self.patch_curvature_scale_deg,
            "global_patch_extent_fraction": self.global_patch_extent_fraction,
            "stretch_quantile": self.stretch_quantile,
            "stretch_ratio_min": self.stretch_ratio_min,
            "stretch_ratio_max": self.stretch_ratio_max,
            "fpsa_local_stretch": self.fpsa_local_stretch,
            "fpsa_global_stretch": self.fpsa_global_stretch,
        }


@dataclass(frozen=True)
class ContactCluster:
    cluster_id: int
    child: str
    parent: str
    position: np.ndarray
    normal_child_to_parent: np.ndarray
    mean_distance: float
    max_penetration: float
    mean_normal_force: float | None
    max_normal_force: float | None
    accumulated_normal_impulse: float | None
    persistence_steps: int
    persistence_fraction: float
    sample_count: int
    child_anchor: SurfaceAnchor | None = None
    parent_anchor: SurfaceAnchor | None = None
    # Keep the observations that survived persistence filtering. Centroids and
    # averaged normals alone can hide curved or multi-level contact regions.
    contact_positions: np.ndarray | None = None
    contact_normals: np.ndarray | None = None

    @property
    def importance(self) -> float:
        force = 0.0 if self.mean_normal_force is None else self.mean_normal_force
        return self.persistence_fraction * (1.0 + force)

    def with_anchors(
        self, child_anchor: SurfaceAnchor, parent_anchor: SurfaceAnchor
    ) -> "ContactCluster":
        return replace(
            self, child_anchor=child_anchor, parent_anchor=parent_anchor
        )

    def to_dict(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "child": self.child,
            "parent": self.parent,
            "position": self.position.tolist(),
            "normal_child_to_parent": self.normal_child_to_parent.tolist(),
            "mean_distance": self.mean_distance,
            "max_penetration": self.max_penetration,
            "mean_normal_force": self.mean_normal_force,
            "max_normal_force": self.max_normal_force,
            "accumulated_normal_impulse": self.accumulated_normal_impulse,
            "persistence_steps": self.persistence_steps,
            "persistence_fraction": self.persistence_fraction,
            "sample_count": self.sample_count,
            "contact_positions": (
                None if self.contact_positions is None else self.contact_positions.tolist()
            ),
            "contact_normals": (
                None if self.contact_normals is None else self.contact_normals.tolist()
            ),
            "importance": self.importance,
            "child_anchor": (
                None if self.child_anchor is None else self.child_anchor.to_dict()
            ),
            "parent_anchor": (
                None if self.parent_anchor is None else self.parent_anchor.to_dict()
            ),
        }


class _DisjointSet:
    def __init__(self, count: int):
        self.parent = np.arange(count, dtype=np.int64)

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            next_value = int(self.parent[value])
            self.parent[value] = root
            value = next_value
        return root

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first != root_second:
            self.parent[root_second] = root_first


def cluster_contacts(
    samples: Iterable[NativeContactSample],
    *,
    child: str,
    parent: str,
    sampled_steps: int,
    radius: float = 0.015,
    normal_angle_deg: float = 55.0,
    min_persistence_fraction: float = 0.20,
) -> list[ContactCluster]:
    """Cluster persistent native contacts by position and interface normal."""
    if sampled_steps < 1:
        raise ValueError("sampled_steps must be positive")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    pair_key = frozenset((child, parent))
    oriented = [
        sample.oriented(child, parent)
        for sample in samples
        if frozenset((sample.object_a, sample.object_b)) == pair_key
    ]
    if not oriented:
        return []
    positions = np.asarray([sample.position for sample in oriented])
    normals = np.asarray([sample.normal_a_to_b for sample in oriented])
    disjoint = _DisjointSet(len(oriented))
    cos_limit = float(np.cos(np.deg2rad(normal_angle_deg)))
    for first, second in cKDTree(positions).query_pairs(radius):
        if float(np.dot(normals[first], normals[second])) >= cos_limit:
            disjoint.union(first, second)

    groups: dict[int, list[int]] = {}
    for index in range(len(oriented)):
        groups.setdefault(disjoint.find(index), []).append(index)

    clusters = []
    for indices in groups.values():
        values = [oriented[index] for index in indices]
        persistence_steps = len({value.step for value in values})
        persistence_fraction = persistence_steps / sampled_steps
        if persistence_fraction < min_persistence_fraction:
            continue
        forces = np.asarray(
            [
                value.normal_force
                for value in values
                if value.normal_force is not None
            ],
            dtype=np.float64,
        )
        impulses = [
            value.normal_impulse
            for value in values
            if value.normal_impulse is not None
        ]
        weights = (
            np.asarray(
                [
                    max(value.normal_force or 0.0, 1.0e-6)
                    for value in values
                ]
            )
            if forces.size
            else np.ones(len(values), dtype=np.float64)
        )
        normal = np.average(
            np.asarray([value.normal_a_to_b for value in values]),
            axis=0,
            weights=weights,
        )
        normal /= np.linalg.norm(normal)
        distances = np.asarray([value.distance for value in values])
        clusters.append(
            ContactCluster(
                cluster_id=-1,
                child=child,
                parent=parent,
                position=np.average(
                    np.asarray([value.position for value in values]),
                    axis=0,
                    weights=weights,
                ),
                normal_child_to_parent=normal,
                mean_distance=float(np.mean(distances)),
                max_penetration=float(max(0.0, -np.min(distances))),
                mean_normal_force=(
                    None if not forces.size else float(np.mean(forces))
                ),
                max_normal_force=(
                    None if not forces.size else float(np.max(forces))
                ),
                accumulated_normal_impulse=(
                    None if not impulses else float(np.sum(impulses))
                ),
                persistence_steps=persistence_steps,
                persistence_fraction=persistence_fraction,
                sample_count=len(values),
                contact_positions=positions[indices].copy(),
                contact_normals=normals[indices].copy(),
            )
        )
    clusters.sort(key=lambda cluster: cluster.importance, reverse=True)
    return [replace(cluster, cluster_id=index) for index, cluster in enumerate(clusters)]


@dataclass(frozen=True)
class PlanarSupport:
    point: np.ndarray
    normal: np.ndarray  # Parent toward child, in the observations' frame.
    max_plane_distance: float
    max_normal_angle_deg: float
    sample_count: int

    def to_dict(self) -> dict:
        return {
            "point": self.point.tolist(),
            "normal": self.normal.tolist(),
            "max_plane_distance": self.max_plane_distance,
            "max_normal_angle_deg": self.max_normal_angle_deg,
            "sample_count": self.sample_count,
        }


def fit_contact_plane(
    positions: np.ndarray,
    support_normals: np.ndarray,
    *,
    distance_tolerance: float = 0.002,
    normal_tolerance_deg: float = 15.0,
) -> PlanarSupport | None:
    """Require one plane perpendicular to all consistently oriented normals.

    Use every observation, without force weighting or percentile trimming: a
    weak persistent side contact must still prevent simplification. A point or
    line contact is insufficient evidence of a planar support footprint.
    """
    if not np.isfinite(distance_tolerance) or distance_tolerance <= 0:
        raise ValueError("Planar contact distance tolerance must be positive")
    if not np.isfinite(normal_tolerance_deg) or not 0 <= normal_tolerance_deg < 90:
        raise ValueError("Planar contact normal tolerance must be in [0, 90)")
    points = np.asarray(positions, dtype=np.float64)
    normals = np.asarray(support_normals, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or normals.shape != points.shape
        or len(points) < 3
        or not np.all(np.isfinite(points))
        or not np.all(np.isfinite(normals))
    ):
        return None
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths <= 1.0e-12):
        return None
    normals = normals / lengths[:, None]
    normal = normals.mean(axis=0)
    length = float(np.linalg.norm(normal))
    if length <= 1.0e-12:
        return None
    normal /= length
    angle = float(np.rad2deg(np.arccos(np.clip(normals @ normal, -1, 1))).max())
    point = points.mean(axis=0)
    offsets = points - point
    distances = offsets @ normal
    max_distance = float(np.abs(distances).max())
    if angle > normal_tolerance_deg or max_distance > distance_tolerance:
        return None
    footprint = offsets - distances[:, None] * normal
    singular = np.linalg.svd(footprint, compute_uv=False) / np.sqrt(len(points))
    if singular[1] <= 1.0e-6:
        return None
    return PlanarSupport(point, normal, max_distance, angle, len(points))


def detect_planar_support(
    clusters: Sequence[ContactCluster],
    *,
    distance_tolerance: float = 0.002,
    normal_tolerance_deg: float = 15.0,
) -> PlanarSupport | None:
    """Analyze all persistent contacts of a child against its parent node.

    Clusters may refer to multiple physical objects in that node, provided
    their observations share a world frame. No scene-graph or mesh type is
    consulted. Legacy clusters without observations are never simplified.
    """
    if not clusters or len({cluster.child for cluster in clusters}) != 1:
        return None
    if any(
        cluster.contact_positions is None
        or cluster.contact_normals is None
        or len(cluster.contact_positions) != cluster.sample_count
        or len(cluster.contact_normals) != cluster.sample_count
        for cluster in clusters
    ):
        return None
    return fit_contact_plane(
        np.concatenate([cluster.contact_positions for cluster in clusters]),
        -np.concatenate([cluster.contact_normals for cluster in clusters]),
        distance_tolerance=distance_tolerance,
        normal_tolerance_deg=normal_tolerance_deg,
    )


def _cache_contact_patch(function):
    @wraps(function)
    def cached(mesh, face_id, **kwargs):
        key = (int(face_id), tuple(sorted(
            (name, tuple(value) if name == "allowed_face_ids" and value is not None else value)
            for name, value in kwargs.items())))
        if key in mesh.patch_cache:
            mesh.patch_cache.move_to_end(key)
            return mesh.patch_cache[key]
        value = function(mesh, face_id, **kwargs)
        mesh.patch_cache[key] = value
        while len(mesh.patch_cache) > 256:
            mesh.patch_cache.popitem(last=False)
        return value
    return cached


@_cache_contact_patch
def grow_contact_patch(
    mesh: TopologyMesh,
    face_id: int,
    *,
    radius: float,
    normal_angle_deg: float = 35.0,
    global_normal_angle_deg: float = 60.0,
    curvature_weight: float = 1.0,
    curvature_scale_deg: float = 15.0,
    allowed_face_ids: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Grow a contact region over adjacent faces using a surface-distance budget.

    Face-to-face and seed-to-face normal consistency are hard gates.  Curvature
    consistency is a soft cost multiplier on each graph edge, so high-curvature
    transitions are still reachable when the radius permits but are explored
    after locally similar surface regions.  ``allowed_face_ids`` restricts the
    traversal to a topology-transferred source patch.  Returned face order
    follows increasing growth cost and is therefore also the preferred sampling
    order.
    """
    face_id = int(face_id)
    if not 0 <= face_id < len(mesh.faces):
        raise IndexError(f"Face id {face_id} is outside {mesh.name!r}")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("Contact patch radius must be finite and positive")
    if not np.isfinite(normal_angle_deg) or not 0.0 < normal_angle_deg <= 180.0:
        raise ValueError("Contact patch normal angle must be in (0, 180]")
    if (
        not np.isfinite(global_normal_angle_deg)
        or not 0.0 < global_normal_angle_deg <= 180.0
    ):
        raise ValueError("Contact patch global normal angle must be in (0, 180]")
    if not np.isfinite(curvature_weight) or curvature_weight < 0.0:
        raise ValueError("Contact patch curvature weight must be non-negative")
    if not np.isfinite(curvature_scale_deg) or curvature_scale_deg <= 0.0:
        raise ValueError("Contact patch curvature scale must be positive")

    adjacency = mesh.adjacency

    allowed = (
        None
        if allowed_face_ids is None
        else {int(value) for value in allowed_face_ids}
    )
    if allowed is not None and face_id not in allowed:
        raise ValueError("Transferred contact patch does not contain its seed face")
    cosine_limit = float(np.cos(np.deg2rad(normal_angle_deg)))
    global_cosine_limit = float(
        np.cos(np.deg2rad(global_normal_angle_deg))
    )
    seed_normal = mesh.face_normals[face_id]
    curvature_scale = float(np.deg2rad(curvature_scale_deg))
    costs = {face_id: 0.0}
    frontier: list[tuple[float, int]] = [(0.0, face_id)]
    visited: list[int] = []
    while frontier:
        current_cost, current = heapq.heappop(frontier)
        if current_cost != costs.get(current) or current_cost > radius:
            continue
        visited.append(current)
        for neighbor in adjacency.get(current, ()):
            if allowed is not None and neighbor not in allowed:
                continue
            normal_dot = float(
                np.dot(mesh.face_normals[current], mesh.face_normals[neighbor])
            )
            if normal_dot < cosine_limit:
                continue
            seed_normal_dot = float(
                np.dot(seed_normal, mesh.face_normals[neighbor])
            )
            if seed_normal_dot < global_cosine_limit:
                continue
            surface_step = float(
                np.linalg.norm(
                    mesh.face_centroids[current] - mesh.face_centroids[neighbor]
                )
            )
            surface_step = max(surface_step, np.finfo(np.float64).eps)
            curvature_delta = abs(
                float(
                    mesh.face_curvatures[current]
                    - mesh.face_curvatures[neighbor]
                )
            )
            penalty = 1.0 + curvature_weight * curvature_delta / curvature_scale
            proposed = current_cost + surface_step * penalty
            if proposed > radius or proposed >= costs.get(neighbor, np.inf):
                continue
            costs[neighbor] = proposed
            heapq.heappush(frontier, (proposed, neighbor))
    return tuple(visited)


def anchor_on_mesh(
    mesh: TopologyMesh,
    pose: np.ndarray,
    world_point: Sequence[float],
    desired_world_normal: Sequence[float],
    *,
    patch_radius: float,
    global_patch_radius: float | None = None,
    patch_normal_angle_deg: float = 35.0,
    patch_global_normal_angle_deg: float = 60.0,
    patch_curvature_weight: float = 1.0,
    patch_curvature_scale_deg: float = 15.0,
    global_patch_extent_fraction: float = 0.0,
    stretch_quantile: float = 0.90,
    stretch_ratio_min: float = 0.50,
    stretch_ratio_max: float = 2.50,
) -> SurfaceAnchor:
    if global_patch_radius is None:
        global_patch_radius = patch_radius
    if (
        not np.isfinite(global_patch_extent_fraction)
        or global_patch_extent_fraction < 0.0
    ):
        raise ValueError("Global contact-region extent fraction must be non-negative")
    if global_patch_extent_fraction:
        mesh_diagonal = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
        global_patch_radius = max(
            global_patch_radius,
            mesh_diagonal * global_patch_extent_fraction,
        )
    if global_patch_radius < patch_radius:
        raise ValueError("Global contact region cannot be smaller than local patch")
    inverse = np.linalg.inv(pose)
    local_query = transform_points(inverse, np.asarray(world_point)[None])[0]
    trimesh_mesh = trimesh.Trimesh(
        vertices=mesh.vertices, faces=mesh.faces, process=False
    )
    closest, distance, face_id = trimesh.proximity.closest_point(
        trimesh_mesh, local_query[None]
    )
    face_id_value = int(face_id[0])
    barycentric = trimesh.triangles.points_to_barycentric(
        mesh.vertices[mesh.faces[face_id_value]][None], closest
    )[0]
    normal = barycentric @ mesh.vertex_normals[mesh.faces[face_id_value]]
    normal /= np.linalg.norm(normal)
    # Kept in the API because contact tracing supplies it, but mesh normals are
    # deliberately never flipped to match the observed contact direction.  A
    # flip would erase the distinction between opposite sides of a thin shell.
    _ = desired_world_normal
    local_patch = grow_contact_patch(
        mesh,
        face_id_value,
        radius=patch_radius,
        normal_angle_deg=patch_normal_angle_deg,
        global_normal_angle_deg=patch_global_normal_angle_deg,
        curvature_weight=patch_curvature_weight,
        curvature_scale_deg=patch_curvature_scale_deg,
    )
    global_patch = grow_contact_patch(
        mesh,
        face_id_value,
        radius=global_patch_radius,
        normal_angle_deg=patch_normal_angle_deg,
        global_normal_angle_deg=patch_global_normal_angle_deg,
        curvature_weight=patch_curvature_weight,
        curvature_scale_deg=patch_curvature_scale_deg,
    )
    return SurfaceAnchor(
        object_name=mesh.name,
        face_id=face_id_value,
        barycentric=np.asarray(barycentric, dtype=np.float64),
        local_point=np.asarray(closest[0], dtype=np.float64),
        local_normal=normal,
        patch_face_ids=local_patch,
        global_patch_face_ids=global_patch,
        mapping_distance=float(distance[0]),
        patch_radius=patch_radius,
        global_patch_radius=global_patch_radius,
        patch_normal_angle_deg=patch_normal_angle_deg,
        patch_global_normal_angle_deg=patch_global_normal_angle_deg,
        patch_curvature_weight=patch_curvature_weight,
        patch_curvature_scale_deg=patch_curvature_scale_deg,
        global_patch_extent_fraction=global_patch_extent_fraction,
        stretch_quantile=stretch_quantile,
        stretch_ratio_min=stretch_ratio_min,
        stretch_ratio_max=stretch_ratio_max,
    )


def plane_anchor(
    world_point: Sequence[float], desired_world_normal: Sequence[float]
) -> SurfaceAnchor:
    point = np.asarray(world_point, dtype=np.float64).copy()
    point[2] = 0.0
    normal = np.asarray(desired_world_normal, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    return SurfaceAnchor(
        object_name="Plane",
        face_id=-1,
        barycentric=np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
        local_point=point,
        local_normal=normal,
        patch_face_ids=(),
        mapping_distance=float(abs(np.asarray(world_point, dtype=np.float64)[2])),
        is_plane=True,
    )


def attach_surface_anchors(
    clusters: Sequence[ContactCluster],
    meshes: dict[str, TopologyMesh],
    poses: dict[str, np.ndarray],
    *,
    patch_radius: float,
    child_patch_radius: float | None = None,
    parent_patch_radius: float | None = None,
    global_patch_radius: float | None = None,
    child_global_patch_radius: float | None = None,
    parent_global_patch_radius: float | None = None,
    patch_normal_angle_deg: float = 35.0,
    patch_global_normal_angle_deg: float = 60.0,
    patch_curvature_weight: float = 1.0,
    patch_curvature_scale_deg: float = 15.0,
    child_global_patch_extent_fraction: float = 0.0,
    parent_global_patch_extent_fraction: float = 0.0,
    stretch_quantile: float = 0.90,
    stretch_ratio_min: float = 0.50,
    stretch_ratio_max: float = 2.50,
) -> list[ContactCluster]:
    child_patch_radius = (
        patch_radius if child_patch_radius is None else child_patch_radius
    )
    parent_patch_radius = (
        patch_radius if parent_patch_radius is None else parent_patch_radius
    )
    global_patch_radius = (
        patch_radius if global_patch_radius is None else global_patch_radius
    )
    child_global_patch_radius = (
        global_patch_radius
        if child_global_patch_radius is None
        else child_global_patch_radius
    )
    parent_global_patch_radius = (
        global_patch_radius
        if parent_global_patch_radius is None
        else parent_global_patch_radius
    )
    output = []
    for cluster in clusters:
        child_anchor = anchor_on_mesh(
            meshes[cluster.child],
            poses[cluster.child],
            cluster.position,
            cluster.normal_child_to_parent,
            patch_radius=child_patch_radius,
            global_patch_radius=child_global_patch_radius,
            patch_normal_angle_deg=patch_normal_angle_deg,
            patch_global_normal_angle_deg=patch_global_normal_angle_deg,
            patch_curvature_weight=patch_curvature_weight,
            patch_curvature_scale_deg=patch_curvature_scale_deg,
            global_patch_extent_fraction=child_global_patch_extent_fraction,
            stretch_quantile=stretch_quantile,
            stretch_ratio_min=stretch_ratio_min,
            stretch_ratio_max=stretch_ratio_max,
        )
        if cluster.parent == "Plane":
            parent_anchor = plane_anchor(
                cluster.position, -cluster.normal_child_to_parent
            )
        else:
            parent_anchor = anchor_on_mesh(
                meshes[cluster.parent],
                poses[cluster.parent],
                cluster.position,
                -cluster.normal_child_to_parent,
                patch_radius=parent_patch_radius,
                global_patch_radius=parent_global_patch_radius,
                patch_normal_angle_deg=patch_normal_angle_deg,
                patch_global_normal_angle_deg=patch_global_normal_angle_deg,
                patch_curvature_weight=patch_curvature_weight,
                patch_curvature_scale_deg=patch_curvature_scale_deg,
                global_patch_extent_fraction=parent_global_patch_extent_fraction,
                stretch_quantile=stretch_quantile,
                stretch_ratio_min=stretch_ratio_min,
                stretch_ratio_max=stretch_ratio_max,
            )
        output.append(cluster.with_anchors(child_anchor, parent_anchor))
    return output


@lru_cache(maxsize=32)
def _cached_topology(cls, name, path, scale, mtime_ns, size):
    mesh = cls._load_uncached(name, path, scale)
    for value in vars(mesh).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return mesh
