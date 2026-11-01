"""Google Scanned Objects distractors for batched Newton scenes.

The authored GSO mesh and texture are visual-only. Physics uses a cheap,
oriented bounding box, so no convex decomposition is needed.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import warp as wp

import newton

if __package__ in (None, "", "VisualDR"):
    from src.mesh_utils import load_newton_mesh
else:
    from ..src.mesh_utils import load_newton_mesh


class DistractorDR:
    _catalog_cache: dict[str, tuple[str, ...]] = {}
    _bbox_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __init__(self, seed: int = 42, **_compat):
        self.rng = np.random.default_rng(int(seed))
        self.distractor_metadata = []
        self.last_placement_stats = {}

    def clear_distractors(self):
        self.distractor_metadata = []
        self.last_placement_stats = {}

    @classmethod
    def discover_gso_meshes(cls, distractor_root: str | Path) -> tuple[str, ...]:
        """Return the canonical GSO ``*/1/meshes/model.obj`` catalog once."""
        root = str(Path(distractor_root).expanduser().resolve())
        cached = cls._catalog_cache.get(root)
        if cached is None:
            cached = tuple(str(path) for path in sorted(Path(root).glob("*/1/meshes/model.obj")))
            cls._catalog_cache[root] = cached
        return cached

    @classmethod
    def read_obj_bbox(cls, obj_path: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
        """Read OBJ vertices only; avoid loading a full mesh merely for its AABB."""
        key = str(Path(obj_path).expanduser().resolve())
        if key in cls._bbox_cache:
            return cls._bbox_cache[key]

        vmin = np.full(3, np.inf, dtype=np.float64)
        vmax = np.full(3, -np.inf, dtype=np.float64)
        vertex_count = 0
        try:
            with open(key, "r", encoding="utf-8", errors="ignore") as stream:
                for line in stream:
                    if not line.startswith("v "):
                        continue
                    values = line.split()
                    if len(values) < 4:
                        continue
                    try:
                        vertex = np.asarray(values[1:4], dtype=np.float64)
                    except ValueError:
                        continue
                    vmin = np.minimum(vmin, vertex)
                    vmax = np.maximum(vmax, vertex)
                    vertex_count += 1
        except OSError:
            return None

        dims = vmax - vmin
        if vertex_count == 0 or not np.all(np.isfinite(dims)) or float(np.max(dims)) <= 1.0e-8:
            return None
        result = (0.5 * (vmin + vmax), dims)
        cls._bbox_cache[key] = result
        return result

    @staticmethod
    def _scaled_bbox(dims: np.ndarray, target_size: float) -> tuple[np.ndarray, float]:
        scale = float(target_size) / float(np.max(dims))
        half_extents = np.maximum(0.5 * np.asarray(dims) * scale, 0.008)
        return half_extents.astype(np.float32), scale

    @staticmethod
    def _obb_xy_overlaps_with_clearance(
        center_a,
        half_extents_a,
        yaw_a,
        center_b,
        half_extents_b,
        yaw_b,
        clearance=0.0,
    ):
        """Conservative 2-D OBB overlap/clearance test using SAT.

        Returning true means the rectangles overlap or their separating gap is
        smaller than ``clearance``.  This mirrors the old PyBullet collector's
        post-load closest-point rejection without requiring a finalized Newton
        model during scene construction.
        """
        center_a = np.asarray(center_a, dtype=np.float64)[:2]
        center_b = np.asarray(center_b, dtype=np.float64)[:2]
        extents_a = np.asarray(half_extents_a, dtype=np.float64)[:2]
        extents_b = np.asarray(half_extents_b, dtype=np.float64)[:2]

        def axes(yaw):
            cosine = float(np.cos(yaw))
            sine = float(np.sin(yaw))
            return np.asarray(((cosine, sine), (-sine, cosine)), dtype=np.float64)

        axes_a = axes(yaw_a)
        axes_b = axes(yaw_b)
        delta = center_b - center_a
        required_gap = max(0.0, float(clearance))
        for axis in (*axes_a, *axes_b):
            radius_a = float(np.sum(extents_a * np.abs(axes_a @ axis)))
            radius_b = float(np.sum(extents_b * np.abs(axes_b @ axis)))
            if abs(float(np.dot(delta, axis))) >= radius_a + radius_b + required_gap:
                return False
        return True

    @staticmethod
    def _point_segment_distance_xy(point_xy, start_xy, end_xy):
        point = np.asarray(point_xy, dtype=np.float64)[:2]
        start = np.asarray(start_xy, dtype=np.float64)[:2]
        end = np.asarray(end_xy, dtype=np.float64)[:2]
        segment = end - start
        denominator = float(np.dot(segment, segment))
        if denominator <= 1.0e-12:
            return float(np.linalg.norm(point - start))
        fraction = float(np.clip(np.dot(point - start, segment) / denominator, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + fraction * segment)))

    def sample_and_add_distractors(
        self,
        builder: newton.ModelBuilder,
        *,
        distractor_root="/mnt/storage/GoogleScannedObjects",
        asset_paths=None,
        mesh_cache=None,
        num_range=(1, 5),
        target_size_range=(0.06, 0.16),
        workspace=((0.25, 0.78), (-0.42, 0.42)),
        target_xy=(0.55, 0.0),
        target_half_extents=(0.0, 0.0, 0.0),
        target_yaw=0.0,
        clearance=0.12,
        protected_obbs=(),
        protected_path_xy=(),
        protected_paths_xy=(),
        path_clearance=0.04,
        robot_base_xy=(0.0, 0.0),
        robot_base_exclusion=0.18,
        ground_z=0.0,
        collision=True,
        spawn_clearance=0.005,
        max_attempts_per_distractor=300,
        **_compat,
    ):
        """Add textured GSO visuals plus box-only static collision shapes."""
        self.clear_distractors()
        paths = tuple(asset_paths or self.discover_gso_meshes(distractor_root))
        if not paths:
            raise FileNotFoundError(
                f"No Google Scanned Objects found below {distractor_root!s}; "
                "expected */1/meshes/model.obj"
            )
        if mesh_cache is None:
            mesh_cache = {}

        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
            collision_group=0,
            is_visible=True,
        )
        collision_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu=0.8,
            restitution=0.0,
            has_shape_collision=bool(collision),
            has_particle_collision=False,
            is_visible=False,
        )

        count = int(self.rng.integers(int(num_range[0]), int(num_range[1]) + 1))
        target_xy = np.asarray(target_xy, dtype=np.float32)
        target_half_extents = np.asarray(target_half_extents, dtype=np.float32)
        robot_base_xy = np.asarray(robot_base_xy, dtype=np.float32)
        protected_path_xy = tuple(
            np.asarray(point, dtype=np.float32)[:2]
            for point in protected_path_xy
        )
        raw_paths = list(protected_paths_xy)
        if protected_path_xy:
            raw_paths.append(protected_path_xy)
        protected_paths = []
        for path in raw_paths:
            if isinstance(path, Mapping):
                points = path.get("points", ())
                local_clearance = float(path.get("clearance", path_clearance))
            else:
                points = path
                local_clearance = float(path_clearance)
            points = tuple(
                np.asarray(point, dtype=np.float32)[:2] for point in points
            )
            if points:
                protected_paths.append(
                    {"points": points, "clearance": local_clearance}
                )
        protected_obbs = tuple(
            {
                "xy": np.asarray(obb["xy"], dtype=np.float32)[:2],
                "half_extents": np.asarray(obb["half_extents"], dtype=np.float32),
                "yaw": float(obb.get("yaw", 0.0)),
                "clearance": float(obb.get("clearance", clearance)),
            }
            for obb in protected_obbs
        )
        reject_counts = {
            "target": 0,
            "protected_object": 0,
            "robot_base": 0,
            "other_distractor": 0,
            "protected_path": 0,
            "invalid_asset": 0,
        }
        for index in range(count):
            accepted = None
            for _ in range(int(max_attempts_per_distractor)):
                obj_path = str(self.rng.choice(paths))
                bbox = self.read_obj_bbox(obj_path)
                if bbox is None:
                    reject_counts["invalid_asset"] += 1
                    continue
                bbox_center, dims = bbox
                target_size = float(self.rng.uniform(*target_size_range))
                half_extents, scale = self._scaled_bbox(dims, target_size)
                xy = np.asarray(
                    [self.rng.uniform(*workspace[0]), self.rng.uniform(*workspace[1])],
                    dtype=np.float32,
                )
                yaw = float(self.rng.uniform(-np.pi, np.pi))
                radius_xy = float(np.linalg.norm(half_extents[:2]))
                if self._obb_xy_overlaps_with_clearance(
                    xy,
                    half_extents,
                    yaw,
                    target_xy,
                    target_half_extents,
                    target_yaw,
                    clearance,
                ):
                    reject_counts["target"] += 1
                    continue
                if any(
                    self._obb_xy_overlaps_with_clearance(
                        xy,
                        half_extents,
                        yaw,
                        obb["xy"],
                        obb["half_extents"],
                        obb["yaw"],
                        obb["clearance"],
                    )
                    for obb in protected_obbs
                ):
                    reject_counts["protected_object"] += 1
                    continue
                if np.linalg.norm(xy - robot_base_xy) < radius_xy + float(robot_base_exclusion):
                    reject_counts["robot_base"] += 1
                    continue
                if any(
                    self._obb_xy_overlaps_with_clearance(
                        xy,
                        half_extents,
                        yaw,
                        meta["xy"],
                        meta["half_extents"],
                        meta["yaw"],
                        clearance,
                    )
                    for meta in self.distractor_metadata
                ):
                    reject_counts["other_distractor"] += 1
                    continue
                path_is_blocked = False
                for path in protected_paths:
                    points = path["points"]
                    path_segments = zip(points[:-1], points[1:])
                    if len(points) == 1:
                        path_segments = ((points[0], points[0]),)
                    # Match sim_world's coarse path check: the object radius,
                    # path margin, and general collision clearance all count.
                    required_distance = (
                        radius_xy
                        + path["clearance"]
                        + max(0.0, float(clearance))
                    )
                    if any(
                        self._point_segment_distance_xy(xy, start, end)
                        < required_distance
                        for start, end in path_segments
                    ):
                        path_is_blocked = True
                        break
                if path_is_blocked:
                    reject_counts["protected_path"] += 1
                    continue
                accepted = (
                    obj_path,
                    bbox_center,
                    target_size,
                    half_extents,
                    scale,
                    xy,
                    yaw,
                    radius_xy,
                )
                break

            if accepted is None:
                continue

            obj_path, bbox_center, target_size, half_extents, scale, xy, yaw, radius_xy = accepted
            rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
            center_transform = wp.transform(
                wp.vec3(
                    float(xy[0]),
                    float(xy[1]),
                    float(ground_z) + float(half_extents[2]) + float(spawn_clearance),
                ),
                rotation,
            )

            collision_shape = builder.add_shape_box(
                -1,
                xform=center_transform,
                hx=float(half_extents[0]),
                hy=float(half_extents[1]),
                hz=float(half_extents[2]),
                cfg=collision_cfg,
                label=f"distractor_{index}_bbox",
            )

            mesh = mesh_cache.get(obj_path)
            if mesh is None:
                mesh = load_newton_mesh(
                    obj_path,
                    compute_inertia=False,
                    is_solid=False,
                    color=(1.0, 1.0, 1.0),
                    load_texture=True,
                )
                mesh_cache[obj_path] = mesh
            visual_offset = wp.transform(
                wp.vec3(*(-np.asarray(bbox_center, dtype=np.float32) * float(scale))),
                wp.quat_identity(),
            )
            visual_shape = builder.add_shape_mesh(
                -1,
                mesh=mesh,
                xform=center_transform * visual_offset,
                scale=(float(scale), float(scale), float(scale)),
                cfg=visual_cfg,
                color=(1.0, 1.0, 1.0),
                label=f"distractor_{index}_visual",
            )
            self.distractor_metadata.append(
                {
                    "obj_path": obj_path,
                    "xy": xy.tolist(),
                    "yaw": yaw,
                    "scale": float(scale),
                    "target_size": target_size,
                    "half_extents": half_extents.tolist(),
                    "radius_xy": radius_xy,
                    "collision_shape": int(collision_shape),
                    "visual_shape": int(visual_shape),
                }
            )
        self.last_placement_stats = {
            "requested": count,
            "accepted": len(self.distractor_metadata),
            "rejected": reject_counts,
            "protected_obbs": len(protected_obbs),
            "protected_paths": len(protected_paths),
            "protected_path_points": sum(
                len(path["points"]) for path in protected_paths
            ),
            "path_clearance": float(path_clearance),
        }
        return list(self.distractor_metadata)
