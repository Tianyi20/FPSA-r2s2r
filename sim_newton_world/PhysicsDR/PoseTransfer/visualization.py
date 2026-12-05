"""Static diagnostics and read-only rollout videos for pose transfer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import warp as wp

from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.src.viewer import LimitedWorldViewerGL

from .contact_trace import ContactRolloutTrace
from .contacts import (
    ContactCluster,
    SurfaceAnchor,
    TopologyMesh,
    transform_directions,
    transform_points,
)


@dataclass(frozen=True)
class PoseTransferVisualizationConfig:
    """Output-oriented visualization settings for the pose-transfer pipeline."""

    enabled: bool = False
    source_contacts: bool = True
    transferred_anchors: bool = True
    optimization_hypotheses: bool = True
    physics_validation: bool = True
    physics_rollout: bool = True
    strict: bool = False
    headless: bool = True
    video_fps: int = 30
    rollout_top_k: int = 10
    rollout_page_size: int = 10
    hypothesis_top_k: int = 16
    hypothesis_page_size: int = 16
    figure_dpi: int = 140
    mesh_face_limit: int = 1200
    contact_normal_length: float = 0.02

    @classmethod
    def from_mapping(
        cls, data: Mapping[str, Any]
    ) -> "PoseTransferVisualizationConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                f"Unknown pose-transfer visualization fields: {sorted(unknown)}"
            )
        config = cls(**{key: value for key, value in data.items() if key in allowed})
        if config.video_fps < 1:
            raise ValueError("visualization.video_fps must be positive")
        if config.rollout_top_k < 1 or config.hypothesis_top_k < 1:
            raise ValueError("visualization top-k values must be positive")
        if config.rollout_page_size < 1 or config.hypothesis_page_size < 1:
            raise ValueError("visualization page sizes must be positive")
        if config.figure_dpi < 72:
            raise ValueError("visualization.figure_dpi must be at least 72")
        if config.mesh_face_limit < 100:
            raise ValueError("visualization.mesh_face_limit must be at least 100")
        if (
            not np.isfinite(config.contact_normal_length)
            or config.contact_normal_length <= 0.0
        ):
            raise ValueError(
                "visualization.contact_normal_length must be finite and positive"
            )
        return config


_OBJECT_COLORS = {
    "mug_tree": (0.25, 0.52, 0.86),
    "manipulated_cup": (0.95, 0.52, 0.20),
}


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    return plt, Poly3DCollection


def _draw_mesh(
    ax,
    mesh: TopologyMesh,
    pose: np.ndarray,
    *,
    face_limit: int,
    color: tuple[float, float, float],
    alpha: float = 0.36,
) -> tuple[np.ndarray, np.ndarray]:
    _, poly_collection = _matplotlib()
    vertices = transform_points(pose, mesh.vertices)
    face_count = len(mesh.faces)
    if face_count > face_limit:
        ids = np.linspace(0, face_count - 1, face_limit, dtype=np.int64)
        faces = mesh.faces[ids]
    else:
        faces = mesh.faces
    triangles = vertices[faces]
    collection = poly_collection(
        triangles,
        facecolor=(*color, alpha),
        edgecolor=(*color, min(0.16, alpha)),
        linewidth=0.08,
    )
    ax.add_collection3d(collection)
    return vertices.min(axis=0), vertices.max(axis=0)


def _combine_bounds(
    bounds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.min(np.asarray([value[0] for value in bounds]), axis=0),
        np.max(np.asarray([value[1] for value in bounds]), axis=0),
    )


def _set_equal_bounds(
    ax,
    minimum: np.ndarray,
    maximum: np.ndarray,
    *,
    padding_fraction: float = 0.08,
) -> None:
    minimum = np.asarray(minimum, dtype=np.float64)
    maximum = np.asarray(maximum, dtype=np.float64)
    center = 0.5 * (minimum + maximum)
    span = max(float(np.max(maximum - minimum)), 0.05)
    radius = 0.5 * span * (1.0 + 2.0 * padding_fraction)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))


def _draw_plane(ax, minimum: np.ndarray, maximum: np.ndarray) -> None:
    _, poly_collection = _matplotlib()
    padding = max(0.03, 0.1 * float(np.max(maximum[:2] - minimum[:2])))
    x0, y0 = minimum[:2] - padding
    x1, y1 = maximum[:2] + padding
    plane = np.asarray(
        [[[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]]
    )
    ax.add_collection3d(
        poly_collection(
            plane,
            facecolor=(0.56, 0.60, 0.64, 0.16),
            edgecolor=(0.35, 0.38, 0.42, 0.35),
            linewidth=0.6,
        )
    )


def _style_axis(ax, title: str) -> None:
    ax.set_title(title, fontsize=9, pad=4)
    ax.view_init(elev=23.0, azim=-58.0)
    ax.set_xlabel("x [m]", fontsize=7, labelpad=-2)
    ax.set_ylabel("y [m]", fontsize=7, labelpad=-2)
    ax.set_zlabel("z [m]", fontsize=7, labelpad=-2)
    ax.tick_params(labelsize=6, pad=-2)
    ax.grid(True, alpha=0.18)


def _anchor_world(
    cluster: ContactCluster,
    side: str,
    poses: Mapping[str, np.ndarray],
) -> np.ndarray:
    anchor = cluster.child_anchor if side == "child" else cluster.parent_anchor
    if anchor is None:
        raise ValueError("Contact cluster is missing surface anchors")
    if anchor.is_plane:
        return anchor.local_point
    return transform_points(
        poses[cluster.child if side == "child" else cluster.parent],
        anchor.local_point[None],
    )[0]


def _draw_contact_clusters(
    ax,
    clusters: Sequence[ContactCluster],
    poses: Mapping[str, np.ndarray],
    *,
    normal_length: float,
    color_offset: int,
) -> None:
    plt, _ = _matplotlib()
    color_map = plt.get_cmap("tab20")
    for index, cluster in enumerate(clusters):
        color = color_map((color_offset + index) % 20)
        position = cluster.position
        child_anchor = _anchor_world(cluster, "child", poses)
        parent_anchor = _anchor_world(cluster, "parent", poses)
        ax.scatter(*position, color=color, marker="o", s=32, depthshade=False)
        ax.scatter(*child_anchor, color=color, marker="x", s=35, depthshade=False)
        ax.scatter(
            *parent_anchor,
            facecolors="none",
            edgecolors=[color],
            marker="^",
            s=38,
            depthshade=False,
        )
        ax.plot(
            [child_anchor[0], parent_anchor[0]],
            [child_anchor[1], parent_anchor[1]],
            [child_anchor[2], parent_anchor[2]],
            color=color,
            linewidth=1.0,
            linestyle="--",
        )
        normal = cluster.normal_child_to_parent * normal_length
        ax.quiver(
            position[0],
            position[1],
            position[2],
            normal[0],
            normal[1],
            normal[2],
            color=color,
            linewidth=1.4,
            arrow_length_ratio=0.25,
        )
        ax.text(
            position[0],
            position[1],
            position[2],
            f" C{cluster.cluster_id}",
            color=color,
            fontsize=7,
        )


def _draw_raw_contacts(
    ax,
    trace: ContactRolloutTrace,
    child: str,
    parent: str,
    *,
    color: tuple[float, float, float],
) -> None:
    pair = frozenset((child, parent))
    points = np.asarray(
        [
            sample.position
            for sample in trace.samples
            if frozenset((sample.object_a, sample.object_b)) == pair
        ],
        dtype=np.float64,
    )
    if points.size:
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=(*color, 0.16),
            marker=".",
            s=4,
            depthshade=False,
        )


def render_source_contacts(
    output_path: str | Path,
    trace: ContactRolloutTrace,
    clusters_by_relation: Mapping[str, Sequence[ContactCluster]],
    meshes: Mapping[str, TopologyMesh],
    poses: Mapping[str, np.ndarray],
    config: PoseTransferVisualizationConfig,
) -> Path:
    """Render raw native contacts, retained clusters, normals, and mesh anchors."""
    plt, _ = _matplotlib()
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    relations = [
        (key, *key.split("->", 1)) for key in clusters_by_relation
    ]
    panels = [("Source contact overview", None)] + [
        (f"{child} / {parent} contact region", (key, child, parent))
        for key, child, parent in relations
    ]
    columns = min(3, len(panels))
    rows = math.ceil(len(panels) / columns)
    figure = plt.figure(figsize=(6.0 * columns, 6.4 * rows))
    for panel_index, (title, relation) in enumerate(panels, start=1):
        ax = figure.add_subplot(rows, columns, panel_index, projection="3d")
        mesh_bounds = []
        for name, mesh in meshes.items():
            mesh_bounds.append(
                _draw_mesh(
                    ax,
                    mesh,
                    poses[name],
                    face_limit=config.mesh_face_limit,
                    color=_OBJECT_COLORS.get(name, (0.55, 0.55, 0.55)),
                )
            )
        scene_minimum, scene_maximum = _combine_bounds(mesh_bounds)
        _draw_plane(ax, scene_minimum, scene_maximum)

        selected_relations = relations if relation is None else [relation]
        focus_points = []
        for relation_index, (key, child, parent) in enumerate(selected_relations):
            relation_clusters = list(clusters_by_relation.get(key, ()))
            _draw_raw_contacts(
                ax,
                trace,
                child,
                parent,
                color=(0.15, 0.15, 0.15),
            )
            _draw_contact_clusters(
                ax,
                relation_clusters,
                poses,
                normal_length=config.contact_normal_length,
                color_offset=relation_index * 10,
            )
            focus_points.extend(cluster.position for cluster in relation_clusters)

        if relation is None or not focus_points:
            _set_equal_bounds(ax, scene_minimum, scene_maximum)
        else:
            focus = np.asarray(focus_points)
            padding = max(0.025, 2.0 * config.contact_normal_length)
            _set_equal_bounds(
                ax,
                focus.min(axis=0) - padding,
                focus.max(axis=0) + padding,
                padding_fraction=0.02,
            )
        _style_axis(ax, title)

    figure.suptitle(
        "Native contacts and FPSA source anchors\n"
        "dot: native contact samples   circle: cluster centroid   x: child anchor   "
        "triangle: parent anchor   arrow: child-to-parent normal",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    figure.savefig(output_path, dpi=config.figure_dpi, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _draw_anchor_patch(
    ax,
    mesh: TopologyMesh | None,
    anchor: SurfaceAnchor,
    pose: np.ndarray,
    config: PoseTransferVisualizationConfig,
    *,
    color: tuple[float, float, float],
    marker: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one mesh plus its region-grown patch, seed face, point, and normal."""
    _, poly_collection = _matplotlib()
    if anchor.is_plane:
        # Plane anchors are world-space contacts, with no mesh or face topology.
        point = anchor.local_point
        radius = max(anchor.patch_radius, config.contact_normal_length)
        _draw_plane(ax, point - radius, point + radius)
        ax.scatter(*point, color=(0.05, 0.05, 0.05), marker=marker, s=40)
        ax.quiver(
            *point, *(anchor.local_normal * config.contact_normal_length),
            color=(0.05, 0.05, 0.05), linewidth=1.5,
        )
        return point - radius, point + radius
    _draw_mesh(
        ax,
        mesh,
        pose,
        face_limit=config.mesh_face_limit,
        color=_OBJECT_COLORS.get(mesh.name, (0.55, 0.55, 0.55)),
        alpha=0.16,
    )
    vertices = transform_points(pose, mesh.vertices)
    patch_ids = np.asarray(
        anchor.patch_face_ids or (anchor.face_id,), dtype=np.int64
    )
    patch_triangles = vertices[mesh.faces[patch_ids]]
    ax.add_collection3d(
        poly_collection(
            patch_triangles,
            facecolor=(*color, 0.70),
            edgecolor=(*color, 0.95),
            linewidth=0.35,
        )
    )
    seed_triangle = vertices[mesh.faces[int(anchor.face_id)]][None]
    ax.add_collection3d(
        poly_collection(
            seed_triangle,
            facecolor=(0.95, 0.10, 0.12, 0.88),
            edgecolor=(0.30, 0.02, 0.02, 1.0),
            linewidth=0.8,
        )
    )
    point = transform_points(pose, anchor.local_point[None])[0]
    normal = transform_directions(pose, anchor.local_normal[None])[0]
    ax.scatter(*point, color=(0.05, 0.05, 0.05), marker=marker, s=40)
    vector = normal * config.contact_normal_length
    ax.quiver(
        *point,
        *vector,
        color=(0.05, 0.05, 0.05),
        linewidth=1.5,
        arrow_length_ratio=0.22,
    )
    patch_points = patch_triangles.reshape(-1, 3)
    minimum = np.minimum(patch_points.min(axis=0), point)
    maximum = np.maximum(patch_points.max(axis=0), point)
    padding = max(0.004, 0.5 * config.contact_normal_length)
    return minimum - padding, maximum + padding


def _anchor_pair_metrics(
    cluster: ContactCluster,
    child_anchor: SurfaceAnchor,
    parent_anchor: SurfaceAnchor,
    poses: Mapping[str, np.ndarray],
) -> tuple[float, float]:
    child_pose = poses[cluster.child]
    child_point = transform_points(child_pose, child_anchor.local_point[None])[0]
    child_normal = transform_directions(
        child_pose, child_anchor.local_normal[None]
    )[0]
    if parent_anchor.is_plane:
        parent_point = parent_anchor.local_point
        parent_normal = parent_anchor.local_normal
    else:
        parent_pose = poses[cluster.parent]
        parent_point = transform_points(
            parent_pose, parent_anchor.local_point[None]
        )[0]
        parent_normal = transform_directions(
            parent_pose, parent_anchor.local_normal[None]
        )[0]
    gap = float(np.linalg.norm(child_point - parent_point))
    compatibility = float(np.clip(-np.dot(child_normal, parent_normal), -1.0, 1.0))
    return gap, float(np.rad2deg(np.arccos(compatibility)))


def _anchor_transfer_record(
    cluster: ContactCluster,
    source_child: SurfaceAnchor,
    target_child: SurfaceAnchor,
    source_parent: SurfaceAnchor,
    target_parent: SurfaceAnchor,
    poses: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    def side(source: SurfaceAnchor, target: SurfaceAnchor) -> dict[str, Any]:
        cosine = float(
            np.clip(np.dot(source.local_normal, target.local_normal), -1.0, 1.0)
        )
        return {
            "face_id": source.face_id,
            "target_face_id": target.face_id,
            "face_id_preserved": source.face_id == target.face_id,
            "barycentric": source.barycentric.tolist(),
            "target_barycentric": target.barycentric.tolist(),
            "source_patch_face_count": len(source.patch_face_ids),
            "target_patch_face_count": len(target.patch_face_ids),
            "source_global_patch_face_count": len(
                source.global_patch_face_ids or source.patch_face_ids
            ),
            "target_global_patch_face_count": len(
                target.global_patch_face_ids or target.patch_face_ids
            ),
            "source_patch_radius_m": source.patch_radius,
            "target_patch_radius_m": target.patch_radius,
            "source_global_patch_radius_m": source.global_patch_radius,
            "target_global_patch_radius_m": target.global_patch_radius,
            "fpsa_local_stretch": target.fpsa_local_stretch,
            "fpsa_global_stretch": target.fpsa_global_stretch,
            "target_patch_contains_anchor_face": (
                target.face_id in target.patch_face_ids
            ),
            "local_anchor_displacement_m": float(
                np.linalg.norm(target.local_point - source.local_point)
            ),
            "normal_change_deg": float(np.rad2deg(np.arccos(cosine))),
            "source_local_point": source.local_point.tolist(),
            "target_local_point": target.local_point.tolist(),
            "source_local_normal": source.local_normal.tolist(),
            "target_local_normal": target.local_normal.tolist(),
        }

    source_gap, source_normal_error = _anchor_pair_metrics(
        cluster, source_child, source_parent, poses
    )
    target_gap, target_normal_error = _anchor_pair_metrics(
        cluster, target_child, target_parent, poses
    )
    return {
        "cluster_id": cluster.cluster_id,
        "child": cluster.child,
        "parent": cluster.parent,
        "child_anchor": side(source_child, target_child),
        "parent_anchor": side(source_parent, target_parent),
        "source_reference_gap_m": source_gap,
        "target_reference_gap_m": target_gap,
        "source_reference_normal_error_deg": source_normal_error,
        "target_reference_normal_error_deg": target_normal_error,
    }


def _draw_anchor_pair_world(
    ax,
    cluster: ContactCluster,
    child_mesh: TopologyMesh,
    parent_mesh: TopologyMesh | None,
    child_anchor: SurfaceAnchor,
    parent_anchor: SurfaceAnchor,
    poses: Mapping[str, np.ndarray],
    config: PoseTransferVisualizationConfig,
) -> tuple[float, float]:
    child_bounds = _draw_anchor_patch(
        ax,
        child_mesh,
        child_anchor,
        poses[cluster.child],
        config,
        color=(0.95, 0.48, 0.08),
        marker="x",
    )
    parent_pose = np.eye(4) if parent_anchor.is_plane else poses[cluster.parent]
    parent_bounds = _draw_anchor_patch(
        ax,
        parent_mesh,
        parent_anchor,
        parent_pose,
        config,
        color=(0.12, 0.55, 0.90),
        marker="^",
    )
    child_point = transform_points(
        poses[cluster.child], child_anchor.local_point[None]
    )[0]
    parent_point = transform_points(
        parent_pose, parent_anchor.local_point[None]
    )[0]
    ax.plot(
        [child_point[0], parent_point[0]],
        [child_point[1], parent_point[1]],
        [child_point[2], parent_point[2]],
        color=(0.10, 0.10, 0.10),
        linestyle="--",
        linewidth=1.1,
    )
    minimum, maximum = _combine_bounds((child_bounds, parent_bounds))
    _set_equal_bounds(ax, minimum, maximum, padding_fraction=0.02)
    return _anchor_pair_metrics(cluster, child_anchor, parent_anchor, poses)


def render_transferred_contact_anchors(
    output_path: str | Path,
    experiment_name: str,
    clusters: Sequence[ContactCluster],
    source_meshes: Mapping[str, TopologyMesh],
    target_meshes: Mapping[str, TopologyMesh],
    reference_poses: Mapping[str, np.ndarray],
    config: PoseTransferVisualizationConfig,
) -> dict[str, Any]:
    """Compare source anchors with their topology-transferred FPSA anchors."""
    if not clusters:
        raise ValueError("Cannot visualize an empty contact-cluster list")
    plt, _ = _matplotlib()
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = output_path.with_suffix(".json")
    columns = 6
    rows = len(clusters)
    figure = plt.figure(figsize=(4.0 * columns, 3.8 * rows + 0.8))
    records = []
    for row, cluster in enumerate(clusters):
        if cluster.child_anchor is None or cluster.parent_anchor is None:
            raise ValueError("Contact cluster is missing source anchors")
        source_child = cluster.child_anchor
        source_parent = cluster.parent_anchor
        target_child = source_child.transfer(
            target_meshes[cluster.child], source_meshes[cluster.child]
        )
        target_parent = (
            source_parent if source_parent.is_plane else source_parent.transfer(
                target_meshes[cluster.parent], source_meshes[cluster.parent]
            )
        )
        records.append(
            _anchor_transfer_record(
                cluster,
                source_child,
                target_child,
                source_parent,
                target_parent,
                reference_poses,
            )
        )

        local_panels = (
            ("Source child", source_meshes[cluster.child], source_child, "x"),
            ("FPSA child", target_meshes[cluster.child], target_child, "x"),
            ("Source parent", source_meshes.get(cluster.parent), source_parent, "^"),
            ("FPSA parent", target_meshes.get(cluster.parent), target_parent, "^"),
        )
        for column, (label, mesh, anchor, marker) in enumerate(local_panels):
            ax = figure.add_subplot(
                rows,
                columns,
                row * columns + column + 1,
                projection="3d",
            )
            bounds = _draw_anchor_patch(
                ax,
                mesh,
                anchor,
                np.eye(4),
                config,
                color=(0.88, 0.63, 0.08),
                marker=marker,
            )
            _set_equal_bounds(ax, *bounds, padding_fraction=0.02)
            _style_axis(
                ax,
                f"C{cluster.cluster_id} {label}: {anchor.object_name}\n"
                f"face={anchor.face_id}, patch={len(anchor.patch_face_ids)}",
            )

        source_ax = figure.add_subplot(
            rows, columns, row * columns + 5, projection="3d"
        )
        source_gap, source_error = _draw_anchor_pair_world(
            source_ax,
            cluster,
            source_meshes[cluster.child],
            source_meshes.get(cluster.parent),
            source_child,
            source_parent,
            reference_poses,
            config,
        )
        _style_axis(
            source_ax,
            f"C{cluster.cluster_id} source reference\n"
            f"gap={source_gap * 1000.0:.2f} mm, normal={source_error:.1f} deg",
        )

        target_ax = figure.add_subplot(
            rows, columns, row * columns + 6, projection="3d"
        )
        target_gap, target_error = _draw_anchor_pair_world(
            target_ax,
            cluster,
            target_meshes[cluster.child],
            target_meshes.get(cluster.parent),
            target_child,
            target_parent,
            reference_poses,
            config,
        )
        _style_axis(
            target_ax,
            f"C{cluster.cluster_id} FPSA reference\n"
            f"gap={target_gap * 1000.0:.2f} mm, normal={target_error:.1f} deg",
        )

    figure.suptitle(
        f"Transferred contact anchors: {experiment_name}\n"
        "yellow: region-grown patch   red: seed face   black: unflipped mesh normal   "
        "dashed: child-parent anchor gap",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure.savefig(output_path, dpi=config.figure_dpi, bbox_inches="tight")
    plt.close(figure)
    diagnostics_path.write_text(
        json.dumps(
            {
                "experiment": experiment_name,
                "reference_pose_semantics": (
                    "FPSA geometries at settled source poses before pose optimization"
                ),
                "clusters": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"image": str(output_path), "diagnostics": str(diagnostics_path)}


def _draw_selected_contacts(ax, candidate, *, color_offset: int) -> None:
    plt, _ = _matplotlib()
    color_map = plt.get_cmap("tab20")
    for index, contact in enumerate(candidate.selected_contacts):
        color = color_map((color_offset + contact.cluster_id + index) % 20)
        child = contact.child_point_world
        parent = contact.parent_point_world
        ax.scatter(*child, color=color, marker="x", s=24, depthshade=False)
        ax.scatter(
            *parent,
            facecolors="none",
            edgecolors=[color],
            marker="^",
            s=26,
            depthshade=False,
        )
        ax.plot(
            [child[0], parent[0]],
            [child[1], parent[1]],
            [child[2], parent[2]],
            color=color,
            linewidth=0.9,
            linestyle="--",
        )


def _draw_scene(ax, scene, meshes, config) -> None:
    bounds = []
    for name, mesh in meshes.items():
        bounds.append(
            _draw_mesh(
                ax,
                mesh,
                scene.hypothesis.poses[name],
                face_limit=config.mesh_face_limit,
                color=_OBJECT_COLORS.get(name, (0.55, 0.55, 0.55)),
            )
        )
    minimum, maximum = _combine_bounds(bounds)
    _draw_plane(ax, minimum, maximum)
    _draw_selected_contacts(ax, scene.parent_candidate, color_offset=0)
    _draw_selected_contacts(ax, scene.child_candidate, color_offset=10)
    _set_equal_bounds(ax, minimum, maximum, padding_fraction=0.04)
    ax.view_init(elev=22.0, azim=-58.0)
    ax.set_axis_off()


def _sortable_physics_quality(scene: Any) -> float:
    physics = getattr(scene, "physics", None)
    if physics is None:
        return -math.inf
    quality = float(physics.quality)
    return quality if np.isfinite(quality) else -math.inf


def rank_scenes_by_physics_quality(scenes: Sequence[Any]) -> list[Any]:
    """Use the same deterministic Top-K semantics as initial-archive replay."""
    return sorted(
        scenes,
        key=lambda scene: (
            -_sortable_physics_quality(scene),
            int(scene.candidate_id),
        ),
    )


def _optimization_scene_rank(scene: Any) -> tuple[bool, float, int]:
    candidates = (scene.parent_candidate, scene.child_candidate)
    feasible = all(bool(value.contact_feasible) for value in candidates)
    cost = sum(float(value.objective_cost) for value in candidates)
    if not np.isfinite(cost):
        cost = math.inf
    return not feasible, cost, int(scene.candidate_id)


def render_hypothesis_grid(
    output_path: str | Path,
    experiment_name: str,
    scenes: Sequence[Any],
    meshes: Mapping[str, TopologyMesh],
    config: PoseTransferVisualizationConfig,
    *,
    include_physics: bool,
) -> list[Path]:
    """Render a compact Top-K diagnostic rather than an exhaustive image dump."""
    if not scenes:
        raise ValueError("Cannot visualize an empty hypothesis list")
    plt, _ = _matplotlib()
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if include_physics:
        ranked = rank_scenes_by_physics_quality(scenes)
        selection_label = "highest physics quality"
    else:
        ranked = sorted(scenes, key=_optimization_scene_rank)
        selection_label = "contact-feasible lowest objective"
    selected = list(ranked[: config.hypothesis_top_k])
    page_size = config.hypothesis_page_size
    page_count = math.ceil(len(selected) / page_size)
    outputs = []
    for page_index in range(page_count):
        page = selected[page_index * page_size : (page_index + 1) * page_size]
        columns = min(4, max(1, math.ceil(math.sqrt(len(page)))))
        rows = math.ceil(len(page) / columns)
        figure = plt.figure(figsize=(4.0 * columns, 3.7 * rows + 0.6))
        for slot, scene in enumerate(page, start=1):
            ax = figure.add_subplot(rows, columns, slot, projection="3d")
            _draw_scene(ax, scene, meshes, config)
            child = scene.child_candidate
            if include_physics:
                physics = scene.physics
                if physics is None:
                    raise ValueError("Physics summary requested before validation")
                status = "PASS" if physics.passed else "FAIL"
                color = "#16853f" if physics.passed else "#b42318"
                title = (
                    f"C{scene.candidate_id:03d}  {status}  q={physics.quality:.3f}\n"
                    f"motion={physics.motion_cost:.3g}  "
                    f"drift={physics.drift_cost:.3g}  "
                    f"pen={physics.max_penetration * 1000.0:.2f} mm"
                )
            else:
                color = "#234e8c"
                title = (
                    f"C{scene.candidate_id:03d}  "
                    f"subset={list(child.contact_subset)}  "
                    f"region={child.global_region_scale:.3g}\n"
                    f"cost={child.objective_cost:.3g}  "
                    f"proxy pen={child.max_penetration * 1000.0:.2f} mm  "
                    f"delta={child.pose_translation_delta * 1000.0:.1f} mm/"
                    f"{child.pose_rotation_delta_deg:.1f} deg"
                )
            ax.set_title(title, color=color, fontsize=8, pad=1)
        for slot in range(len(page) + 1, rows * columns + 1):
            ax = figure.add_subplot(rows, columns, slot)
            ax.axis("off")
        phase = "Physics validation" if include_physics else "Optimization hypotheses"
        figure.suptitle(
            f"{phase}: {experiment_name}  page {page_index + 1}/{page_count}\n"
            f"showing Top {len(selected)}/{len(scenes)} by {selection_label}; "
            "x: child contact, triangle: parent contact, dashed: gap",
            fontsize=12,
        )
        figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        page_path = (
            output_path
            if page_count == 1
            else output_path.with_name(
                f"{output_path.stem}_page_{page_index + 1:03d}_of_"
                f"{page_count:03d}{output_path.suffix}"
            )
        )
        figure.savefig(page_path, dpi=config.figure_dpi, bbox_inches="tight")
        plt.close(figure)
        outputs.append(page_path)
    return outputs


class PhysicsRolloutVideoRenderer:
    """Replay validation inputs with the same solver and render a tiled MP4."""

    def __init__(
        self,
        evaluator: NewtonBatchEvaluator,
        config: PoseTransferVisualizationConfig,
    ) -> None:
        self.config = config
        self.viewer = LimitedWorldViewerGL(
            headless=config.headless,
            paused=False,
            visible_world_limit=config.rollout_page_size,
        )
        self.evaluator = NewtonBatchEvaluator(
            evaluator.assets,
            evaluator.shape_config,
            evaluator.solver_config,
            evaluator.objective_config,
            device=evaluator.device,
            viewer=self.viewer,
            use_cuda_graph=False,
        )

    def close(self) -> None:
        self.evaluator.close()
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def render(
        self,
        output_path: str | Path,
        experiment_name: str,
        scenes: Sequence[Any],
        *,
        simulated_objects: Sequence[str],
        duration: float,
    ) -> dict[str, Any]:
        if not scenes:
            raise ValueError("Cannot render an empty validation rollout")
        if not np.isfinite(duration) or duration <= 0.0:
            raise ValueError("Rollout video duration must be finite and positive")
        ranked = rank_scenes_by_physics_quality(scenes)[
            : self.config.rollout_top_k
        ]
        quality_rank = {
            int(scene.candidate_id): rank
            for rank, scene in enumerate(ranked, start=1)
        }
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        page_size = self.config.rollout_page_size
        page_count = math.ceil(len(ranked) / page_size)
        pages = []
        all_candidate_ids = []
        for page_index in range(page_count):
            page_scenes = ranked[
                page_index * page_size : (page_index + 1) * page_size
            ]
            prepared = self.evaluator.prepare_batch(
                [scene.hypothesis for scene in page_scenes],
                tuple(simulated_objects),
            )
            batch = prepared.batch
            slot_scenes = [
                page_scenes[index] for index in prepared.slot_to_input
            ]
            self._label_worlds(batch, slot_scenes, quality_rank)
            self._configure_grid(len(slot_scenes))
            page_path = (
                output_path
                if page_count == 1
                else output_path.with_name(
                    f"{output_path.stem}_page_{page_index + 1:03d}_of_"
                    f"{page_count:03d}{output_path.suffix}"
                )
            )
            self._render_batch(
                batch,
                page_path,
                f"{experiment_name} page {page_index + 1}/{page_count}",
                slot_scenes,
                duration,
            )
            world_order = [
                {
                    "slot": index,
                    "quality_rank": quality_rank[int(scene.candidate_id)],
                    "candidate_id": scene.candidate_id,
                    "passed": bool(scene.physics and scene.physics.passed),
                    "quality": (
                        None if scene.physics is None else scene.physics.quality
                    ),
                }
                for index, scene in enumerate(slot_scenes)
            ]
            pages.append(
                {
                    "page": page_index + 1,
                    "video": str(page_path),
                    "world_order": world_order,
                }
            )
            all_candidate_ids.extend(
                scene.candidate_id for scene in slot_scenes
            )
        manifest_path = output_path.with_suffix(".json")
        manifest_path.write_text(
            json.dumps(
                {
                    "experiment": experiment_name,
                    "duration": duration,
                    "video_fps": self.config.video_fps,
                    "candidate_count": len(all_candidate_ids),
                    "selection": "top_finite_physics_quality",
                    "requested_top_k": self.config.rollout_top_k,
                    "pages": pages,
                    "note": (
                        "Read-only deterministic replay of the validation inputs; "
                        "settled poses are never written back to candidates."
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "manifest": str(manifest_path),
            "videos": [page["video"] for page in pages],
            "candidate_ids": all_candidate_ids,
        }

    def _configure_grid(self, world_count: int) -> None:
        spacing = 0.5
        self.viewer.set_world_offsets(wp.vec3(spacing, spacing, 0.0))
        side = math.ceil(math.sqrt(world_count))
        camera_distance = max(0.9, 0.48 * spacing * side + 0.7)
        self.viewer.set_camera(
            wp.vec3(camera_distance, -camera_distance, 0.7 * camera_distance),
            -25.0,
            135.0,
        )

    @staticmethod
    def _label_worlds(
        batch: Any,
        scenes: Sequence[Any],
        quality_rank: Mapping[int, int],
    ) -> None:
        for slot, (body_ids, scene) in enumerate(zip(batch.body_ids, scenes)):
            status = "PASS" if scene.physics and scene.physics.passed else "FAIL"
            quality = 0.0 if scene.physics is None else scene.physics.quality
            rank = quality_rank[int(scene.candidate_id)]
            for body_id in body_ids:
                object_name = batch.model.body_label[int(body_id)].rsplit("/", 1)[-1]
                batch.model.body_label[int(body_id)] = (
                    f"rank_{rank:03d}/slot_{slot:02d}/"
                    f"candidate_{scene.candidate_id:03d}/"
                    f"{status}_q_{quality:.3f}/{object_name}"
                )

    def _render_batch(
        self,
        batch: Any,
        output_path: Path,
        experiment_name: str,
        scenes: Sequence[Any],
        duration: float,
    ) -> None:
        import cv2

        dt = self.evaluator.solver_config.dt
        total_steps = max(1, math.ceil(duration / dt))
        frame_count = max(2, math.ceil(total_steps * dt * self.config.video_fps) + 1)
        capture_steps = np.rint(
            np.linspace(0, total_steps, frame_count)
        ).astype(np.int64)
        temporary_path = output_path.with_name(
            f"{output_path.stem}.tmp{output_path.suffix}"
        )
        temporary_path.unlink(missing_ok=True)
        writer = None
        completed_steps = 0
        try:
            for target_step in capture_steps:
                step_count = int(target_step) - completed_steps
                if step_count:
                    self.evaluator.simulate(batch, steps=step_count)
                    completed_steps += step_count
                self.viewer.begin_frame(completed_steps * dt)
                self.viewer.log_state(batch.state_in)
                self.viewer.end_frame()
                if not self.viewer.is_running():
                    raise RuntimeError("ViewerGL closed during pose-transfer replay")
                rgb = np.asarray(self.viewer.get_frame().numpy())[:, :, :3]
                frame = self._annotate_frame(
                    np.ascontiguousarray(rgb[:, :, ::-1]),
                    experiment_name,
                    scenes,
                    completed_steps * dt,
                )
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(temporary_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(self.config.video_fps),
                        (width, height),
                    )
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise RuntimeError(f"Could not open MP4 writer: {temporary_path}")
                writer.write(frame)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()
        if not temporary_path.is_file():
            raise RuntimeError("ViewerGL did not produce a rollout video")
        temporary_path.replace(output_path)

    @staticmethod
    def _annotate_frame(
        bgr: np.ndarray,
        experiment_name: str,
        scenes: Sequence[Any],
        time_value: float,
    ) -> np.ndarray:
        import cv2

        per_line = 4
        label_lines = math.ceil(len(scenes) / per_line)
        banner_height = 35 + 24 * label_lines
        output = np.zeros(
            (bgr.shape[0] + banner_height, bgr.shape[1], 3), dtype=np.uint8
        )
        output[:banner_height] = (28, 28, 31)
        output[banner_height:] = bgr
        cv2.putText(
            output,
            f"{experiment_name}  validation replay  t={time_value:5.2f}s",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        width_per_label = max(180, bgr.shape[1] // per_line)
        for index, scene in enumerate(scenes):
            physics = scene.physics
            passed = bool(physics and physics.passed)
            quality = 0.0 if physics is None else physics.quality
            row, column = divmod(index, per_line)
            label = (
                f"slot {index}: C{scene.candidate_id:02d} "
                f"{'PASS' if passed else 'FAIL'} q={quality:.3f}"
            )
            cv2.putText(
                output,
                label,
                (12 + column * width_per_label, 50 + row * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (75, 205, 105) if passed else (90, 100, 235),
                1,
                cv2.LINE_AA,
            )
        return output
