"""Compare reconstructed, watertight-SDF, and CoACD cup collision proxies.

This is a standalone diagnostic.  It does not modify the QD sampler or its
configuration.  All proxy modes reuse the reconstructed meshes' body mass,
center of mass, and inertia so that only collision geometry changes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import newton
import coacd
import numpy as np
import open3d as o3d
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

REPOSITORY = Path(__file__).resolve().parents[2]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from sim_newton_world.PhysicsDR.core import (  # noqa: E402
    OBJECT_COLORS,
    OBJECT_NAMES,
    PLANE,
    MeshCatalog,
    MeshConfig,
    ShapeConfig,
    SolverConfig,
    wp_transform,
)
from sim_newton_world.src.config import load_config  # noqa: E402


CUP_NAMES = ("manipulated_cup", "static_cup")
CASE_NAMES = (
    "nominal",
    "cups_exact_overlap",
    "manipulated_at_tree_center",
)


@dataclass(frozen=True)
class BodyProperties:
    mass: float
    com: np.ndarray
    inertia: np.ndarray


@dataclass(frozen=True)
class ProxySet:
    mode: str
    mesh_proxies: Mapping[str, newton.Mesh]
    convex_proxies: Mapping[str, tuple[newton.Mesh, ...]]


@dataclass
class SimulationBatch:
    model: newton.Model
    solver: newton.solvers.SolverMuJoCo
    pipeline: newton.CollisionPipeline
    contacts: newton.Contacts
    state_in: newton.State
    state_out: newton.State
    control: newton.Control
    body_ids: np.ndarray
    shape_lookup: dict[int, tuple[int, str]]


def parse_args() -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("Config_InitialArchive.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repository
        / "outputs/collision_proxy_diagnostic/ExtractCupOnRack_20261104",
    )
    parser.add_argument("--poisson-points", type=int, default=60_000)
    parser.add_argument("--poisson-depth", type=int, default=8)
    parser.add_argument("--watertight-faces", type=int, default=40_000)
    parser.add_argument("--coacd-threshold", type=float, default=0.03)
    parser.add_argument("--coacd-resolution", type=int, default=100)
    parser.add_argument("--coacd-max-hulls", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild-proxies", action="store_true")
    return parser.parse_args()


def mesh_statistics(mesh: trimesh.Trimesh) -> dict[str, Any]:
    edges = np.sort(np.asarray(mesh.edges), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "volume": float(mesh.volume),
        "bounds": np.asarray(mesh.bounds, dtype=np.float64).tolist(),
    }


def reconstruct_watertight(
    source: trimesh.Trimesh,
    *,
    point_count: int,
    depth: int,
    target_faces: int,
    seed: int,
) -> trimesh.Trimesh:
    points, face_ids = trimesh.sample.sample_surface(source, point_count, seed=seed)
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.normals = o3d.utility.Vector3dVector(
        np.asarray(source.face_normals)[face_ids]
    )
    reconstructed, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        point_cloud,
        depth=depth,
        scale=1.05,
        linear_fit=False,
        n_threads=-1,
    )
    combined = trimesh.Trimesh(
        vertices=np.asarray(reconstructed.vertices),
        faces=np.asarray(reconstructed.triangles),
        process=True,
    )
    components = combined.split(only_watertight=False)
    if not components:
        raise RuntimeError("Poisson reconstruction returned no connected component")
    # The dominant component contains more than 99% of the cup surface.  Tiny
    # closed Poisson bubbles are removed before decimation.
    dominant = max(components, key=lambda component: component.area)
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(dominant.vertices)),
        o3d.utility.Vector3iVector(np.asarray(dominant.faces)),
    )
    if len(dominant.faces) > target_faces:
        legacy = legacy.simplify_quadric_decimation(
            target_number_of_triangles=target_faces,
            boundary_weight=1.0,
        )
    output = trimesh.Trimesh(
        vertices=np.asarray(legacy.vertices),
        faces=np.asarray(legacy.triangles),
        process=True,
    )
    if not output.is_watertight:
        raise RuntimeError("Poisson cup proxy is not watertight after decimation")
    return output


def load_or_build_watertight(
    source: trimesh.Trimesh,
    path: Path,
    *,
    point_count: int,
    depth: int,
    target_faces: int,
    seed: int,
    rebuild: bool,
) -> trimesh.Trimesh:
    if path.is_file() and not rebuild:
        loaded = trimesh.load(path, force="mesh", process=True)
        if not isinstance(loaded, trimesh.Trimesh):
            raise TypeError(f"Expected a mesh at {path}")
        return loaded
    output = reconstruct_watertight(
        source,
        point_count=point_count,
        depth=depth,
        target_faces=target_faces,
        seed=seed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    output.export(path)
    return output


def run_coacd(
    source: trimesh.Trimesh,
    *,
    threshold: float,
    resolution: int,
    max_hulls: int,
    seed: int,
) -> tuple[trimesh.Trimesh, ...]:
    result = coacd.run_coacd(
        coacd.Mesh(
            np.asarray(source.vertices, dtype=np.float64),
            np.asarray(source.faces, dtype=np.int32),
        ),
        threshold=threshold,
        preprocess_resolution=resolution,
        max_convex_hull=max_hulls,
        seed=seed,
    )
    return tuple(
        trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
        for vertices, faces in result
    )


def export_parts(parts: Sequence[trimesh.Trimesh], path: Path) -> None:
    scene = trimesh.Scene()
    rng = np.random.default_rng(0)
    for index, part in enumerate(parts):
        part = part.copy()
        part.visual.face_colors = np.append(rng.integers(32, 224, 3), 255)
        scene.add_geometry(part, geom_name=f"part_{index:03d}")
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(path)


def load_parts(path: Path) -> tuple[trimesh.Trimesh, ...]:
    scene = trimesh.load(path, force="scene", process=True)
    return tuple(
        geometry.copy()
        for geometry in scene.geometry.values()
        if isinstance(geometry, trimesh.Trimesh)
    )


def load_or_build_coacd(
    source: trimesh.Trimesh,
    path: Path,
    *,
    threshold: float,
    resolution: int,
    max_hulls: int,
    seed: int,
    rebuild: bool,
) -> tuple[trimesh.Trimesh, ...]:
    if path.is_file() and not rebuild:
        return load_parts(path)
    parts = run_coacd(
        source,
        threshold=threshold,
        resolution=resolution,
        max_hulls=max_hulls,
        seed=seed,
    )
    export_parts(parts, path)
    return parts


def newton_sdf_mesh(
    mesh: trimesh.Trimesh,
    *,
    pivot: np.ndarray,
    name: str,
    mesh_config: MeshConfig,
    device: wp.context.Device,
    cache_dir: Path,
) -> newton.Mesh:
    local_vertices = np.asarray(mesh.vertices, dtype=np.float32) - pivot
    proxy = newton.Mesh(
        vertices=local_vertices,
        indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
        normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
        compute_inertia=False,
        is_solid=True,
        color=OBJECT_COLORS[name],
    )
    proxy.build_sdf(
        device=device,
        max_resolution=mesh_config.sdf_max_resolution,
        narrow_band_range=mesh_config.sdf_narrow_band_range,
        margin=mesh_config.sdf_margin,
        texture_format=mesh_config.sdf_texture_format,
        cache_dir=cache_dir,
    )
    return proxy


def newton_convex_parts(
    parts: Sequence[trimesh.Trimesh], *, pivot: np.ndarray, name: str
) -> tuple[newton.Mesh, ...]:
    output = []
    for part in parts:
        local_vertices = np.asarray(part.vertices, dtype=np.float32) - pivot
        output.append(
            newton.Mesh(
                vertices=local_vertices,
                indices=np.asarray(part.faces, dtype=np.int32).reshape(-1),
                compute_inertia=False,
                is_solid=True,
                maxhullvert=64,
                color=OBJECT_COLORS[name],
            )
        )
    return tuple(output)


def make_hypotheses(
    nominal: Mapping[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], ...]:
    hypotheses = []
    base = {name: pose.copy() for name, pose in nominal.items()}
    hypotheses.append(base)

    overlap = {name: pose.copy() for name, pose in nominal.items()}
    overlap["manipulated_cup"] = overlap["static_cup"].copy()
    hypotheses.append(overlap)

    inside_tree = {name: pose.copy() for name, pose in nominal.items()}
    inside_tree["manipulated_cup"] = inside_tree["mug_tree"].copy()
    hypotheses.append(inside_tree)
    return tuple(hypotheses)


def body_properties(
    assets: Mapping[str, Any], density: float
) -> dict[str, BodyProperties]:
    return {
        name: BodyProperties(
            mass=float(asset.mesh.mass) * density,
            com=np.asarray(asset.mesh.com, dtype=np.float64),
            inertia=np.asarray(asset.mesh.inertia, dtype=np.float64) * density,
        )
        for name, asset in assets.items()
    }


def collision_cfg(
    shape: ShapeConfig, friction: float
) -> newton.ModelBuilder.ShapeConfig:
    return newton.ModelBuilder.ShapeConfig(
        density=0.0,
        mu=friction,
        restitution=shape.restitution,
        margin=shape.margin,
        gap=shape.gap,
        mu_torsional=shape.mu_torsional,
        mu_rolling=shape.mu_rolling,
        is_visible=True,
    )


def build_batch(
    proxies: ProxySet,
    hypotheses: Sequence[Mapping[str, np.ndarray]],
    properties: Mapping[str, BodyProperties],
    shape: ShapeConfig,
    solver_config: SolverConfig,
    *,
    device: wp.context.Device,
) -> SimulationBatch:
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.gravity = wp.vec3(*solver_config.gravity)
    body_ids = np.empty((len(hypotheses), len(OBJECT_NAMES)), dtype=np.int32)
    shape_lookup: dict[int, tuple[int, str]] = {}

    for world_id, hypothesis in enumerate(hypotheses):
        builder.begin_world()
        for object_id, name in enumerate(OBJECT_NAMES):
            body_id = builder.add_body(
                xform=wp_transform(hypothesis[name]),
                label=f"world_{world_id}/{name}",
            )
            cfg = collision_cfg(shape, friction=0.6)
            convex_parts = proxies.convex_proxies.get(name, ())
            if convex_parts:
                for part_id, part in enumerate(convex_parts):
                    shape_id = builder.add_shape_convex_hull(
                        body_id,
                        mesh=part,
                        cfg=cfg,
                        label=f"world_{world_id}/{name}/part_{part_id:03d}",
                    )
                    shape_lookup[shape_id] = (world_id, name)
            else:
                shape_id = builder.add_shape_mesh(
                    body_id,
                    mesh=proxies.mesh_proxies[name],
                    cfg=cfg,
                    label=f"world_{world_id}/{name}",
                )
                shape_lookup[shape_id] = (world_id, name)

            body = properties[name]
            builder.body_mass[body_id] = body.mass
            builder.body_com[body_id] = wp.vec3(*body.com)
            builder.body_inertia[body_id] = wp.mat33(body.inertia)
            body_ids[world_id, object_id] = body_id

        ground_id = builder.add_ground_plane(
            height=0.0,
            cfg=collision_cfg(shape, friction=shape.ground_friction),
            label=f"world_{world_id}/ground",
        )
        shape_lookup[ground_id] = (world_id, PLANE)
        builder.end_world()

    model = builder.finalize(device=device)
    model.rigid_contact_max = solver_config.rigid_contact_max_per_world * len(
        hypotheses
    )
    resolutions = model._shape_voxel_resolution.numpy()
    for shape_id, (_, name) in shape_lookup.items():
        if name != PLANE:
            resolutions[shape_id] = shape.contact_voxel_resolution
    model._shape_voxel_resolution = wp.array(resolutions, dtype=wp.vec3i, device=device)

    solver = newton.solvers.SolverMuJoCo(
        model,
        solver="newton",
        integrator="implicitfast",
        iterations=solver_config.iterations,
        ls_iterations=solver_config.line_search_iterations,
        nconmax=solver_config.nconmax,
        njmax=solver_config.njmax,
        cone="elliptic",
        impratio=solver_config.impratio,
        use_mujoco_contacts=False,
    )
    pipeline = newton.CollisionPipeline(
        model,
        rigid_contact_max=model.rigid_contact_max,
        max_triangle_pairs=(
            solver_config.collision_max_triangle_pairs_per_world * len(hypotheses)
        ),
    )
    return SimulationBatch(
        model=model,
        solver=solver,
        pipeline=pipeline,
        contacts=pipeline.contacts(),
        state_in=model.state(),
        state_out=model.state(),
        control=model.control(),
        body_ids=body_ids,
        shape_lookup=shape_lookup,
    )


def contact_snapshot(
    batch: SimulationBatch, distances: wp.array
) -> tuple[int, dict[int, dict[str, dict[str, Any]]]]:
    batch.pipeline.collide(batch.state_in, batch.contacts)
    newton.eval_rigid_contact_kinematics(
        batch.model, batch.state_in, batch.contacts, out_distance=distances
    )
    raw_count = int(batch.contacts.rigid_contact_count.numpy()[0])
    count = min(raw_count, batch.model.rigid_contact_max)
    distance_values = distances.numpy()[:count]
    shape0 = batch.contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = batch.contacts.rigid_contact_shape1.numpy()[:count]
    normals = batch.contacts.rigid_contact_normal.numpy()[:count]
    grouped: dict[int, dict[tuple[str, str], list[tuple[float, np.ndarray]]]] = {
        world_id: {} for world_id in range(len(batch.body_ids))
    }
    for index, distance in enumerate(distance_values):
        left = batch.shape_lookup.get(int(shape0[index]))
        right = batch.shape_lookup.get(int(shape1[index]))
        if left is None or right is None or left[0] != right[0]:
            continue
        pair = tuple(sorted((left[1], right[1])))
        normal = np.asarray(normals[index], dtype=np.float64)
        if (left[1], right[1]) != pair:
            normal = -normal
        grouped[left[0]].setdefault(pair, []).append((float(distance), normal))

    output: dict[int, dict[str, dict[str, Any]]] = {}
    for world_id, pairs in grouped.items():
        output[world_id] = {}
        for pair, rows in sorted(pairs.items()):
            pair_distances = np.asarray([row[0] for row in rows])
            pair_normals = np.asarray([row[1] for row in rows])
            penetrating = pair_distances < 0.0
            weights = np.maximum(-pair_distances, 0.0)
            weighted_normal = (
                np.average(pair_normals, axis=0, weights=weights)
                if np.any(weights > 0.0)
                else np.mean(pair_normals, axis=0)
            )
            output[world_id]["|".join(pair)] = {
                "count": int(len(rows)),
                "negative_count": int(np.count_nonzero(penetrating)),
                "min_distance": float(pair_distances.min()),
                "max_distance": float(pair_distances.max()),
                "weighted_normal_resultant": float(np.linalg.norm(weighted_normal)),
            }
    return raw_count, output


def extract_poses(batch: SimulationBatch) -> tuple[dict[str, np.ndarray], ...]:
    body_q = batch.state_in.body_q.numpy()
    output = []
    for row in batch.body_ids:
        poses = {}
        for name, body_id in zip(OBJECT_NAMES, row):
            value = body_q[body_id]
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = Rotation.from_quat(value[3:]).as_matrix()
            pose[:3, 3] = value[:3]
            poses[name] = pose
        output.append(poses)
    return tuple(output)


def rotation_change_degrees(before: np.ndarray, after: np.ndarray) -> float:
    return float(
        np.rad2deg(Rotation.from_matrix(before[:3, :3].T @ after[:3, :3]).magnitude())
    )


def relative_pose(
    poses: Mapping[str, np.ndarray], moving: str, reference: str
) -> np.ndarray:
    return np.linalg.inv(poses[reference]) @ poses[moving]


def state_metrics(
    batch: SimulationBatch,
    initial_poses: Sequence[Mapping[str, np.ndarray]],
) -> list[dict[str, Any]]:
    poses = extract_poses(batch)
    velocities = batch.state_in.body_qd.numpy()
    output = []
    for world_id, row in enumerate(batch.body_ids):
        objects = {}
        for name, body_id in zip(OBJECT_NAMES, row):
            objects[name] = {
                "linear_speed": float(np.linalg.norm(velocities[body_id, :3])),
                "angular_speed": float(np.linalg.norm(velocities[body_id, 3:])),
                "position_displacement": float(
                    np.linalg.norm(
                        poses[world_id][name][:3, 3]
                        - initial_poses[world_id][name][:3, 3]
                    )
                ),
                "rotation_displacement_deg": rotation_change_degrees(
                    initial_poses[world_id][name], poses[world_id][name]
                ),
            }
        relative = {}
        for label, moving, reference in (
            ("cup_to_cup", "manipulated_cup", "static_cup"),
            ("manipulated_to_tree", "manipulated_cup", "mug_tree"),
        ):
            before = relative_pose(initial_poses[world_id], moving, reference)
            after = relative_pose(poses[world_id], moving, reference)
            relative[label] = {
                "translation_change": float(
                    np.linalg.norm(after[:3, 3] - before[:3, 3])
                ),
                "rotation_change_deg": rotation_change_degrees(before, after),
            }
        output.append({"objects": objects, "relative": relative})
    return output


def simulate_mode(
    proxies: ProxySet,
    hypotheses: Sequence[Mapping[str, np.ndarray]],
    properties: Mapping[str, BodyProperties],
    shape: ShapeConfig,
    solver_config: SolverConfig,
    *,
    device: wp.context.Device,
) -> dict[str, Any]:
    batch = build_batch(
        proxies,
        hypotheses,
        properties,
        shape,
        solver_config,
        device=device,
    )
    distances = wp.empty(batch.model.rigid_contact_max, dtype=wp.float32, device=device)
    initial_poses = extract_poses(batch)
    initial_count, initial_contacts = contact_snapshot(batch, distances)
    max_linear = np.zeros((len(hypotheses), len(OBJECT_NAMES)))
    max_angular = np.zeros_like(max_linear)
    checkpoints: dict[str, list[dict[str, Any]]] = {
        "0.000000": state_metrics(batch, initial_poses)
    }
    steps = int(round(0.2 / solver_config.dt))
    checkpoint_steps = {1, 6, 30, 60, steps}
    start = time.perf_counter()
    for step in range(1, steps + 1):
        batch.pipeline.collide(batch.state_in, batch.contacts)
        batch.state_in.clear_forces()
        batch.solver.step(
            batch.state_in,
            batch.state_out,
            batch.control,
            batch.contacts,
            solver_config.dt,
        )
        batch.state_in, batch.state_out = batch.state_out, batch.state_in
        velocity = batch.state_in.body_qd.numpy()
        for world_id, row in enumerate(batch.body_ids):
            for object_id, body_id in enumerate(row):
                max_linear[world_id, object_id] = max(
                    max_linear[world_id, object_id],
                    float(np.linalg.norm(velocity[body_id, :3])),
                )
                max_angular[world_id, object_id] = max(
                    max_angular[world_id, object_id],
                    float(np.linalg.norm(velocity[body_id, 3:])),
                )
        if step in checkpoint_steps:
            checkpoints[f"{step * solver_config.dt:.6f}"] = state_metrics(
                batch, initial_poses
            )
    elapsed = time.perf_counter() - start
    final_count, final_contacts = contact_snapshot(batch, distances)
    final_metrics = state_metrics(batch, initial_poses)

    cases = {}
    for world_id, case_name in enumerate(CASE_NAMES):
        cases[case_name] = {
            "initial_contacts": initial_contacts[world_id],
            "final_contacts": final_contacts[world_id],
            "max_linear_speed": {
                name: float(max_linear[world_id, object_id])
                for object_id, name in enumerate(OBJECT_NAMES)
            },
            "max_angular_speed": {
                name: float(max_angular[world_id, object_id])
                for object_id, name in enumerate(OBJECT_NAMES)
            },
            "final_state": final_metrics[world_id],
            "checkpoints": {
                timestamp: values[world_id] for timestamp, values in checkpoints.items()
            },
        }
    return {
        "elapsed_seconds": elapsed,
        "initial_raw_contact_count": initial_count,
        "final_raw_contact_count": final_count,
        "rigid_contact_capacity": int(batch.model.rigid_contact_max),
        "cases": cases,
    }


def contact_depth(case: Mapping[str, Any], pair: str, phase: str) -> float | None:
    value = case[f"{phase}_contacts"].get(pair)
    return None if value is None else float(value["min_distance"])


def millimeters(value: float | None) -> str:
    return "n/a" if value is None else f"{1000.0 * value:.3f}"


def write_summary(results: Mapping[str, Any], path: Path) -> None:
    lines = [
        "# Collision proxy diagnostic",
        "",
        "All modes use the same reconstructed body mass, COM, inertia, solver,",
        "friction, poses, and 0.2 s simulation horizon.",
        "",
        "## Initial contact depth and 0.2 s relative motion",
        "",
        "| Mode | Case | Relevant pair | Initial min distance (mm) | Final min distance (mm) | Relative translation change (mm) | Max body linear speed (m/s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    relevant_pair = {
        "nominal": "manipulated_cup|mug_tree",
        "cups_exact_overlap": "manipulated_cup|static_cup",
        "manipulated_at_tree_center": "manipulated_cup|mug_tree",
    }
    relative_key = {
        "nominal": "manipulated_to_tree",
        "cups_exact_overlap": "cup_to_cup",
        "manipulated_at_tree_center": "manipulated_to_tree",
    }
    for mode, mode_result in results["modes"].items():
        for case_name, case in mode_result["cases"].items():
            pair = relevant_pair[case_name]
            relative_change = case["final_state"]["relative"][relative_key[case_name]][
                "translation_change"
            ]
            maximum_speed = max(case["max_linear_speed"].values())
            lines.append(
                f"| {mode} | {case_name} | {pair} | "
                f"{millimeters(contact_depth(case, pair, 'initial'))} | "
                f"{millimeters(contact_depth(case, pair, 'final'))} | "
                f"{1000.0 * relative_change:.3f} | {maximum_speed:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Proxy statistics",
            "",
            "```json",
            json.dumps(results["proxy_stats"], indent=2),
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    repository = Path(__file__).resolve().parents[2]
    output = args.output.expanduser().resolve()
    assets_dir = output / "proxies"
    output.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    device = wp.get_device(str(config.get("device", "cuda:0")))
    baseline_mesh_config = dict(config["meshes"])
    baseline_mesh_config["collision_representation"] = "sdf"
    mesh_config = MeshConfig.from_mapping(baseline_mesh_config, repository=repository)
    shape_config = ShapeConfig.from_mapping(config.get("shape", {}))
    solver_config = SolverConfig.from_mapping(config.get("simulation", {}))
    baseline_assets = MeshCatalog(mesh_config, device=device).load()
    properties = body_properties(baseline_assets, shape_config.density)
    nominal = {
        name: asset.nominal_pose.copy() for name, asset in baseline_assets.items()
    }
    hypotheses = make_hypotheses(nominal)

    source_meshes = {}
    for name in CUP_NAMES:
        source_meshes[name] = trimesh.load(
            baseline_assets[name].source_path,
            force="mesh",
            process=False,
        )

    proxy_stats: dict[str, Any] = {
        "reconstructed": {
            name: mesh_statistics(mesh) for name, mesh in source_meshes.items()
        },
        "watertight_sdf": {},
        "coacd_convex": {},
    }

    watertight_meshes = {}
    for index, name in enumerate(CUP_NAMES):
        start = time.perf_counter()
        mesh = load_or_build_watertight(
            source_meshes[name],
            assets_dir / f"{name}_watertight.obj",
            point_count=args.poisson_points,
            depth=args.poisson_depth,
            target_faces=args.watertight_faces,
            seed=args.seed + index,
            rebuild=args.rebuild_proxies,
        )
        watertight_meshes[name] = mesh
        proxy_stats["watertight_sdf"][name] = {
            **mesh_statistics(mesh),
            "build_seconds": time.perf_counter() - start,
        }

    coacd_parts = {}
    for index, name in enumerate(CUP_NAMES):
        start = time.perf_counter()
        parts = load_or_build_coacd(
            source_meshes[name],
            assets_dir / f"{name}_coacd.glb",
            threshold=args.coacd_threshold,
            resolution=args.coacd_resolution,
            max_hulls=args.coacd_max_hulls,
            seed=args.seed + index,
            rebuild=args.rebuild_proxies,
        )
        coacd_parts[name] = parts
        part_volume = float(sum(abs(part.volume) for part in parts))
        source_volume = float(abs(source_meshes[name].volume))
        proxy_stats["coacd_convex"][name] = {
            "parts": len(parts),
            "vertices": int(sum(len(part.vertices) for part in parts)),
            "faces": int(sum(len(part.faces) for part in parts)),
            "all_parts_watertight": bool(all(part.is_watertight for part in parts)),
            "summed_part_volume": part_volume,
            "summed_volume_ratio_vs_reconstructed": part_volume / source_volume,
            "build_seconds": time.perf_counter() - start,
        }

    cache_dir = assets_dir / "sdf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    watertight_newton = {}
    for name, mesh in watertight_meshes.items():
        watertight_newton[name] = newton_sdf_mesh(
            mesh,
            pivot=baseline_assets[name].nominal_pose[:3, 3],
            name=name,
            mesh_config=mesh_config,
            device=device,
            cache_dir=cache_dir,
        )

    reconstructed = ProxySet(
        mode="reconstructed_sdf",
        mesh_proxies={name: asset.mesh for name, asset in baseline_assets.items()},
        convex_proxies={},
    )
    watertight = ProxySet(
        mode="watertight_sdf",
        mesh_proxies={
            "mug_tree": baseline_assets["mug_tree"].mesh,
            **watertight_newton,
        },
        convex_proxies={},
    )
    coacd_proxy = ProxySet(
        mode="coacd_convex",
        mesh_proxies={"mug_tree": baseline_assets["mug_tree"].mesh},
        convex_proxies={
            name: newton_convex_parts(
                parts,
                pivot=baseline_assets[name].nominal_pose[:3, 3],
                name=name,
            )
            for name, parts in coacd_parts.items()
        },
    )

    results = {
        "parameters": {
            "duration": 0.2,
            "dt": solver_config.dt,
            "poisson_points": args.poisson_points,
            "poisson_depth": args.poisson_depth,
            "watertight_faces": args.watertight_faces,
            "coacd_threshold": args.coacd_threshold,
            "coacd_resolution": args.coacd_resolution,
            "coacd_max_hulls": args.coacd_max_hulls,
            "fixed_body_properties": {
                name: {
                    "mass": body.mass,
                    "com": body.com.tolist(),
                    "inertia": body.inertia.tolist(),
                }
                for name, body in properties.items()
            },
        },
        "proxy_stats": proxy_stats,
        "modes": {},
    }
    for proxies in (reconstructed, watertight, coacd_proxy):
        print(f"[simulate] mode={proxies.mode}", flush=True)
        results["modes"][proxies.mode] = simulate_mode(
            proxies,
            hypotheses,
            properties,
            shape_config,
            solver_config,
            device=device,
        )

    result_path = output / "results.json"
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_summary(results, output / "summary.md")
    print(f"Results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
