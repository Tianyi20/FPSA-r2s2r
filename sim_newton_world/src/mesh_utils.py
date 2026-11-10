"""Mesh, transform, and grasp helpers shared by Newton task scenes."""

from __future__ import annotations

import os
from pathlib import Path

import coacd
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

import newton


def coacd_convex_decomposition(obj_filename,threshold = 0.03, preprocess_resolution = 100):
    """
    COACD convex decomposition
    """
    output_file = os.path.splitext(obj_filename)[0] + "_coacd.obj"

    if os.path.exists(output_file):
        print(f"[COACD]: Convex decomposition mesh {output_file} exists")
        return output_file
    
    mesh = trimesh.load(obj_filename, force="mesh")
    mesh = coacd.Mesh(mesh.vertices, mesh.faces)
    #result = coacd.run_coacd(mesh, threshold= 0.02, mcts_max_depth= 5, mcts_nodes= 30, preprocess_mode= "False") # a list of convex hulls.
    result = coacd.run_coacd(
        mesh,
        threshold=threshold,
        preprocess_mode="auto",
        preprocess_resolution=preprocess_resolution,
    )

    mesh_parts = []
    for vs, fs in result:
        mesh_parts.append(trimesh.Trimesh(vs, fs))
    scene = trimesh.Scene()
    np.random.seed(0)
    for p in mesh_parts:
        p.visual.vertex_colors[:, :3] = (np.random.rand(3) * 255).astype(np.uint8)
        scene.add_geometry(p)
    scene.export(output_file)

    return output_file


def load_grasp_pose(path: str | Path) -> dict:
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    # Task IK controls the authored Panda gripper/TCP site, so consume the TCP
    # annotation when it is available. This matches utility.load_initial_grasp_pose
    # used by the original PyBullet tasks. T_mesh_hand is only a legacy fallback.
    if data.get("T_mesh_hand_tcp") is not None:
        transform = np.asarray(data["T_mesh_hand_tcp"], dtype=np.float32)
    elif data.get("T_mesh_hand") is not None:
        transform = np.asarray(data["T_mesh_hand"], dtype=np.float32)
    else:
        position = data["position_m"]
        quaternion = data["quaternion_xyzw"]
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = Rotation.from_quat(
            [quaternion[k] for k in ("x", "y", "z", "w")]
        ).as_matrix()
        transform[:3, 3] = [position[k] for k in ("x", "y", "z")]
    if transform.shape != (4, 4):
        raise ValueError(f"Invalid grasp transform in {path}: {transform.shape}")
    return {
        "T_mesh_hand": transform,
        "t": transform[:3, 3].copy(),
        "quat": Rotation.from_matrix(transform[:3, :3]).as_quat().astype(np.float32),
        "opening": float(data.get("opening_width_m", 0.04)),
        "finger_joint": float(data.get("finger_joint_m", 0.02)),
    }


def _as_trimesh(path: str | Path, *, process=False) -> trimesh.Trimesh:
    loaded = trimesh.load(Path(path).expanduser(), force="mesh", process=process)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected triangle mesh at {path}, got {type(loaded).__name__}")
    return loaded


def load_newton_mesh(
    path: str | Path,
    *,
    compute_inertia=True,
    is_solid=True,
    color=None,
    load_texture=True,
) -> newton.Mesh:
    mesh = _as_trimesh(path)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32) if len(mesh.vertex_normals) == len(mesh.vertices) else None
    uvs = None
    texture = None
    visual = getattr(mesh, "visual", None)
    if load_texture and visual is not None:
        candidate_uv = getattr(visual, "uv", None)
        if candidate_uv is not None and len(candidate_uv) == len(mesh.vertices):
            uvs = np.asarray(candidate_uv, dtype=np.float32)
        material = getattr(visual, "material", None)
        image = getattr(material, "image", None)
        if image is not None:
            texture = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return newton.Mesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
        normals=normals,
        uvs=uvs,
        compute_inertia=bool(compute_inertia),
        is_solid=bool(is_solid),
        color=color,
        texture=texture,
    )


def load_newton_mesh_with_sdf(
    path: str | Path,
    *,
    device,
    max_resolution=128,
    narrow_band_range=(-0.01, 0.01),
    margin=0.0,
    texture_format="uint16",
    cache_dir=None,
    color=None,
    load_texture=True,
) -> newton.Mesh:
    """Load the authored mesh and attach a cached Newton sparse SDF.

    The cache is content-addressed by Newton, so the original mesh can be used
    directly without a COACD sidecar or runtime convex decomposition.
    """
    mesh = load_newton_mesh(
        path,
        compute_inertia=True,
        is_solid=True,
        color=color,
        load_texture=load_texture,
    )
    if cache_dir is not None:
        cache_dir = Path(cache_dir).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
    mesh.build_sdf(
        device=device,
        max_resolution=int(max_resolution),
        narrow_band_range=tuple(map(float, narrow_band_range)),
        margin=float(margin),
        texture_format=str(texture_format),
        cache_dir=cache_dir,
    )
    return mesh


def matrix_to_transform(matrix: np.ndarray):
    import warp as wp

    matrix = np.asarray(matrix, dtype=np.float32)
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return wp.transform(wp.vec3(*matrix[:3, 3]), wp.quat(*quat))
