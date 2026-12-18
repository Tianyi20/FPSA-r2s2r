"""Mesh, transform, and grasp helpers shared by Newton task scenes."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

# Import Newton first: loading COACD before Warp/Newton crashes this runtime.
import newton
import coacd
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation


def coacd_convex_decomposition(
    obj_filename, threshold=0.03, preprocess_resolution=100
):
    """Create and cache a COACD convex decomposition next to an OBJ mesh."""
    output_file = os.path.splitext(obj_filename)[0] + "_coacd.obj"
    if os.path.exists(output_file):
        print(f"[COACD]: Convex decomposition mesh {output_file} exists")
        return output_file

    source = trimesh.load(obj_filename, force="mesh", process=False)
    # OBJ uses independent position/UV indices. Trimesh expands UV seams into
    # duplicate render vertices; COACD must receive the welded position
    # topology, otherwise a single closed surface looks disconnected.
    source.merge_vertices(merge_tex=True, merge_norm=True)
    result = coacd.run_coacd(
        coacd.Mesh(source.vertices, source.faces),
        threshold=threshold,
        preprocess_resolution=preprocess_resolution,
    )

    scene = trimesh.Scene()
    np.random.seed(0)
    for vertices, faces in result:
        part = trimesh.Trimesh(vertices, faces)
        part.visual.vertex_colors[:, :3] = (
            np.random.rand(3) * 255
        ).astype(np.uint8)
        scene.add_geometry(part)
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
        "pregrasp_opening": float(
            data.get("pregrasp_opening_width_m", data.get("opening_width_m", 0.04))
        ),
        "finger_joint": float(data.get("finger_joint_m", 0.02)),
    }


def _as_trimesh(path: str | Path, *, process=False) -> trimesh.Trimesh:
    loaded = trimesh.load(Path(path).expanduser(), force="mesh", process=process)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected triangle mesh at {path}, got {type(loaded).__name__}")
    return loaded


def _full_texture_hash(texture: np.ndarray) -> int:
    """Hash complete texture data to prevent Newton's sampled-hash collisions."""
    digest = hashlib.blake2b(digest_size=8)
    digest.update(np.asarray(texture.shape, dtype=np.int64).tobytes())
    digest.update(texture.dtype.str.encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(texture)))
    return int.from_bytes(digest.digest(), "big")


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
    newton_mesh = newton.Mesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
        normals=normals,
        uvs=uvs,
        compute_inertia=bool(compute_inertia),
        is_solid=bool(is_solid),
        color=color,
        texture=texture,
    )
    if texture is not None:
        # Newton hashes only sparse samples of in-memory textures.  Large
        # textures with similar empty borders can therefore collide and share
        # the wrong GPU texture (for example, a white mug reusing a red mug).
        newton_mesh._texture_hash = _full_texture_hash(texture)
    return newton_mesh


def load_coacd_convex_meshes(
    path: str | Path,
    *,
    threshold=0.03,
    preprocess_resolution=100,
) -> tuple[newton.Mesh, ...]:
    """Load one Newton convex-hull mesh per cached COACD part."""
    proxy_path = coacd_convex_decomposition(
        str(Path(path).expanduser()),
        threshold=float(threshold),
        preprocess_resolution=int(preprocess_resolution),
    )
    scene = trimesh.load(proxy_path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        raise TypeError(f"Expected a scene of COACD parts at {proxy_path}")

    meshes = []
    for node_name in sorted(scene.graph.nodes_geometry):
        transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name].copy()
        geometry.apply_transform(transform)
        for part in geometry.split(only_watertight=False):
            if len(part.vertices) < 4 or len(part.faces) < 4:
                continue
            meshes.append(
                newton.Mesh(
                    vertices=np.asarray(part.vertices, dtype=np.float32),
                    indices=np.asarray(part.faces, dtype=np.int32).reshape(-1),
                    compute_inertia=False,
                    is_solid=True,
                )
            )
    if not meshes:
        raise ValueError(f"COACD produced no valid convex parts at {proxy_path}")
    return tuple(meshes)


def matrix_to_transform(matrix: np.ndarray):
    import warp as wp

    matrix = np.asarray(matrix, dtype=np.float32)
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return wp.transform(wp.vec3(*matrix[:3, 3]), wp.quat(*quat))


def load_textured_mesh_assets(path, names):
    asset = trimesh.load(path, force="scene", process=False)
    meshes = {}
    texture_hashes = {}
    for name in names:
        transform, geometry_name = asset.graph[name]
        mesh = asset.geometry[geometry_name]
        image = mesh.visual.material.baseColorTexture
        image_id = id(image)
        if image_id not in texture_hashes:
            texture = np.asarray(image.convert("RGB"), dtype=np.uint8)
            texture_hashes[image_id] = (texture, _full_texture_hash(texture))
        texture, texture_hash = texture_hashes[image_id]
        visual = newton.Mesh(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32).ravel(),
            normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
            uvs=np.asarray(mesh.visual.uv, dtype=np.float32),
            texture=texture,
            compute_inertia=False,
        )
        visual._texture_hash = texture_hash
        meshes[name] = (visual, transform)
    return meshes
