"""Image-only multiview reconstruction for the paper's agent baseline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh

PITCH = 0.003
RX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def _camera_points(points, camera):
    pose = np.asarray(camera["camera_to_world"])
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    uvw = camera_points @ np.asarray(camera["intrinsic"]).T
    return uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-8), camera_points[:, 2], pose[:3, 3]


def _pixels(uv, depth, size):
    width, height = size
    valid = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < width-1)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] < height-1)
    indices = np.flatnonzero(valid)
    x, y = np.rint(uv[indices]).astype(int).T
    return indices, x, y


def _scene_depth(meshes, cameras):
    """Raycast the coarse silhouette meshes to infer occluder order from images."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene(nthreads=3)
    for mesh in meshes:
        scene.add_triangles(
            o3d.core.Tensor(np.asarray(mesh.vertices), dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(np.asarray(mesh.faces), dtype=o3d.core.Dtype.UInt32),
        )
    frames = []
    for camera in cameras:
        w, h = camera["size"]
        pose = np.asarray(camera["camera_to_world"])
        k = np.asarray(camera["intrinsic"])
        yy, xx = np.indices((h, w), dtype=np.float32)
        rays = np.stack(((xx-k[0, 2])/k[0, 0], (yy-k[1, 2])/k[1, 1], np.ones_like(xx)), axis=-1)
        directions = rays @ pose[:3, :3].T
        origins = np.broadcast_to(pose[:3, 3], directions.shape)
        bundle = np.concatenate((origins, directions), axis=-1).astype(np.float32)
        hits = scene.cast_rays(o3d.core.Tensor(bundle), nthreads=3)
        frames.append((hits["t_hit"].numpy(), hits["geometry_ids"].numpy()))
    return frames


def _voxel_surface(occupied, lower, spacing):
    from skimage.measure import marching_cubes

    volume = np.pad(occupied, 1)
    labels, _ = ndimage.label(volume)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    volume = ndimage.binary_fill_holes(labels == counts.argmax())
    vertices, faces, _, _ = marching_cubes(
        ndimage.gaussian_filter(volume.astype(np.float32), .7),
        level=.42, spacing=(spacing,) * 3, allow_degenerate=False,
    )
    mesh = trimesh.Trimesh(vertices=vertices + lower - spacing, faces=faces)
    mesh.fix_normals()
    if len(mesh.faces) > 4000:
        mesh = mesh.simplify_quadric_decimation(face_count=4000)
        mesh.fix_normals()
    return mesh


def _coarse_hull(index, cameras, masks):
    # Triangulate the centers of the segmented observations to bound the voxel search.
    eyes, rays, angular_sizes = [], [], []
    for camera, view in zip(cameras, masks, strict=True):
        y, x = np.nonzero(view[index])
        if not len(x):
            continue
        k = np.asarray(camera["intrinsic"])
        pose = np.asarray(camera["camera_to_world"])
        ray = pose[:3, :3] @ np.linalg.solve(k, [np.median(x), np.median(y), 1])
        eyes.append(pose[:3, 3])
        rays.append(ray / np.linalg.norm(ray))
        angular_sizes.append(max(np.ptp(x)/k[0, 0], np.ptp(y)/k[1, 1]))
    if len(rays) < 2:
        raise ValueError(f"Instance {index} needs two visible masks to triangulate")
    rays, eyes = np.asarray(rays), np.asarray(eyes)
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    center = np.linalg.lstsq(normal.reshape(-1, 3), (normal @ eyes[..., None]).ravel(), rcond=None)[0]
    diameter = max(np.asarray(angular_sizes) * np.linalg.norm(eyes - center, axis=1))
    radius = max(.035, .85 * diameter)
    lower = center - radius
    pitch = max(.005, (2 * radius) / 132)
    axis = np.arange(-radius, radius + pitch, pitch)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    points = grid.reshape(-1, 3) + center
    target_votes = np.zeros(len(points), dtype=np.uint8)
    background_votes = np.zeros_like(target_votes)
    for camera, view in zip(cameras, masks, strict=True):
        uv, z, _ = _camera_points(points, camera)
        ids, x, y = _pixels(uv, z, camera["size"])
        target_votes[ids] += ndimage.binary_dilation(view[index], iterations=3)[y, x]
        background_votes[ids] += ~ndimage.binary_dilation(view.any(axis=0), iterations=3)[y, x]
    for needed, tolerated in ((min(3, len(rays)), 0), (2, 0), (2, 1), (1, 1)):
        occupied = (target_votes >= needed) & (background_votes <= tolerated)
        if occupied.sum() >= 45:
            return _voxel_surface(occupied.reshape(grid.shape[:3]), lower, pitch)
    raise ValueError(f"Instance {index} has no consistent multiview silhouette")


def _carve(index, coarse, cameras, masks, occlusion):
    lower, upper = coarse.bounds + np.array([[-.015]*3, [.015]*3])
    axes = [np.arange(lo, hi, PITCH) for lo, hi in zip(lower, upper, strict=True)]
    dims = tuple(len(axis) for axis in axes)
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    votes = np.zeros(len(points), dtype=np.uint8)
    contradicted = votes.copy()
    background = votes.copy()
    visible_views = sum(view[index].any() for view in masks)
    for camera, view, (occluder_depth, owner) in zip(cameras, masks, occlusion, strict=True):
        uv, z, _ = _camera_points(points, camera)
        ids, x, y = _pixels(uv, z, camera["size"])
        target = ndimage.binary_dilation(view[index], iterations=2)[y, x]
        foreground = ndimage.binary_dilation(view.any(axis=0), iterations=2)[y, x]
        other = owner[y, x]
        observed_owner = np.zeros(len(ids), dtype=bool)
        hit = other < len(view)
        observed_owner[hit] = view[other[hit], y[hit], x[hit]]
        behind = observed_owner & (other != index) & (z[ids] >= occluder_depth[y, x] - .004)
        votes[ids] += target
        background[ids] += ~foreground
        contradicted[ids] += (~target & foreground & ~behind)
    valid = background == 0
    for minimum, tolerance in ((min(2, visible_views), 0), (min(2, visible_views), 1), (1, 1)):
        indices = valid & (votes >= minimum) & (contradicted <= tolerance)
        if indices.sum() >= 35:
            break
    else:
        raise ValueError("Too few voxels remain after silhouette refinement")
    return _voxel_surface(indices.reshape(dims), lower, PITCH)


def _texture_mesh(mesh, index, cameras, masks, rgbs, output):
    """Project calibrated RGB onto visible faces, extending colors at mask edges."""
    colors = np.concatenate([rgb[mask[index]][::12] for rgb, mask in zip(rgbs, masks, strict=True)])
    median = np.median(colors, axis=0).astype(np.uint8)
    tiles, region = [], {}
    for i, (image, mask) in enumerate(zip(rgbs, masks, strict=True)):
        yy, xx = np.where(mask[index])
        if not len(yy):
            continue
        x0, x1 = max(0, int(xx.min())-10), min(image.shape[1], int(xx.max())+11)
        y0, y1 = max(0, int(yy.min())-10), min(image.shape[0], int(yy.max())+11)
        tile = image[y0:y1, x0:x1].copy()
        cut = mask[index][y0:y1, x0:x1]
        indices = ndimage.distance_transform_edt(~cut, return_distances=False, return_indices=True)
        tile[~cut] = tile[tuple(indices[:, ~cut])]
        region[i] = (x0, y0, tile.shape[1], tile.shape[0])
        tiles.append((i, tile))

    width = max(tile.shape[1] for _, tile in tiles)
    height = 8 + sum(tile.shape[0] for _, tile in tiles)
    atlas = np.broadcast_to(median, (height, width, 3)).copy()
    offsets = {}
    top = 8
    for i, tile in tiles:
        offsets[i] = top
        h,w = tile.shape[:2]
        atlas[top:top+h, :w] = tile
        top += h
    Image.fromarray(atlas).save(output / "texture.png")
    scores = np.full((len(cameras), len(mesh.faces)), -np.inf)
    face_uvs = {}
    for i, camera in enumerate(cameras):
        if i not in offsets:
            continue
        uv, z, eye = _camera_points(mesh.triangles_center, camera)
        valid, x, y = _pixels(uv, z, camera["size"])
        selected = masks[i][index, y, x]
        valid, x, y = valid[selected], x[selected], y[selected]
        direction = eye - mesh.triangles_center[valid]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        facing = np.einsum("ij,ij->i", direction, mesh.face_normals[valid])
        distance = ndimage.distance_transform_edt(masks[i][index])
        scores[i, valid] = np.where(facing > .05, facing + .025*np.minimum(8, distance[y, x]), -np.inf)
        face_uvs[i] = _camera_points(mesh.vertices, camera)[0]

    fallback_uv = [.5/width, 1-3.5/height]
    uv = np.broadcast_to(fallback_uv, (len(mesh.faces), 3, 2)).copy()
    choice = scores.argmax(axis=0)
    for i, vertices in face_uvs.items():
        chosen = (choice == i) & np.isfinite(scores[i])
        if not chosen.any():
            continue
        x0, y0, tile_w, tile_h = region[i]
        px = vertices[mesh.faces[chosen]] - [x0, y0]
        px = np.clip(px, [0, 0], [tile_w-1, tile_h-1])
        uv[chosen, :, 0] = (px[:, :, 0]+.5)/width
        uv[chosen, :, 1] = 1-(px[:, :, 1]+offsets[i]+.5)/height
    return uv


def reconstruct(names, old, cameras, rgb, masks, output):
    """Refine the coarse silhouette reconstruction and write per-instance textured OBJs."""
    output.mkdir(parents=True, exist_ok=True)
    cached = output / "reconstruction.json"
    if cached.is_file():
        return json.loads(cached.read_text())
    prior = []
    for name in names:
        if old is None:
            mesh = _coarse_hull(len(prior), cameras, masks)
        else:
            spec = old[name]
            mesh = trimesh.load(spec["mesh"], force="mesh", process=False)
            mesh.vertices = mesh.vertices @ RX.T + np.asarray(spec["pose"])[:3, 3]
        prior.append(mesh)
    occlusion = _scene_depth(prior, cameras)
    result = {}
    for index, (name, coarse) in enumerate(zip(names, prior, strict=True)):
        try:
            mesh = _carve(index, coarse, cameras, masks, occlusion)
        except ValueError as exc:
            print(f"[agent reconstruction] {name}: using coarse hull ({exc})", flush=True)
            mesh = coarse
        directory = output / name
        directory.mkdir(exist_ok=True)
        uv = _texture_mesh(mesh, index, cameras, masks, rgb, directory)
        center = mesh.bounds.mean(axis=0)
        local = (mesh.vertices - center) @ RX
        mesh_file = directory / "result.obj"
        with mesh_file.open("w") as obj_file:
            obj_file.write("mtllib texture.mtl\no object\nusemtl observed_rgb\n")
            np.savetxt(obj_file, local, fmt="v %.7f %.7f %.7f")
            np.savetxt(obj_file, uv.reshape(-1, 2), fmt="vt %.7f %.7f")
            for i, face in enumerate(mesh.faces):
                obj_file.write("f " + " ".join(f"{v+1}/{3*i+j+1}" for j,v in enumerate(face)) + "\n")
        (directory / "texture.mtl").write_text("newmtl observed_rgb\nKd 1 1 1\nmap_Kd texture.png\n")
        pose = np.eye(4)
        pose[:3, 3] = center
        result[name] = dict(name=name, mesh=str(mesh_file), scale=[1.,1.,1.],
                            pose=pose.tolist(), geometry_key=f"refined_visual_hull:{name}")
        print(f"[agent reconstruction] {name}: {len(mesh.faces)} textured faces", flush=True)
    cached.write_text(json.dumps(result, indent=2) + "\n")
    return result
