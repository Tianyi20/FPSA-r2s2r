"""Export calibrated YCB-Video RGB-D views in WorldSampler's MV format."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
# Allow the capture script to be run from any working directory.
sys.path.insert(0, str(HERE.parents[1]))
from source_worlds.WorldSampler.utility import (
    build_scene_level_points,
    convert_save_glb,
    convert_save_ply,
    depth_to_pointmap,
    downsample_points,
    pointmap_to_sam3d_format,
)

MM_TO_M = 0.001
CLOUD_VOXEL_M = 0.005
CLOUD_MAX_DISTANCE_M = 1.5


@dataclass
class View:
    frame_id: int
    image_path: Path
    rgb: np.ndarray
    depth: np.ndarray
    depth_scale_mm: float
    masks: np.ndarray
    intrinsic: np.ndarray
    bop_from_camera: np.ndarray
    bop_from_models: np.ndarray


def read_json(path: Path):
    return json.loads(path.read_text())


def bop_transform(rotation, translation):
    """Build a rigid transform using the BOP row order and metric translations."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_matrix(
        np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    ).as_matrix()
    transform[:3, 3] = np.asarray(translation, dtype=np.float64) * MM_TO_M
    return transform


def read_view(scene: Path, frame_id: int, camera: dict, gt: list[dict]) -> View:
    stem = f"{frame_id:06d}"
    image_path = scene / "rgb" / f"{stem}.png"
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    with Image.open(scene / "depth" / f"{stem}.png") as image:
        raw_depth = np.asarray(image)
    if raw_depth.shape != rgb.shape[:2]:
        raise ValueError(f"Frame {stem} has inconsistent RGB/depth dimensions")
    depth = raw_depth.astype(np.float32) * np.float32(camera["depth_scale"] * MM_TO_M)
    depth[raw_depth == 0] = np.nan

    masks = []
    for gt_index in range(len(gt)):
        with Image.open(scene / "mask_visib" / f"{stem}_{gt_index:06d}.png") as image:
            mask = np.asarray(image.convert("L")) > 0
        if mask.shape != depth.shape:
            raise ValueError(f"Frame {stem}, instance {gt_index} has inconsistent mask dimensions")
        if np.any(mask) and not np.any(mask & np.isfinite(depth)):
            raise ValueError(f"Frame {stem}, instance {gt_index} has no measured foreground depth")
        masks.append(mask)

    camera_from_bop = bop_transform(camera["cam_R_w2c"], camera["cam_t_w2c"])
    bop_from_camera = np.linalg.inv(camera_from_bop)
    bop_from_models = np.stack([
        bop_from_camera @ bop_transform(item["cam_R_m2c"], item["cam_t_m2c"])
        for item in gt
    ])
    return View(
        frame_id, image_path, rgb, depth, float(camera["depth_scale"]),
        np.stack(masks), np.asarray(camera["cam_K"], dtype=np.float32).reshape(3, 3),
        bop_from_camera, bop_from_models,
    )


def reference_from_bop(view: View, reference: View) -> np.ndarray:
    """Align the shared static arrangement with one rigid transform for the view."""
    source, target = view.bop_from_models, reference.bop_from_models
    relative_rotations = target[:, :3, :3] @ source[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(relative_rotations).mean().as_matrix()
    translations = target[:, :3, 3] - source[:, :3, 3] @ rotation.T
    translation = np.median(translations, axis=0)
    if np.linalg.norm(translations - translation, axis=1).max() > 0.01:
        raise ValueError(f"Frame {view.frame_id} disagrees with the static arrangement")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def table_from_reference(views, pointmaps, reference_from_cameras, center):
    """Fit a tabletop from measured background depth near the object cluster."""
    samples = []
    rng = np.random.default_rng(0)
    kernel = np.ones((17, 17), dtype=np.uint8)
    for view, pointmap, camera in zip(views, pointmaps, reference_from_cameras, strict=True):
        foreground = view.masks.any(axis=0).astype(np.uint8)
        background = cv2.dilate(foreground, kernel) == 0
        points = pointmap[background & np.isfinite(view.depth)]
        points = points @ camera[:3, :3].T + camera[:3, 3]
        # BOP YCB-V world is approximately Z-up with the tabletop near Z=0.
        near_scene = (np.abs(points[:, :2] - center[:2]) < 0.28).all(axis=1)
        candidates = points[near_scene & (np.abs(points[:, 2]) < 0.045)]
        chosen = rng.choice(len(candidates), size=min(1200, len(candidates)), replace=False)
        samples.append(candidates[chosen])
    points = np.concatenate(samples)
    if len(points) < 300:
        raise ValueError("Too few measured background points to fit the tabletop")

    triples = points[rng.integers(len(points), size=(320, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    useful = (lengths > 1.0e-5) & (np.abs(normals[:, 2]) > 0.97 * lengths)
    normals = normals[useful] / lengths[useful, None]
    if len(normals) == 0:
        raise ValueError("No near-horizontal tabletop candidate")
    offsets = np.einsum("ij,ij->i", normals, triples[useful, 0])
    inliers = np.abs(points @ normals.T - offsets) < 0.004
    best = inliers[:, inliers.sum(axis=0).argmax()]
    if best.sum() < 0.45 * len(points):
        raise ValueError("No tabletop plane is supported by the measured depth")

    plane_center = points[best].mean(axis=0)
    _, _, basis = np.linalg.svd(points[best] - plane_center, full_matrices=False)
    up = basis[-1] * np.sign(basis[-1, 2])
    east = np.array([1.0, 0.0, 0.0]) - up[0] * up
    east /= np.linalg.norm(east)
    origin = center.copy()
    origin[2] = (plane_center @ up - origin[:2] @ up[:2]) / up[2]

    table_from_ref = np.eye(4)
    table_from_ref[:3, :3] = [east, np.cross(up, east), up]
    table_from_ref[:3, 3] = -table_from_ref[:3, :3] @ origin
    residual = (points[best] - plane_center) @ up
    stats = {
        "candidate_points": len(points),
        "inlier_points": int(best.sum()),
        "plane_rmse_m": float(np.sqrt(np.mean(residual ** 2))),
    }
    return table_from_ref, stats


def write_images_and_masks(output: Path, views: list[View], names: list[str]):
    (output / "images").mkdir()
    for name in names:
        (output / name).mkdir()
    image_files, mask_files = [], []
    for number, view in enumerate(views, start=1):
        image_file = f"images/{number}.png"
        shutil.copyfile(view.image_path, output / image_file)
        image_files.append(image_file)
        manifest = {}
        for name, mask in zip(names, view.masks, strict=True):
            mask_file = f"{name}/{number}.png"
            alpha = np.uint8(mask) * 255
            rgba = np.broadcast_to(alpha[..., None], (*alpha.shape, 4))
            Image.fromarray(rgba).save(output / mask_file)
            manifest[name] = mask_file
        mask_files.append(json.dumps(manifest))
    return image_files, mask_files


def capture_scene(dataset: Path, output: Path, split: str, scene_id: int,
                  frame_ids: list[int], object_labels: dict[int, str]):
    scene = dataset / split / f"{scene_id:06d}"
    if len(frame_ids) < 2 or len(set(frame_ids)) != len(frame_ids):
        raise ValueError(f"{scene}: expected at least two distinct frame IDs")
    if split == "test":
        targets = read_json(dataset / "test_targets_bop19.json")
        bop_frames = {row["im_id"] for row in targets if row["scene_id"] == scene_id}
        if missing := set(frame_ids) - bop_frames:
            raise ValueError(f"{scene}: frames outside the BOP19 target subset: {sorted(missing)}")

    cameras, annotations = (read_json(scene / name) for name in ("scene_camera.json", "scene_gt.json"))
    object_ids = [item["obj_id"] for item in annotations[str(frame_ids[0])]]
    if not object_ids:
        raise ValueError(f"{scene}: empty ground-truth scene")
    views = []
    for frame_id in frame_ids:
        key = str(frame_id)
        gt = annotations[key]
        if [item["obj_id"] for item in gt] != object_ids:
            raise ValueError(f"{scene}, {frame_id}: inconsistent BOP instance order")
        views.append(read_view(scene, frame_id, cameras[key], gt))

    counts = Counter()
    names = []
    for object_id in object_ids:
        label = object_labels[object_id]
        counts[label] += 1
        names.append(f"{label}_{counts[label]}")
    if not np.stack([v.masks for v in views]).any(axis=(0, 2, 3)).all():
        raise ValueError(f"{scene}: at least one instance is invisible in all views")

    reference = views[0]
    center = reference.bop_from_models[:, :3, 3].mean(axis=0)
    corrections = np.stack([reference_from_bop(v, reference) for v in views])
    reference_from_cameras = corrections @ np.stack([v.bop_from_camera for v in views])
    depth = np.stack([v.depth for v in views])
    intrinsics = np.stack([v.intrinsic for v in views])
    pointmaps = np.stack([
        depth_to_pointmap(v.depth, v.intrinsic).astype(np.float32) for v in views
    ])
    table_from_ref, plane_stats = table_from_reference(
        views, pointmaps, reference_from_cameras, center
    )
    extrinsics = (table_from_ref @ reference_from_cameras).astype(np.float32)
    target = table_from_ref[:3, :3] @ center + table_from_ref[:3, 3]
    offset = extrinsics[:, :3, 3] - target
    azimuths = np.rad2deg(np.arctan2(offset[:, 1], offset[:, 0])) % 360
    elevation = np.rad2deg(np.arctan2(offset[:, 2], np.linalg.norm(offset[:, :2], axis=1)))

    image_files, mask_files = write_images_and_masks(output, views, names)
    cloud = build_scene_level_points(
        pointmaps, rgb=np.stack([v.rgb for v in views]), extrinsics=extrinsics,
        max_camera_distance=CLOUD_MAX_DISTANCE_M,
    )
    convert_save_glb(downsample_points(cloud, voxel_size=CLOUD_VOXEL_M), output / "scene.glb")
    convert_save_ply(pointmaps[0][np.isfinite(depth[0])], output / "view0_pointcloud.ply")
    np.savez_compressed(
        output / "da3_output.npz",
        depth=depth,
        pointmaps=pointmaps,
        pointmaps_sam3d=np.stack([pointmap_to_sam3d_format(p) for p in pointmaps]),
        extrinsics=extrinsics,
        extrinsics_convention=np.asarray("camera_to_world"),
        scene_coordinate_system=np.asarray("world"),
        intrinsics=intrinsics,
        image_files=np.asarray(image_files),
        mask_files=np.asarray(mask_files),
        process_res=depth.shape[2],
        view_angles=azimuths.astype(np.float32),
        source_frame_ids=np.asarray(frame_ids, dtype=np.int32),
    )

    capture = {
        "source_scene": f"{split}/{scene_id:06d}",
        "reference_frame_id": frame_ids[0],
        "world_units": "meters",
        "world_from_reference_bop_world": table_from_ref.tolist(),
        "table_plane": plane_stats,
        "instances": [
            {
                "name": name, "bop_gt_index": index, "bop_obj_id": object_id,
                "bop_model_path": f"models/obj_{object_id:06d}.ply",
                "model_to_world": (table_from_ref @ reference.bop_from_models[index]).tolist(),
            }
            for index, (name, object_id) in enumerate(zip(names, object_ids, strict=True))
        ],
        "views": [
            {
                "image": image_files[index], "source_frame_id": v.frame_id,
                "depth_scale_mm": v.depth_scale_mm,
                "azimuth_deg": float(azimuths[index]),
                "elevation_deg": float(elevation[index]),
                "bop_world_from_camera": v.bop_from_camera.tolist(),
                "reference_bop_world_from_view_bop_world": corrections[index].tolist(),
            }
            for index, v in enumerate(views)
        ],
    }
    (output / "capture.json").write_text(json.dumps(capture, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scenes.json")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE / "dataset")
    parser.add_argument("--scene", type=int, action="append", help="Capture the given scene ID; repeatable.")
    args = parser.parse_args()
    config = read_json(args.config)
    dataset = args.dataset_root or Path(config["dataset_root"])
    object_labels = {
        int(object_id): name for object_id, name in re.findall(
            r"^Object (\d+) \(([^)]+)\):", (dataset / "dataset_info.md").read_text(), re.M
        )
    }
    selected = set(args.scene or [scene["scene_id"] for scene in config["scenes"]])
    scenes = [scene for scene in config["scenes"] if scene["scene_id"] in selected]
    if missing := selected - {scene["scene_id"] for scene in scenes}:
        parser.error(f"Scene IDs absent from {args.config}: {sorted(missing)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        target = args.output_dir / f"ycbv_{scene['scene_id']:06d}"
        if target.exists():
            raise FileExistsError(f"{target} already exists; use a fresh output directory")
        with TemporaryDirectory(prefix=f".{target.name}-", dir=args.output_dir) as staged:
            capture_scene(dataset, Path(staged), object_labels=object_labels, **scene)
            Path(staged).rename(target)
        print(f"Captured {len(scene['frame_ids'])} views to {target}")


if __name__ == "__main__":
    main()
