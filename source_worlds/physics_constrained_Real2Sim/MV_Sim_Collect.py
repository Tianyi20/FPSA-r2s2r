"""Capture the original settled Real2Sim scenes in WorldSampler's MV format."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p
import yaml

if __package__:
    from . import google_collect as google, ycb_collect as ycb
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import google_collect as google
    import ycb_collect as ycb

HERE = Path(__file__).resolve().parent
ANGLES = np.arange(45, 405, 90, dtype=np.float32)


def asset_path(item, google_root, ycb_root):
    if "obj_dir" in item:
        path = Path(item["obj_dir"])
        if not path.is_absolute():
            path = google_root / Path(*path.parts[1:])
        if not path.is_file():
            path = path.parent.parent / "1" / path.parent.name / path.name
        return path.resolve()
    path = Path(item["config_json"])
    return (path if path.is_absolute() else ycb_root / Path(*path.parts[1:])).resolve()


def prepare_asset(path):
    """Reuse the original visual mesh, 3 mm shrink, COACD and COM calculation."""
    if path.suffix == ".json":
        original = Path(ycb.load_ycb_cfg(str(path))["render_asset"])
        render = str(original.with_suffix(".obj"))
        if not Path(render).is_file():
            render = str(ycb.glb_to_obj(str(original) + ".orig", overwrite=False))
    else:
        render = str(path)
    collision = google.shrink_mesh(render, margin_m=0.003)
    collision = google.coacd_convex_decomposition(collision, threshold=0.03, preprocess_resolution=100)
    com = np.asarray(google.mesh_physics_properties(render)[1], dtype=np.float32)
    return render, collision, com


def make_scene(cfg, assets, google_root, ycb_root):
    """Match the two single-view collectors' physics setup and settling."""
    physics, objects = cfg["physics"], cfg["objects"]
    p.resetSimulation()
    p.setGravity(0, 0, -10)  # Both original collectors use -10.
    p.setTimeStep(float(physics["time_step"]))
    p.loadURDF(str(HERE / "plane/plane.urdf"))
    np.random.seed(cfg["scene"].get("seed", 42))
    np.random.uniform(0, 2 * np.pi, size=2)  # Original yaw draws before XY sampling.
    jitter = float(objects["drop"]["random_xy"])
    xy = np.random.uniform(-jitter, jitter, size=2)
    offset = np.array([*xy, objects["drop"]["height_offset"]])
    bodies = {}
    counts = Counter()
    for item in objects["list"]:
        path = asset_path(item, google_root, ycb_root)
        render, collision, com = assets[path]
        name = path.name.split(".object_config.json")[0] if path.suffix == ".json" else Path(item["obj_dir"]).parts[-3]
        counts[name] += 1
        instance = f"{name}_{counts[name]}"
        kwargs = dict(
            visual_mesh_file=render,
            vhacd_mesh_file=collision,
            desired_mass=item["mass"],
            position=(offset + item["pose_offset"]).tolist(),
            baseOrientation=p.getQuaternionFromEuler(item["euler"]),
            lateral_friction=item["friction_coefficient"],
        )
        if "obj_dir" in item:
            scale = np.asarray(item.get("scale", [1, 1, 1]))
            bid = google.load_models(**kwargs, mesh_scale=scale.tolist(), center_of_mass=com * scale)
        else:
            bid = ycb.load_models(**kwargs, center_of_mass=com)
        bodies[instance] = bid

    for _ in range(200):
        p.stepSimulation()
    static = objects["static_check"]
    # Same consecutive-frame check as the original collector, without per-step console output.
    stable = 0
    for _ in range(2000):
        velocities = [p.getBaseVelocity(bid) for bid in bodies.values()]
        if all(np.linalg.norm(lin) <= static["lin_th"] and np.linalg.norm(ang) <= static["ang_th"]
               for lin, ang in velocities):
            stable += 1
            if stable >= static["frames"]:
                return bodies
        else:
            stable = 0
        p.stepSimulation()
    # Very small contact-solver velocity spikes can reset the original check
    # indefinitely. Verify bounded translation/rotation over a full window
    # before accepting a scene in that case.
    dt = float(physics["time_step"])
    frames = int(static["frames"])
    best_drift = np.inf
    linear_limit = static["lin_th"] * dt * frames
    angular_limit = static["ang_th"] * dt * frames
    for _ in range(18000 // frames):
        poses = [p.getBasePositionAndOrientation(bid) for bid in bodies.values()]
        max_linear = max_angular = 0.0
        for _ in range(frames):
            p.stepSimulation()
            for bid, (pos, quat) in zip(bodies.values(), poses):
                now_pos, now_quat = p.getBasePositionAndOrientation(bid)
                max_linear = max(max_linear, np.linalg.norm(np.subtract(now_pos, pos)))
                max_angular = max(max_angular, 2 * np.arccos(np.clip(abs(np.dot(quat, now_quat)), 0, 1)))
        best_drift = min(best_drift, max(max_linear / linear_limit, max_angular / angular_limit))
        if max_linear <= linear_limit and max_angular <= angular_limit:
            print(f"Settled by pose window: {max_linear:.6g} m, {max_angular:.6g} rad", flush=True)
            return bodies
    # The legacy single-view code proceeded after its timeout. Keep the same
    # settled simulation and additionally permit the current CupOnRack
    # velocity limits, requiring the full Real2Sim consecutive-frame window.
    stable = 0
    max_linear = max_angular = 0.0
    for _ in range(2000):
        velocities = [p.getBaseVelocity(bid) for bid in bodies.values()]
        linear = max(np.linalg.norm(lin) for lin, _ in velocities)
        angular = max(np.linalg.norm(ang) for _, ang in velocities)
        if linear <= 0.005 and angular <= 0.05:
            stable += 1
            max_linear, max_angular = max(max_linear, linear), max(max_angular, angular)
            if stable >= frames:
                print(f"Settled by WorldSampler velocity limits: {max_linear:.6g} m/s, {max_angular:.6g} rad/s", flush=True)
                return bodies
        else:
            stable = 0
            max_linear = max_angular = 0.0
        p.stepSimulation()
    raise RuntimeError(f"Scene did not settle; smallest pose-window drift was {best_drift:.3g} times the limit")


def camera_orbit(bodies, camera, width, height):
    """WorldSampler angles and pitch, with enough room for each settled scene."""
    aabbs = np.asarray([p.getAABB(bid) for bid in bodies.values()])
    lower, upper = aabbs[:, 0].min(axis=0), aabbs[:, 1].max(axis=0)
    target = (lower + upper) / 2
    corners = np.array(np.meshgrid(*zip(lower, upper))).reshape(3, -1).T - target
    fov = 60.0
    focal = height / (2 * np.tan(np.deg2rad(fov / 2)))
    intrinsic = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=np.float32)
    elev = np.deg2rad(camera["look_at"]["elev_deg"])
    directions = [np.array([np.cos(elev) * np.cos(np.deg2rad(angle)),
                            np.cos(elev) * np.sin(np.deg2rad(angle)), np.sin(elev)]) for angle in ANGLES]
    # Fit the bbox into all four images using one radius and a 10% frame margin.
    distance = float(camera["look_at"]["distance"])
    for direction in directions:
        right = np.cross(-direction, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        distance = max(distance, np.max(corners @ direction + np.maximum(
            np.abs(corners @ right) * focal / (0.45 * width),
            np.abs(corners @ up) * focal / (0.45 * height))))
    return target, distance, directions, fov, intrinsic


def selected_view_ids(camera):
    """Select original orbit views by their one-based image IDs."""
    ids = camera.get("view_ids", list(range(1, len(ANGLES) + 1)))
    if (not isinstance(ids, list) or not ids
            or any(type(i) is not int or not 1 <= i <= len(ANGLES) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f"camera.view_ids must contain unique integers from 1 to {len(ANGLES)}")
    return ids


def scene_is_captured(cfg, output, width, height):
    archive = output / "da3_output.npz"
    if not archive.is_file():
        return False
    view_ids = selected_view_ids(cfg["camera"])
    with np.load(archive) as data:
        return (
            np.array_equal(data["view_angles"], ANGLES[np.asarray(view_ids) - 1])
            and int(data["process_res"]) == width
            and all((output / "images" / f"{index}.png").is_file() for index in view_ids)
            and data["depth"].shape == (len(view_ids), height, width)
        )


def capture(cfg, bodies, output, width, height):
    from source_worlds.WorldSampler.utility import (
        build_scene_level_points, convert_save_glb, convert_save_ply,
        depth_to_pointmap, downsample_points, pointmap_to_sam3d_format,
    )

    camera = cfg["camera"]
    view_ids = selected_view_ids(camera)
    target, distance, directions, fov, intrinsic = camera_orbit(bodies, camera, width, height)
    near, far = float(camera["near"]), float(camera["far"])
    projection = p.computeProjectionMatrixFOV(fov, width / height, near, far)
    (output / "images").mkdir(parents=True, exist_ok=True)
    for name in bodies:
        (output / name).mkdir(exist_ok=True)
    rgb, depth, extrinsics, images, masks = [], [], [], [], []
    for index in view_ids:
        direction = directions[index - 1]
        view = p.computeViewMatrix(target + distance * direction, target, [0, 0, 1])
        _, _, rgba, zbuffer, segmentation = p.getCameraImage(
            width, height, viewMatrix=view, projectionMatrix=projection,
            renderer=p.ER_BULLET_HARDWARE_OPENGL, flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            lightDirection=[0, -1, 0.8], lightColor=[1, 1, 1], lightDistance=3.0, shadow=1,
        )
        color = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3].copy()
        zbuffer = np.asarray(zbuffer, dtype=np.float32).reshape(height, width)
        metric_depth = far * near / (far - (far - near) * zbuffer)
        segmentation = np.asarray(segmentation).reshape(height, width)
        image = output / "images" / f"{index}.png"
        Image.fromarray(color).save(image)
        images.append(str(image))
        mask_files = {}
        for name, bid in bodies.items():
            mask = ((segmentation >= 0) & ((segmentation & 0xFFFFFF) == bid)).astype(np.uint8) * 255
            mask_path = output / name / f"{index}.png"
            Image.fromarray(np.repeat(mask[..., None], 4, axis=-1)).save(mask_path)
            mask_files[name] = str(mask_path)
        masks.append(json.dumps(mask_files))
        rgb.append(color)
        depth.append(metric_depth)
        extrinsics.append(google.get_extrinsics(np.asarray(view).reshape(4, 4, order="F")))

    depth = np.stack(depth).astype(np.float32)
    extrinsics = np.stack(extrinsics).astype(np.float32)
    intrinsics = np.repeat(intrinsic[None], len(view_ids), axis=0)
    pointmaps = np.stack([depth_to_pointmap(d, intrinsic) for d in depth]).astype(np.float32)
    sam3d = np.stack([pointmap_to_sam3d_format(pm) for pm in pointmaps])
    points = build_scene_level_points(pointmaps, rgb=np.stack(rgb), extrinsics=extrinsics,
                                      max_camera_distance=max(1.5, distance * 1.5))
    convert_save_glb(downsample_points(points, voxel_size=0.005), output / "scene.glb")
    convert_save_ply(pointmaps[0].reshape(-1, 3), output / "view0_pointcloud.ply")
    temporary = output / "da3_output.tmp.npz"
    np.savez(temporary, depth=depth, pointmaps=pointmaps, pointmaps_sam3d=sam3d,
             extrinsics=extrinsics, extrinsics_convention=np.asarray("camera_to_world"),
             scene_coordinate_system=np.asarray("world"), intrinsics=intrinsics,
             image_files=np.asarray(images), mask_files=np.asarray(masks), process_res=width, view_angles=ANGLES[np.asarray(view_ids) - 1])
    temporary.replace(output / "da3_output.npz")
    # Remove omitted orbit views after successfully writing the new capture.
    for index in set(range(1, len(ANGLES) + 1)) - set(view_ids):
        for name in ("images", *bodies):
            (output / name / f"{index}.png").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="*", type=Path, help="Defaults to all Google and YCB YAMLs")
    parser.add_argument("--google-root", type=Path, default=Path("/mnt/storage/GoogleScannedObjects"))
    parser.add_argument("--ycb-root", type=Path, default=Path("/mnt/storage/ycb"))
    parser.add_argument("--output-dir", type=Path, default=HERE / "dataset")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--workers", type=int, default=1, help="Parallel asset preparation workers")
    args = parser.parse_args()
    scenes = {}
    for path in args.configs or sorted(HERE.glob("*_configs/*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        output = args.output_dir / Path(cfg["scene"]["scene_dir"]).name
        if scene_is_captured(cfg, output, args.width, args.height):
            print(f"Already captured: {output.name}", flush=True)
            continue
        required = {asset_path(item, args.google_root, args.ycb_root) for item in cfg["objects"]["list"]}
        scenes[path] = (cfg, output, required)
    paths = dict.fromkeys(path for _, _, required in scenes.values() for path in sorted(required))
    assets = {}
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(prepare_asset, path): path for path in paths}
        for future in as_completed(pending):
            path = pending[future]
            try:
                assets[path] = future.result()
                print(f"Asset ready {len(assets)}/{len(paths)}: {path}", flush=True)
            except Exception as exc:
                print(f"Asset failed: {path}: {exc}", flush=True)
            # Collect a scene as soon as all of its meshes are ready, while
            # the workers continue preparing the remaining collision assets.
            for scene_path, (cfg, output, required) in list(scenes.items()):
                if not required <= assets.keys():
                    continue
                del scenes[scene_path]
                if scene_is_captured(cfg, output, args.width, args.height):
                    print(f"Already captured: {output.name}", flush=True)
                    continue
                print(f"Capturing {output.name}", flush=True)
                p.connect(p.DIRECT)
                try:
                    bodies = make_scene(cfg, assets, args.google_root, args.ycb_root)
                    capture(cfg, bodies, output, args.width, args.height)
                    print(f"Captured {output.name}", flush=True)
                except Exception as exc:
                    failures.append((scene_path.name, str(exc)))
                    print(f"Failed {output.name}: {exc}", flush=True)
                finally:
                    p.disconnect()
    for path, (_, _, required) in scenes.items():
        failures.append((path.name, f"Unavailable assets: {required - assets.keys()}"))
    if failures:
        raise SystemExit(f"Failed scenes: {failures}")


if __name__ == "__main__":
    main()
