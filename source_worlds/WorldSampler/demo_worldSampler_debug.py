"""Debug the Newton WorldSampler mug-on-rack scene.

Examples:
    # Keep the robot at home and only check physical scene stability.
    conda run -n newton python demo_worldSampler_debug.py stability

    # Let the scene settle, then execute the scripted remove-cup state machine.
    conda run -n newton python demo_worldSampler_debug.py state-machine

Add ``--headless`` for a terminal-only run.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np

_CACHE_ROOT = Path(
    os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
).expanduser()
os.environ.setdefault("WARP_CACHE_PATH", str(_CACHE_ROOT / "fpsa_warp_cache"))

import warp as wp  # noqa: E402

from CupOnRackSim import CupOnRackSim  # noqa: E402
from src.config import load_config  # noqa: E402
from src.viewer import LimitedWorldViewerGL  # noqa: E402


DEFAULT_CONFIG = Path(__file__).resolve().with_name("Config_CupOnRack.yaml")
OBJECT_NAMES = ("mug_tree", "static_cup", "manipulated_cup")


def _pose_snapshot(sim: CupOnRackSim) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    poses = sim.get_object_poses(world_id=0)
    return {
        name: (
            np.asarray(poses[name][0], dtype=np.float64),
            np.asarray(poses[name][1], dtype=np.float64),
        )
        for name in OBJECT_NAMES
    }


def _quaternion_distance_deg(first: np.ndarray, second: np.ndarray) -> float:
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    cosine = float(np.clip(abs(np.dot(first, second)), 0.0, 1.0))
    return math.degrees(2.0 * math.acos(cosine))


def _print_stability_report(
    start: dict[str, tuple[np.ndarray, np.ndarray]],
    end: dict[str, tuple[np.ndarray, np.ndarray]],
    position_tolerance: float,
    rotation_tolerance_deg: float,
) -> bool:
    stable = True
    print("\nStability report")
    for name in OBJECT_NAMES:
        position_drift = float(np.linalg.norm(end[name][0] - start[name][0]))
        rotation_drift = _quaternion_distance_deg(start[name][1], end[name][1])
        object_stable = (
            position_drift <= position_tolerance
            and rotation_drift <= rotation_tolerance_deg
        )
        stable &= object_stable
        print(
            f"  {name:16s} position_drift={position_drift:.6e} m "
            f"rotation_drift={rotation_drift:.6f} deg "
            f"stable={object_stable}"
        )
    print(f"scene_stable={stable}")
    return stable


def _advance_without_state_machine(
    sim: CupOnRackSim,
    viewer,
    frame_count: int,
) -> None:
    completed = 0
    while completed < frame_count:
        if viewer is not None and not viewer.is_running():
            break
        if viewer is None or viewer.should_step():
            sim.advance_policy_physics(frame_count=1)
            completed += 1
        sim.render()
    wp.synchronize_device(sim.device)


def _run_state_machine(sim: CupOnRackSim, viewer, max_steps: int) -> None:
    last_state = sim.state
    start_step = sim.episode_steps
    success_reached = False
    close_target_min = np.full(2, np.inf, dtype=np.float64)
    close_qpos_min = np.full(2, np.inf, dtype=np.float64)
    print(f"state -> {last_state}")
    while not sim.done and sim.episode_steps - start_step < max_steps:
        if viewer is not None and not viewer.is_running():
            break
        if viewer is None or viewer.should_step():
            sim.step()
            # Debug mode intentionally reads task state every frame so state
            # transitions and completion are visible immediately.
            sim.refresh_status()
            if sim.state in {"close_gripper", "extract_cup"}:
                finger_targets = (
                    sim.control.joint_target_q.numpy()
                    .reshape(sim.world_count, -1)[0, 7:9]
                )
                finger_qpos = (
                    sim.state_0.joint_q.numpy()
                    .reshape(sim.world_count, -1)[0, 7:9]
                )
                close_target_min = np.minimum(close_target_min, finger_targets)
                close_qpos_min = np.minimum(close_qpos_min, finger_qpos)
            if sim.state == "extract_cup":
                success_reached |= sim.is_success()
            if sim.state != last_state:
                last_state = sim.state
                print(f"state -> {last_state}")
        sim.render()
    wp.synchronize_device(sim.device)
    poses = sim.get_object_poses(world_id=0)
    cup_position = poses["manipulated_cup"][0]
    tree_position = poses["mug_tree"][0]
    cup_tree_distance = float(np.linalg.norm(cup_position - tree_position))
    grasped = bool(
        sim.get_robot_object_contact_mask(sim.object_body_index)[0]
    )
    final_success = sim.is_success()
    print(
        f"task_done={sim.done} success_reached={success_reached} "
        f"final_success={final_success} "
        f"state_machine_steps={sim.episode_steps - start_step} "
        f"final_state={sim.state}"
    )
    print(
        f"success_metrics: cup_z={float(cup_position[2]):.6f} m "
        f"cup_tree_distance={cup_tree_distance:.6f} m grasped={grasped}"
    )
    print(
        "close_gripper_metrics: "
        f"min_target={close_target_min.tolist()} m "
        f"min_actual_qpos={close_qpos_min.tolist()} m"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("stability", "state-machine"),
        help="run raw physics only, or settle then execute the scripted expert",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stability-seconds",
        type=float,
        default=5.0,
        help="raw-physics duration before reporting or starting the state machine",
    )
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--position-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--rotation-tolerance-deg", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-background", action="store_true")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="disable scene/camera/appearance randomization for repeatable debugging",
    )
    args = parser.parse_args()
    if args.stability_seconds < 0.0:
        parser.error("--stability-seconds must be non-negative")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.position_tolerance < 0.0 or args.rotation_tolerance_deg < 0.0:
        parser.error("stability tolerances must be non-negative")
    return args


def main() -> None:
    args = _parse_args()
    wp.config.log_level = wp.LOG_WARNING
    config = load_config(args.config)
    sim_config = dict(config.get("sim_init", {}))
    sim_config.update(
        world_count=1,
        world_seeds=[args.seed],
        seed=args.seed,
        verbose=False,
    )
    scene_config = dict(config["make_scene"])
    if args.no_background:
        scene_config["env_mesh_path"] = None
    if args.deterministic:
        sim_config["randomize_initial_ee_pose"] = False
        for key in (
            "randomize_cluster_pose",
            "randomize_lighting",
            "randomize_plane_height",
            "randomize_campose",
            "randomize_fisheye_cam",
            "randomize_camera_intrinsic",
            "randomize_image_noise",
            "randomize_object_color",
            "randomize_robot_texture",
            "randomize_skybox",
        ):
            scene_config[key] = False

    viewer = None
    if not args.headless:
        viewer = LimitedWorldViewerGL(
            width=1280,
            height=720,
            vsync=True,
            visible_world_limit=1,
        )

    sim = CupOnRackSim(viewer=viewer, **sim_config)
    try:
        sim.make_scene(**scene_config)
        print(
            f"mode={args.mode} solver=MuJoCo device={sim.model.device} "
            f"seed={args.seed}"
        )
        print(f"grasp_pose={sim.initial_grasp_path}")
        print(
            f"gripper_targets: pregrasp={sim.pregrasp_finger_position:.4f} m "
            "close=0.0000 m"
        )

        start = _pose_snapshot(sim)
        stability_frames = round(args.stability_seconds * sim.fps)
        _advance_without_state_machine(sim, viewer, stability_frames)
        stable_end = _pose_snapshot(sim)
        _print_stability_report(
            start,
            stable_end,
            args.position_tolerance,
            args.rotation_tolerance_deg,
        )

        if args.mode == "state-machine" and (
            viewer is None or viewer.is_running()
        ):
            # The state machine interpolates from the latest settled state.
            wp.copy(sim.task_init_body_q, sim.state_0.body_q)
            _run_state_machine(sim, viewer, args.max_steps)
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
