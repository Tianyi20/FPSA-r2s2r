"""Reproducible physics/IK validation (use CUDA_collectdata_newton for videos)."""

import argparse
import json
from pathlib import Path
from .Sim_Archive_PickUp import ArchivePickUpSim


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--scene-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--cluster-dr", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sim = ArchivePickUpSim(
        world_count=len(args.scene_ids),
        fps=120,
        sim_substeps=10,
        seed=args.seed,
        verbose=False,
        randomize_initial_ee_pose=False,
    )
    sim.make_scene(
        archive_scene_ids=args.scene_ids,
        randomize_cluster_pose=args.cluster_dr,
        **{
            name: False
            for name in (
                "randomize_lighting",
                "randomize_image_noise",
                "randomize_camera_intrinsic",
                "randomize_campose",
                "randomize_fisheye_cam",
                "randomize_robot_texture",
                "randomize_skybox",
                "randomize_table_texture",
            )
        },
    )
    for frame in range(1800):
        if frame % 12 == 0:
            sim.collect_observations(use_agent_cam=False, use_eye_in_hand=False)
        sim.step()
        if frame % 12 == 0:
            sim.collect_actions()
        if sim.done:
            break
    success = sim.is_successes()
    quality = sim.get_trajectory_quality_reports()
    result = dict(
        scene_ids=args.scene_ids,
        seed=args.seed,
        cluster_dr=args.cluster_dr,
        frames=sim.episode_steps,
        completed=sim.done,
        task_success=success.tolist(),
        motion_quality_pass=(
            success & sim.get_trajectory_quality_mask() & sim.done
        ).tolist(),
        camera_validation=False,
        metrics=sim.last_success_metrics,
        quality=quality,
        archives=sim.archive_metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("archives", "quality")},
            indent=2,
        )
    )
    for scene_id, report in zip(args.scene_ids, quality):
        print(scene_id, report)


if __name__ == "__main__":
    main()
