"""Collect Newton/Kamino pickup data with batched CUDA worlds.

One Python process owns one CUDA context.  Each batch creates ``batch_size``
independent Newton worlds, advances their physics/IK together, renders each
camera as one image batch, and writes one episode directory per world.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("WARP_CACHE_PATH", "/tmp/fpsa_warp_cache")

import warp as wp

from sim_newton_world.Sim_PickUp import PickUpSim
from sim_newton_world.src.config import load_config
from sim_newton_world.src.episode_writer import EpisodeWriter


def _prepare_episode_entries(base_dir, num_episodes, base_seed, overwrite):
    entries = []
    skipped = []
    for episode_id in range(num_episodes):
        episode_dir = Path(base_dir) / f"episode_{episode_id:06d}"
        if episode_dir.exists():
            if not overwrite:
                skipped.append({"episode_id": episode_id, "status": "skipped", "success": None})
                continue
            shutil.rmtree(episode_dir)
        entries.append(
            {
                "episode_id": episode_id,
                "episode_seed": base_seed + episode_id + 1,
                "episode_dir": episode_dir,
            }
        )
    return entries, skipped


def collect_cuda_batch(entries, config, batch_index):
    """Collect one group of episodes as parallel Newton CUDA worlds."""
    if not entries:
        return []
    observation_cfg = dict(config["collect_observation"])
    collection_cfg = dict(config["cuda_collect"])
    sim_cfg = dict(config.get("sim_init", {}))
    sim_cfg["world_count"] = len(entries)
    batch_seed = int(entries[0]["episode_seed"])
    sim = PickUpSim(
        viewer=None,
        seed=batch_seed,
        world_seeds=[entry["episode_seed"] for entry in entries],
        **sim_cfg,
    )
    writers = []
    results = []
    try:
        sim.make_scene(**dict(config["make_scene"]))
        print(
            f"batch={batch_index} worlds={len(entries)} solver=Kamino "
            f"device={sim.model.device} episode_ids={entries[0]['episode_id']}..{entries[-1]['episode_id']}"
        )
        for world_id, entry in enumerate(entries):
            asset_sample = sim.fpsa_object_samples[world_id] or {}
            texture_cfg = sim.world_robot_texture_cfgs[world_id] or {}
            writers.append(
                EpisodeWriter(
                    entry["episode_dir"],
                    fps=int(collection_cfg.get("fps", 10)),
                    if_agent_view=bool(observation_cfg.get("use_agent_cam", True)),
                    if_eye_in_hand=bool(observation_cfg.get("use_eye_in_hand", True)),
                    extra_meta={
                        "meta_seed": entry["episode_seed"],
                        "batch_seed": batch_seed,
                        "cuda_world_id": world_id,
                        "cuda_batch_size": len(entries),
                        "randomization_seeds": sim.world_randomization_seeds[world_id],
                        "fpsa_object": {
                            key: asset_sample.get(key)
                            for key in ("source", "sample_id", "pool_index")
                            if key in asset_sample
                        },
                        "robot_texture": {
                            key: texture_cfg.get(key)
                            for key in ("pattern", "color0", "color1")
                            if key in texture_cfg
                        },
                        "agentview_intrinsic": sim.agentview_intrinsics[world_id].tolist(),
                        "eye_in_hand_intrinsic": sim.eye_Ks[world_id].tolist(),
                        "initial_object_position": sim.initial_obj_pos[world_id].tolist(),
                        "simulation": "Sim_PickUp",
                        "backend": "newton_kamino_cuda",
                    },
                )
            )

        max_steps = int(collection_cfg.get("max_steps", 1200))
        record_every = int(collection_cfg.get("record_every_n_frames", 6))
        record_indices = [0] * len(entries)
        finished = [False] * len(entries)
        while not sim.done and sim.episode_steps < max_steps:
            should_record = sim.episode_steps % record_every == 0
            if should_record:
                observations = sim.collect_observations(**observation_cfg)
            sim.step()
            if should_record:
                actions = sim.collect_actions()
                for world_id, writer in enumerate(writers):
                    if finished[world_id]:
                        continue
                    writer.add_step(
                        observations[world_id],
                        actions[world_id],
                        record_indices[world_id] / float(writer.fps),
                    )
                    record_indices[world_id] += 1
            # Keep the physics/IK graph asynchronous between recording frames.
            # A per-step .numpy() here used to insert a CUDA host barrier even
            # though task completion changes only on state boundaries.
            if sim.done or sim.episode_steps % sim.status_check_interval == 0:
                done_mask = sim.task_done.numpy().astype(bool)
                for world_id in range(len(entries)):
                    finished[world_id] = finished[world_id] or bool(done_mask[world_id])

        wp.synchronize_device(sim.device)
        done_mask = sim.task_done.numpy().astype(bool)
        for world_id in range(len(entries)):
            finished[world_id] = finished[world_id] or bool(done_mask[world_id])
        for world_id, (entry, writer) in enumerate(zip(entries, writers, strict=True)):
            success = bool(finished[world_id] and sim.is_success(world_id=world_id))
            writer.close(success=success)
            results.append({"episode_id": entry["episode_id"], "status": "ok", "success": success})
        return results
    except Exception:
        for writer in writers:
            try:
                writer.close(success=False)
            except Exception:
                pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=Path("sim_newton_world/Config_PickUp.yaml"))
    parser.add_argument("--num-episodes", type=int, help="total number of episode directories")
    parser.add_argument("--batch-size", type=int, help="parallel Newton worlds in one CUDA batch")
    parser.add_argument("--base-seed", type=int)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    cfg = dict(config.get("cuda_collect", {}))
    num_episodes = int(args.num_episodes if args.num_episodes is not None else cfg.get("num_episodes", 64))
    batch_size = int(args.batch_size if args.batch_size is not None else cfg.get("batch_size", 16))
    base_seed = int(args.base_seed if args.base_seed is not None else cfg.get("base_seed", 43))
    if num_episodes < 1:
        raise ValueError("--num-episodes must be at least 1")
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.base_dir is None:
        root = Path(cfg.get("output_root", "./newton_pickup_data"))
        base_dir = root / datetime.now().strftime("%Y%m%d_%H%M%S") / "episodes"
    else:
        base_dir = args.base_dir

    entries, results = _prepare_episode_entries(base_dir, num_episodes, base_seed, args.overwrite)
    started = time.perf_counter()
    batch_count = (len(entries) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(entries), batch_size), start=1):
        batch_entries = entries[start : start + batch_size]
        results.extend(collect_cuda_batch(batch_entries, config, batch_index))
        print(f"completed_batch={batch_index}/{batch_count}")

    elapsed = time.perf_counter() - started
    ok = [result for result in results if result["status"] == "ok"]
    successful = [result for result in ok if result["success"]]
    skipped = [result for result in results if result["status"] == "skipped"]
    rate = len(ok) / elapsed if elapsed > 0.0 else 0.0
    print(
        f"episodes={num_episodes} collected={len(ok)} successful={len(successful)} "
        f"skipped={len(skipped)} elapsed={elapsed:.2f}s rate={rate:.3f}_episodes/s "
        f"output={base_dir.parent}"
    )


if __name__ == "__main__":
    main()
