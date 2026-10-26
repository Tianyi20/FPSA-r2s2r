"""Run a configured Newton/MuJoCo task reproduction.

Examples:
    conda run -n newton python demo_newton.py
    conda run -n newton python demo_newton.py --headless --max-steps 120
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

_cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
os.environ.setdefault("WARP_CACHE_PATH", str(_cache_root / "fpsa_warp_cache"))

import warp as wp

from sim_newton_world.src.config import load_config
from sim_newton_world.src.task_registry import get_simulation_class
from sim_newton_world.src.viewer import LimitedWorldViewerGL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=Path("sim_newton_world/Config_PickUp.yaml"),
    )
    parser.add_argument("--headless", action="store_true", help="run physics without opening ViewerGL")
    parser.add_argument("--max-steps", type=int, help="override demo.max_steps")
    parser.add_argument("--seed", type=int, help="override demo.seed")
    parser.add_argument("--no-background", action="store_true", help="skip the large reconstructed visual mesh")
    parser.add_argument("--no-distractors", action="store_true")
    args = parser.parse_args()

    wp.config.log_level = wp.LOG_WARNING
    config = load_config(args.config)
    simulation_name = config.get("simulation", "Sim_PickUp")
    simulation_class = get_simulation_class(simulation_name)
    demo_cfg = dict(config.get("demo", {}))
    seed = int(args.seed if args.seed is not None else demo_cfg.get("seed", 97))
    max_steps = int(args.max_steps if args.max_steps is not None else demo_cfg.get("max_steps", 1200))
    sim_cfg = dict(config.get("sim_init", {}))
    scene_cfg = dict(config["make_scene"])
    if args.no_background:
        scene_cfg["env_mesh_path"] = None
    if args.no_distractors:
        scene_cfg["randomize_distractors"] = False

    viewer = None if args.headless else LimitedWorldViewerGL(
        width=1280,
        height=720,
        vsync=True,
        visible_world_limit=sim_cfg.get("viewer_world_limit", 16),
    )
    sim = simulation_class(viewer=viewer, seed=seed, **sim_cfg)
    try:
        sim.make_scene(**scene_cfg)
        print(f"simulation={simulation_name} solver=MuJoCo device={sim.model.device} seed={seed}")
        while not sim.done and sim.episode_steps < max_steps:
            if viewer is not None and not viewer.is_running():
                break
            t0 = time.perf_counter()
            if viewer is None or viewer.should_step():
                sim.step()
                wp.synchronize()

            t1 = time.perf_counter()

            sim.render()
            t2 = time.perf_counter()

            print(f"Physics: {(t1-t0)*1000:.2f} ms")
            print(f"Render:  {(t2-t1)*1000:.2f} ms")

        print(f"done={sim.done} success={sim.is_success()} steps={sim.episode_steps} state={sim.state}")
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
