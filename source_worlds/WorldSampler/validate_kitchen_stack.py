"""Run and verify the kitchen support graph in Newton/MuJoCo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .src.config import load_config
from .src.task_registry import get_simulation_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("Config_KitchenStack.yaml"),
    )
    parser.add_argument("--worlds", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    sim_options = dict(config.get("sim_init", {}))
    if args.worlds is not None:
        sim_options["world_count"] = args.worlds
    sim = get_simulation_class(config["simulation"])(seed=args.seed, **sim_options)
    frames = round(sim.fps * args.seconds)
    if frames < 1:
        parser.error("--seconds must cover at least one simulation frame")
    sim.make_scene(**config["make_scene"])
    report = sim.validate_stability(frames)
    report.update(
        solver="Newton/MuJoCo",
        device=str(sim.device),
        seeds=sim.world_seeds,
        fps=sim.fps,
        settle=sim.scene_settle_result,
    )
    report_text = json.dumps(report, indent=2) + "\n"
    print(report_text, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_text, encoding="utf-8")
    return 0 if all(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
