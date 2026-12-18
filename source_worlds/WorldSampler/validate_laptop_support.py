"""Check dual support and the consequences of withdrawing either parent."""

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
        default=Path(__file__).with_name("Config_LaptopSupport.yaml"),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    options = {**config["sim_init"], "world_count": 2}
    sim = get_simulation_class(config["simulation"])(**options)
    sim.make_scene(**config["make_scene"])
    report = sim.validate_support_removals()
    report.update(
        solver="Newton/MuJoCo", device=str(sim.device), settle=sim.scene_settle_result
    )
    result = json.dumps(report, indent=2) + "\n"
    print(result, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
