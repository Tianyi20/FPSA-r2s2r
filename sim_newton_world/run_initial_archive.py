"""Command-line entry point for the ExtractCupOnRack initial archive."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from sim_newton_world.PhysicsDR import QD_Sampling  # noqa: E402
from sim_newton_world.src.config import load_config  # noqa: E402


DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "PhysicsDR/Config_InitialArchive.yaml"
)
DEFAULT_OUTPUT = REPOSITORY / "outputs/initial_archive/ExtractCupOnRack"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a scene-graph-guided initial physics archive."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--collision-representation", choices=("coacd", "sdf"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-collision-proxies", action="store_true")
    parser.add_argument("--visible-worlds", type=int, default=32)
    parser.add_argument("--no-validation", action="store_true")
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    config = copy.deepcopy(config)
    if args.iterations is not None:
        config["qd"]["iterations"] = args.iterations
    if args.batch_size is not None:
        config["qd"]["batch_size"] = args.batch_size
    if args.duration is not None:
        config["simulation"]["duration"] = args.duration
    if args.seed is not None:
        config["qd"]["seed"] = args.seed
    if args.collision_representation is not None:
        config["meshes"]["collision_representation"] = args.collision_representation
    if args.render_collision_proxies:
        config["meshes"]["render_collision_proxies"] = True
    if args.no_validation:
        config["validation"]["enabled"] = False
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    viewer = None
    if args.render:
        from sim_newton_world.src.viewer import LimitedWorldViewerGL

        viewer = LimitedWorldViewerGL(visible_world_limit=args.visible_worlds)

    sampler = QD_Sampling(config, repository=REPOSITORY, viewer=viewer)
    try:
        validated = sampler.sample()
        output = sampler.save(args.output)
    finally:
        if viewer is not None:
            viewer.close()

    composite_count = len(sampler.return_hypotheses(validated=False))
    print(f"Composed hypotheses: {composite_count}")
    print(f"Validated initial hypotheses: {len(validated)}")
    print(f"Archive written to: {output}")


if __name__ == "__main__":
    main()
