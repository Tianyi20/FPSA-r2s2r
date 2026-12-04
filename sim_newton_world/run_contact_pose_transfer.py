"""CLI for the Cup-on-Rack geometry-aware contact pose-transfer experiment."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from sim_newton_world.PoseTransfer.pipeline import run_experiment  # noqa: E402
from sim_newton_world.src.config import load_config  # noqa: E402


DEFAULT_CONFIG = Path(__file__).resolve().parent / "PhysicsDR/Config_ContactPoseTransfer.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local multi-contact pose transfer and GPU validation."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--composite-id", type=int)
    parser.add_argument("--hypotheses", type=int)
    parser.add_argument("--optimizer-backend", choices=("warp", "cpu"))
    parser.add_argument("--profile", action="store_true", help="Write cProfile data and phase timing JSON")
    parser.add_argument("--mug-tree-sample", type=int)
    parser.add_argument("--cup-sample", type=int)
    parser.add_argument("--identity-only", action="store_true")
    parser.add_argument(
        "--deformed-only",
        action="store_true",
        help="Skip the source/source identity control experiment.",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable contact figures, hypothesis grids, and rollout videos.",
    )
    parser.add_argument(
        "--visualization-strict",
        action="store_true",
        help="Fail the experiment if any visualization artifact cannot be written.",
    )
    args = parser.parse_args()
    if args.identity_only and args.deformed_only:
        parser.error("--identity-only and --deformed-only are mutually exclusive")
    return args


def main() -> None:
    args = parse_args()
    config = copy.deepcopy(load_config(args.config))
    if args.output is not None:
        config["output"] = str(args.output)
    if args.composite_id is not None:
        config.setdefault("initial_archive", {})["composite_id"] = args.composite_id
    if args.optimizer_backend is not None:
        config.setdefault("optimizer", {})["backend"] = args.optimizer_backend
    if args.hypotheses is not None:
        config.setdefault("optimizer", {})["hypothesis_count"] = args.hypotheses
    if args.identity_only:
        config["geometry_pairs"] = []
    if args.deformed_only:
        config["run_identity"] = False
    if args.no_visualization:
        config.setdefault("visualization", {})["enabled"] = False
    if args.visualization_strict:
        config.setdefault("visualization", {})["strict"] = True
    if args.mug_tree_sample is not None or args.cup_sample is not None:
        pairs = config.setdefault("geometry_pairs", [{}])
        if not pairs:
            pairs.append({})
        pair = pairs[0]
        pair.setdefault("name", "cli_deformed_pair")
        if args.mug_tree_sample is not None:
            pair["mug_tree_sample_id"] = args.mug_tree_sample
        if args.cup_sample is not None:
            pair["manipulated_cup_sample_id"] = args.cup_sample
    if args.profile:
        import cProfile
        from sim_newton_world.PoseTransfer.profiling import summarize_profile
        profiler = cProfile.Profile()
        profile_dir = Path(config.get("output", "outputs/contact_pose_transfer/ExtractCupOnRack"))
        if not profile_dir.is_absolute():
            profile_dir = REPOSITORY / profile_dir
        profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            output = profiler.runcall(run_experiment, config, repository=REPOSITORY)
        finally:
            profiler.dump_stats(str(profile_dir / "optimizer.prof"))
            summarize_profile(profiler, profile_dir / "cpu_profile.json")
    else:
        output = run_experiment(config, repository=REPOSITORY)
    print(f"Contact-aware pose-transfer report: {output / 'report.json'}")


if __name__ == "__main__":
    main()
