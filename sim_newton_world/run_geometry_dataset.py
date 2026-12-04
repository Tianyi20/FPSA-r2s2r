"""CLI for SceneGraph-guided FPSA geometry dataset generation."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import (  # noqa: E402
    GeometryDatasetPipeline,
)
from sim_newton_world.PhysicsDR.PoseTransfer.config import load_config  # noqa: E402


DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "PhysicsDR/configs/Config_GeometryDataset.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a reusable FPSA-randomized, physics-filtered dataset."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument('--composite-ids', type=lambda s: [int(x) for x in s.split(',')])
    parser.add_argument('--mug-tree-samples', type=lambda s: [int(x) for x in s.split(',')])
    parser.add_argument('--cup-samples', type=lambda s: [int(x) for x in s.split(',')])
    parser.add_argument('--strategy', choices=('adaptive', 'exhaustive'))
    parser.add_argument('--no-visualization', action='store_true')
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a 2-tree/4-child/2-seed GPU integration smoke test.",
    )
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    values = copy.deepcopy(config)
    generation = values.setdefault("dataset_generation", {})
    sampling = values.setdefault('sampling', {})
    if args.composite_ids is not None:
        sampling['composite_ids'] = args.composite_ids
    for name, ids in (('mug_tree', args.mug_tree_samples), ('manipulated_cup', args.cup_samples)):
        if ids is not None:
            sampling.setdefault('sample_ids', {})[name] = ids
    if args.strategy is not None:
        sampling['strategy'] = args.strategy
    if args.no_visualization:
        generation.setdefault('visualization', {})['enabled'] = False
    if args.smoke:
        values["limits"] = {
            "tree_samples": 2,
            "child_samples": 4,
            "initial_seeds": 2,
        }
        values.setdefault("optimizer", {})["hypothesis_count"] = 4
        generation.setdefault("batch", {}).update(
            {
                "max_geometries_per_epoch": 2,
                "stage_1_max_worlds": 32,
                "stage_2_max_worlds": 32,
                "final_max_worlds": 32,
            }
        )
        generation.setdefault("dge", {}).update(
            {"min_rounds": 1, "max_rounds": 2, "patience": 1, "top_k": 4, "proposals_per_round": 4}
        )
        generation.setdefault("coverage", {}).update(
            {
                "tree_attempt_tiers": [2],
                "child_attempt_tiers": [2],
            }
        )
        generation["final_duration"] = 1.0
    return values


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    required_environment = config.get("required_conda_environment")
    active_environment = Path(sys.prefix).name
    if required_environment and active_environment != required_environment:
        raise RuntimeError(
            f"This run requires conda environment {required_environment!r}; "
            f"active prefix is {active_environment!r}. Use: "
            f"conda run -n {required_environment} python -m "
            "sim_newton_world.run_geometry_dataset"
        )
    pipeline = GeometryDatasetPipeline(
        config,
        repository=REPOSITORY,
        output=args.output,
    )
    output = pipeline.run()
    report = json.loads((output / "coverage_report.json").read_text(encoding="utf-8"))
    print(
        f"Geometry dataset written to {output}: scenes={report['scene_count']}, "
        f"tree_resolved={report['tree_resolved']}, "
        f"child_resolved={report['child_resolved']}"
    )


if __name__ == "__main__":
    main()

