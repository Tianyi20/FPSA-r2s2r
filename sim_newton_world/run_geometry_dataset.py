"""CLI for SceneGraph-guided FPSA geometry dataset generation."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_GeometryDataset.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a reusable FPSA-randomized, physics-filtered dataset."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument('--composite-ids', type=lambda s: [int(x) for x in s.split(',')])
    parser.add_argument('--target-num-scenes', type=int)
    parser.add_argument('--test-mode', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--no-visualization', action='store_true')
    parser.add_argument('--sampling-result', type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Reduce generation/DGE/validation budgets; select inputs with sampling or ID flags.",
    )
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    values = copy.deepcopy(config)
    generation = values.setdefault("dataset_generation", {})
    sampling = values.setdefault('sampling', {})
    if args.composite_ids is not None:
        sampling['composite_ids'] = args.composite_ids
    if args.target_num_scenes is not None:
        sampling['target_num_scenes'] = args.target_num_scenes
    if args.test_mode is not None:
        sampling['test_mode'] = args.test_mode
    if args.no_visualization:
        values.setdefault('scene_visualization', {}).update(visualize_configurations=False, visualize_sampling=False)
        generation.setdefault('visualization', {})['enabled'] = False
    if args.smoke:
        sampling["batch_size"] = 2
        values.setdefault("optimizer", {})["hypothesis_count"] = 4
        generation.setdefault("batch", {}).update(
            {
                "max_geometries_per_support_epoch": 2,
                "max_geometries_per_complex_epoch": 2,
                "stage_max_worlds": 32,
                "final_max_worlds": 32,
            }
        )
        generation.setdefault("dge", {}).update(
            {"min_rounds": 1, "max_rounds": 2, "patience": 1, "top_k": 4, "proposals_per_round": 4}
        )
        generation["final_duration"] = 1.0
    return values


def main() -> None:
    args = parse_args()
    if args.sampling_result is None:
        # The controller never imports the physics stack or creates a CUDA context.
        with tempfile.TemporaryDirectory(prefix="geometry_sampling_") as directory:
            result_path = Path(directory) / "result.json"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                 '--sampling-result', str(result_path)], check=True,
            )
            result = json.loads(result_path.read_text())
        print(f"[geometry_dataset] Sampling process exited; "
              f"{len(result['render_inputs'])} saved batches to render", flush=True)
        from sim_newton_world.scene_visualization import render_saved_input
        for path in result['render_inputs']:
            try:
                render_saved_input(path)
            except RuntimeError as exc:
                raise SystemExit(
                    f"{exc}\nDataset remains exported at {result['output']}. "
                    f"Retry with: python -m sim_newton_world.run_scene_visualization "
                    f"--input {Path(path).parent.parent}"
                ) from exc
        return

    # All Newton/Warp imports and allocations are confined to the child process.
    from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
    from sim_newton_world.PhysicsDR.PoseTransfer.config import load_config
    config = apply_overrides(load_config(args.config), args)
    pipeline = GeometryDatasetPipeline(
        config,
        repository=REPOSITORY,
        output=args.output,
    )
    output = pipeline.run()
    report = json.loads((output / "coverage_report.json").read_text(encoding="utf-8"))
    print(
        f"Geometry dataset written to {output}: scenes={report['scene_count']}, "
        f"status={report['status']}"
    )
    args.sampling_result.write_text(json.dumps(
        {'output': str(output), 'render_inputs': pipeline.render_inputs}
    ))


if __name__ == "__main__":
    main()
