"""Command-line entry point for scene-graph-guided initial archives."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from sim_newton_world.PhysicsDR import QD_Sampling  # noqa: E402
from sim_newton_world.PhysicsDR.archive_compression import (  # noqa: E402
    ArchiveCompressionConfig,
    compress_initial_archive,
)
from sim_newton_world.src.config import load_config  # noqa: E402


DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml"
)
DEFAULT_OUTPUT = REPOSITORY / "outputs/initial_archive/ExtractCupOnRack_debug"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a scene-graph-guided initial physics archive."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pose-source", choices=("raw", "optimized"),
                        help="Override the configured MV-SAM3D initialization pose")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-collision-proxies", action="store_true")
    parser.add_argument("--visible-worlds", type=int, default=32)
    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--no-visualization", action="store_true")
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    config = copy.deepcopy(config)
    if args.pose_source is not None:
        config["meshes"]["pose_source"] = args.pose_source
    if args.iterations is not None:
        config["qd"]["iterations"] = args.iterations
    if args.batch_size is not None:
        config["qd"]["emitter_batch_size"] = args.batch_size
    if args.duration is not None:
        config["simulation"]["duration"] = args.duration
    if args.seed is not None:
        config["qd"]["seed"] = args.seed
    if args.render_collision_proxies:
        config["meshes"]["render_collision_proxies"] = True
    if args.no_validation:
        config["validation"]["enabled"] = False
    if args.no_visualization:
        config.setdefault("scene_visualization", {}).update(visualize_configurations=False, visualize_sampling=False)
        config["visualization"]["enabled"] = False
        config["visualization"]["archive_heatmaps"] = False
        config["visualization"]["quality_landscape"] = False
        config.setdefault("archive_compression", {}).setdefault(
            "visualization", {}
        )["enabled"] = False
    return config


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args)
    output_dir = Path(args.output or config.get("output", DEFAULT_OUTPUT)).expanduser()
    if not output_dir.is_absolute():
        output_dir = REPOSITORY / output_dir
    output_dir = output_dir.resolve()
    viewer = None
    if args.render:
        from sim_newton_world.src.viewer import LimitedWorldViewerGL

        viewer = LimitedWorldViewerGL(visible_world_limit=args.visible_worlds)

    sampler = QD_Sampling(
        config,
        repository=REPOSITORY,
        viewer=viewer,
        visualization_output_dir=output_dir / "visualization",
    )
    try:
        validated = sampler.sample()
        output = sampler.save(output_dir)
    finally:
        if viewer is not None:
            viewer.close()

    composite_count = len(sampler.return_hypotheses(validated=False))
    print(f"Composed hypotheses: {composite_count}")
    print(f"Validated initial hypotheses: {len(validated)}")
    print(f"Archive written to: {output}")

    compression_config = ArchiveCompressionConfig.from_mapping(
        config.get("archive_compression", {})
    )
    if compression_config.enabled:
        if not bool(config.get("validation", {}).get("enabled", True)):
            print(
                "Archive compression skipped: physics validation is disabled.",
                flush=True,
            )
        elif not validated:
            raise RuntimeError(f"No hypotheses passed physics validation; inspect {output / 'physics_validation.json'}")
        else:
            optimization_plan_path = Path(
                config["scene_graph"]["optimization_plan_path"]
            ).expanduser()
            if not optimization_plan_path.is_absolute():
                optimization_plan_path = REPOSITORY / optimization_plan_path
            compression = compress_initial_archive(
                output,
                optimization_plan_path,
                compression_config,
            )
            print(
                "Compressed initial hypotheses: "
                f"{compression.report['selected_count']}/"
                f"{compression.report['source_count']} "
                f"(reason={compression.report['termination_reason']}, "
                "covering_radius="
                f"{compression.report['final_covering_radius']:.6g})"
            )
            print(f"Compressed archive written to: {compression.compressed_path}")
            if config.get("scene_visualization", {}).get("visualize_configurations", False):
                from sim_newton_world.scene_visualization import (
                    SceneVisualizationConfig, find_dataset_camera, load_export, render_scenes,
                )

                records, _ = load_export(compression.compressed_path)
                sampler.evaluator.release_gpu_memory()
                settings = SceneVisualizationConfig.from_mapping(config["scene_visualization"])
                if settings.camera_archive is None:
                    settings = replace(settings, camera_archive=find_dataset_camera(output_dir, config))
                render_scenes(records, output_dir / "scene_visualization", settings)


if __name__ == "__main__":
    main()
