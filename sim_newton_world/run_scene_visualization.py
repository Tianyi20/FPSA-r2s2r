"""Render exported final configurations without loading Newton/Warp."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from sim_newton_world.scene_visualization import (
    SceneVisualizationConfig, find_dataset_camera, load_export, render_scenes, render_saved_input,
)
from sim_newton_world.src.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='Export, render_input.json, batch directory, or scene_visualization directory')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, help='YAML with scene_visualization settings')
    parser.add_argument('--workers', type=int, help='Concurrent Blender GPU processes; 1 for serial')
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument('--dataset-camera', type=Path, help='Calibrated da3_output.npz')
    camera_group.add_argument('--orbit-camera', action='store_true', help='Use configured orbit views')
    args = parser.parse_args()
    # Saved batch jobs preserve per-batch grouping and rendering configuration.
    if args.input.is_dir():
        jobs = ([args.input / 'render_input.json']
                if (args.input / 'render_input.json').is_file()
                else sorted(args.input.glob('batch_*/render_input.json')))
    else:
        jobs = [args.input] if args.input.name == 'render_input.json' else []
    if jobs:
        for job in jobs:
            saved = json.loads(job.read_text())['config']
            values = load_config(args.config).get('scene_visualization', {}) if args.config else saved
            if args.workers is not None:
                values = {**values, 'workers': args.workers}
            if args.dataset_camera or args.orbit_camera:
                values = {**values, 'camera_archive': str(args.dataset_camera.resolve())
                          if args.dataset_camera else None}
            settings = replace(SceneVisualizationConfig.from_mapping(values), visualize_configurations=True)
            output = args.output
            if output and args.input.is_dir() and not (args.input / 'render_input.json').is_file():
                output = output / job.parent.name
            render_saved_input(job, output, settings)
        return
    records, saved = load_export(args.input)
    config = load_config(args.config) if args.config else saved
    settings = SceneVisualizationConfig.from_mapping(config.get('scene_visualization'))
    directory = args.input if args.input.is_dir() else args.input.parent
    if args.orbit_camera:
        settings = replace(settings, camera_archive=None)
    elif args.dataset_camera:
        settings = replace(settings, camera_archive=str(args.dataset_camera.resolve()))
    elif settings.camera_archive is None:
        settings = replace(settings, camera_archive=find_dataset_camera(directory, config))
    # Explicit invocation opts in even when the pipeline default is disabled.
    settings = replace(settings, visualize_configurations=True)
    overrides = {key: getattr(args, key) for key in ('workers',)
                 if getattr(args, key) is not None}
    settings = SceneVisualizationConfig.from_mapping({**settings.__dict__, **overrides})
    render_scenes(records, args.output or directory / 'scene_visualization', settings)


if __name__ == '__main__':
    main()
