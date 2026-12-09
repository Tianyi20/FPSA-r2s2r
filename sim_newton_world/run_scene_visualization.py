"""Render exported final configurations without loading Newton/Warp."""
import argparse
from dataclasses import replace
from pathlib import Path

from sim_newton_world.scene_visualization import (
    SceneVisualizationConfig, load_export, render_scenes,
)
from sim_newton_world.src.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='Export directory, scenes.jsonl or compressed_initial_archive.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, help='YAML with scene_visualization settings')
    parser.add_argument('--workers', type=int, help='Concurrent Blender GPU processes; 1 for serial')
    args = parser.parse_args()
    records, saved = load_export(args.input)
    config = load_config(args.config) if args.config else saved
    settings = SceneVisualizationConfig.from_mapping(config.get('scene_visualization'))
    # Explicit invocation opts in even when the pipeline default is disabled.
    settings = replace(settings, visualize_configurations=True)
    overrides = {key: getattr(args, key) for key in ('workers',)
                 if getattr(args, key) is not None}
    settings = SceneVisualizationConfig.from_mapping({**settings.__dict__, **overrides})
    directory = args.input if args.input.is_dir() else args.input.parent
    render_scenes(records, args.output or directory / 'scene_visualization', settings)


if __name__ == '__main__':
    main()
