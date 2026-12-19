"""Visualize one validated initial-archive composite in Newton.

The historical word "seed" in this script's filename means one saved archive
scene.  The stable lookup key is ``composite_id``.  It is not a random seed and
it is not either stage's ``record_id``.

By default this opens composite 1477, advances physics, and displays MuJoCo
contact points and forces.  The rollout resets to the archived pose every few
seconds so the initial interaction can be inspected repeatedly.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_JSON = (
    REPOSITORY
    / "outputs/initial_archive/ExtractCupOnRack/validated_initial_archive.json"
)
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))


def load_validated_composite(
    archive_json: str | Path, composite_id: int
) -> Mapping[str, Any]:
    """Load exactly one row by ``composite_id`` from the validated JSON list."""
    path = Path(archive_json).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")

    matches = [
        row
        for row in payload
        if isinstance(row, dict) and int(row.get("composite_id", -1)) == composite_id
    ]
    if not matches:
        raise KeyError(f"No composite_id={composite_id} in {path}")
    if len(matches) != 1:
        raise ValueError(f"Duplicate composite_id={composite_id} in {path}")
    record = matches[0]
    validation = record.get("validation")
    if not isinstance(validation, dict) or not validation.get("passed", False):
        raise ValueError(
            f"composite_id={composite_id} is not a validated passing scene"
        )
    return record


def _world_hypothesis(record: Mapping[str, Any], object_names: Sequence[str]):
    from sim_newton_world.PhysicsDR.core import WorldHypothesis

    stored_poses = record.get("hypothesis", {}).get("poses", {})
    missing = set(object_names) - set(stored_poses)
    if missing:
        raise ValueError(f"Archive hypothesis is missing poses: {sorted(missing)}")
    poses = {}
    for name in object_names:
        pose = np.asarray(stored_poses[name], dtype=np.float64)
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError(f"Invalid 4x4 pose for {name!r}")
        poses[name] = pose
    return WorldHypothesis(poses=poses)


def _print_record(record: Mapping[str, Any], archive_json: Path) -> None:
    validation = record["validation"]
    print(f"Archive JSON: {archive_json}")
    print(f"composite_id: {int(record['composite_id'])}")
    record_ids = record.get("stage_record_ids")
    if record_ids is None:
        record_ids = [record.get("stage_1_record_id"), record.get("stage_2_record_id")]
    print("stage record IDs: " + "  ".join(
        f"stage_{index + 1}={record_id}" for index, record_id in enumerate(record_ids)
    ))
    print(
        "validation: "
        f"passed={bool(validation.get('passed'))}  "
        f"quality={float(validation.get('quality', math.nan)):.6f}  "
        f"motion={float(validation.get('motion_cost', math.nan)):.6f}  "
        f"drift={float(validation.get('drift_cost', math.nan)):.6f}  "
        f"penetration={1000.0 * float(validation.get('max_penetration', math.nan)):.3f} mm"
    )
    print(
        "Identifier note: composite_id is the key in validated_initial_archive.json; "
        "it is not a random seed or a stage record_id."
    )


def run_viewer(args: argparse.Namespace, record: Mapping[str, Any]) -> None:
    # Delay CUDA/OpenGL imports so --print-only works in a lightweight shell.
    import warp as wp

    from sim_newton_world.PhysicsDR import QD_Sampling
    from sim_newton_world.src.viewer import LimitedWorldViewerGL

    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = copy.deepcopy(json.loads(config_path.read_text(encoding="utf-8")))
    if args.device:
        config["device"] = args.device
    config.setdefault("visualization", {})["enabled"] = False
    if args.collision_proxies:
        config.setdefault("meshes", {})["render_collision_proxies"] = True

    sampler = QD_Sampling(config, repository=REPOSITORY, viewer=None)
    hypothesis = _world_hypothesis(record, sampler.object_names)
    viewer = LimitedWorldViewerGL(
        visible_world_limit=1,
        paused=args.paused or not args.rollout,
    )
    evaluator = sampler.evaluator
    evaluator.viewer = viewer
    try:
        prepared = evaluator.prepare_batch([hypothesis], sampler.object_names)
        batch = prepared.batch
        for body_id in batch.body_ids[0]:
            object_name = batch.model.body_label[int(body_id)].rsplit("/", 1)[-1]
            batch.model.body_label[int(body_id)] = (
                f"composite_{args.composite_id:06d}/{object_name}"
            )

        viewer.set_world_offsets(wp.vec3(0.5, 0.5, 0.0))
        viewer.set_camera(wp.vec3(0.75, -0.75, 0.55), -24.0, 135.0)

        initial_q = wp.clone(batch.state_in.body_q)
        initial_qd = wp.clone(batch.state_in.body_qd)
        cycle_time = 0.0

        def reset() -> None:
            nonlocal cycle_time
            for state in (batch.state_in, batch.state_out):
                wp.copy(state.body_q, initial_q)
                wp.copy(state.body_qd, initial_qd)
                state.clear_forces()
            evaluator.sim_time = 0.0
            cycle_time = 0.0

        viewer.set_reset_callback(reset)
        frame_dt = evaluator.solver_config.sim_substeps * evaluator.solver_config.dt
        mode = "physics rollout" if args.rollout else "static archived pose"
        print(f"Viewer mode: {mode}")
        print(
            "Use the ViewerGL Play/Pause, Step, and Reset controls; close the "
            "window to exit.",
            flush=True,
        )

        while viewer.is_running():
            frame_start = time.perf_counter()
            if args.rollout and not viewer.is_paused():
                evaluator.simulate(batch)
                evaluator.sim_time += frame_dt
                cycle_time += frame_dt
                if args.loop and cycle_time + 1.0e-12 >= args.loop_seconds:
                    reset()

            if args.mujoco_contacts:
                batch.solver.render_mujoco_viewer(
                    show_contact_points=True,
                    show_contact_forces=True,
                    show_transparent_geoms=True,
                )
            viewer.begin_frame(evaluator.sim_time)
            viewer.log_state(batch.state_in)
            viewer.end_frame()
            if args.realtime:
                remaining = frame_dt - (time.perf_counter() - frame_start)
                if remaining > 0.0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            viewer.close()
        finally:
            evaluator.close()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load one composite_id from validated_initial_archive.json and "
            "visualize its archived pose in Newton."
        )
    )
    parser.add_argument("--composite-id", type=int, default=1477)
    parser.add_argument("--archive-json", type=Path, default=DEFAULT_ARCHIVE_JSON)
    parser.add_argument(
        "--config",
        type=Path,
        help="Newton run_config.json; defaults to the archive JSON's directory.",
    )
    parser.add_argument(
        "--rollout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Advance physics (default: enabled; use --no-rollout to stay static).",
    )
    parser.add_argument("--paused", action="store_true")
    parser.add_argument("--device", help="Override the archived device, e.g. cuda:1.")
    parser.add_argument("--collision-proxies", action="store_true")
    parser.add_argument(
        "--mujoco-contacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Show MuJoCo contact points, forces, and transparent geoms "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--no-loop",
        dest="loop",
        action="store_false",
        help="Do not reset to the archived pose during rollout.",
    )
    parser.set_defaults(loop=True)
    parser.add_argument("--loop-seconds", type=float, default=3.0)
    parser.add_argument(
        "--no-realtime",
        dest="realtime",
        action="store_false",
        help="Run the rollout as fast as possible.",
    )
    parser.set_defaults(realtime=True)
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Print the selected record and exit without CUDA/OpenGL.",
    )
    args = parser.parse_args(argv)
    args.archive_json = args.archive_json.expanduser().resolve()
    if args.config is None:
        args.config = args.archive_json.parent / "run_config.json"
    if args.composite_id < 0:
        parser.error("--composite-id must be non-negative")
    if not np.isfinite(args.loop_seconds) or args.loop_seconds <= 0.0:
        parser.error("--loop-seconds must be finite and positive")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    record = load_validated_composite(args.archive_json, args.composite_id)
    _print_record(record, args.archive_json)
    if not args.print_only:
        run_viewer(args, record)


if __name__ == "__main__":
    main()
