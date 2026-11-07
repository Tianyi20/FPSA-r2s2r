"""Interactive overview viewer for saved initial-archive hypotheses.

The sampler writes poses, validation results, and meshes separately.  This
tool joins those artifacts, selects an interesting page of hypotheses, and
replays them in a tiled Newton viewer.  It intentionally never mutates the
archive, so it is safe to use while debugging sampling output.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = REPOSITORY / "outputs/initial_archive/ExtractCupOnRack"
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

FAILURE_REASONS = (
    "non_finite_state",
    "penetration",
    "tail_linear_speed",
    "tail_angular_speed",
    "position_drift",
    "rotation_drift",
    "contact_persistence",
)
SORT_FIELDS = (
    "composite_id",
    "max_penetration",
    "max_linear_speed",
    "max_angular_speed",
    "max_position_drift",
    "max_rotation_drift_deg",
    "min_contact_persistence",
)


@dataclass(frozen=True)
class ArchiveRecord:
    composite_id: int
    stage_1_record_id: int | None
    stage_2_record_id: int | None
    hypothesis: Mapping[str, Any]
    validation: Mapping[str, Any] | None

    @property
    def status(self) -> str:
        if self.validation is None:
            return "unvalidated"
        return "passed" if bool(self.validation.get("passed")) else "failed"

    @property
    def failure_reasons(self) -> tuple[str, ...]:
        if self.validation is None:
            return ()
        return tuple(map(str, self.validation.get("failure_reasons", ())))

    def metric(self, name: str) -> float:
        if name == "composite_id":
            return float(self.composite_id)
        if self.validation is None:
            return math.nan
        if name == "min_contact_persistence":
            values = self.validation.get("contact_persistence", {}).values()
            return min(map(float, values), default=math.nan)
        value = self.validation.get(name)
        return math.nan if value is None else float(value)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def _iter_jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    """Yield complete JSONL records and tolerate an in-progress final line."""
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                # A sampler may be appending the last line while the viewer starts.
                if not line.endswith("\n"):
                    print(
                        f"warning: ignoring incomplete final line {line_number} "
                        f"in {path}",
                        file=sys.stderr,
                    )
                    return
                raise ValueError(f"Invalid JSONL at {path}:{line_number}")
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def load_archive(archive_dir: Path) -> list[ArchiveRecord]:
    archive_dir = archive_dir.expanduser().resolve()
    composite_path = archive_dir / "composite_ledger.jsonl"
    validated_path = archive_dir / "validated_initial_archive.json"
    validation_path = archive_dir / "physics_validation.json"

    validation_by_id: dict[int, Mapping[str, Any]] = {}
    if validation_path.is_file():
        payload = _read_json(validation_path)
        validation_by_id = {
            int(key): value for key, value in payload.get("records", {}).items()
        }

    rows: Iterable[Mapping[str, Any]]
    if composite_path.is_file():
        rows = _iter_jsonl(composite_path)
    elif validated_path.is_file():
        rows = _read_json(validated_path)
    else:
        raise FileNotFoundError(
            f"No composite_ledger.jsonl or validated_initial_archive.json in "
            f"{archive_dir}"
        )

    records = []
    for row in rows:
        # Pre-composition archives used record_id; current archives use
        # composite_id.  Treat both as the stable identifier shown to users.
        identifier = row.get("composite_id", row.get("record_id"))
        if identifier is None:
            raise ValueError(
                "Archive row is missing both composite_id and record_id"
            )
        composite_id = int(identifier)
        inline_validation = row.get("validation")
        records.append(
            ArchiveRecord(
                composite_id=composite_id,
                stage_1_record_id=_optional_int(row.get("stage_1_record_id")),
                stage_2_record_id=_optional_int(row.get("stage_2_record_id")),
                hypothesis=row["hypothesis"],
                validation=validation_by_id.get(composite_id, inline_validation),
            )
        )
    if not records:
        raise ValueError(f"Archive contains no hypotheses: {archive_dir}")
    return records


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def select_records(
    records: Sequence[ArchiveRecord],
    *,
    status: str,
    failure_reasons: Sequence[str],
    sort_by: str,
    descending: bool,
    start: int,
    count: int,
    composite_ids: Sequence[int] = (),
) -> list[ArchiveRecord]:
    selected = list(records)
    if composite_ids:
        by_id = {record.composite_id: record for record in selected}
        missing = [value for value in composite_ids if value not in by_id]
        if missing:
            raise ValueError(f"Unknown composite IDs: {missing}")
        # Explicit IDs preserve the user's order and bypass paging/sorting.
        return [by_id[value] for value in composite_ids]

    if status != "all":
        selected = [record for record in selected if record.status == status]
    if failure_reasons:
        wanted = set(failure_reasons)
        selected = [
            record
            for record in selected
            if wanted.intersection(record.failure_reasons)
        ]

    def key(record: ArchiveRecord) -> tuple[bool, float, int]:
        metric = record.metric(sort_by)
        # Missing validation values always sort last in either direction.
        return (not np.isfinite(metric), -metric if descending else metric, record.composite_id)

    selected.sort(key=key)
    return selected[start : start + count]


def summarize(records: Sequence[ArchiveRecord]) -> str:
    counts = {name: 0 for name in ("passed", "failed", "unvalidated")}
    for record in records:
        counts[record.status] += 1
    return (
        f"total={len(records)}  passed={counts['passed']}  "
        f"failed={counts['failed']}  unvalidated={counts['unvalidated']}"
    )


def format_table(records: Sequence[ArchiveRecord]) -> str:
    header = (
        "slot  composite  status       pen(mm)  v(cm/s)  omega  "
        "drift(mm)  drift(deg)  min_contact  failures"
    )
    lines = [header, "-" * len(header)]
    for slot, record in enumerate(records):
        values = {
            "pen": _display_metric(record, "max_penetration", 1000.0),
            "linear": _display_metric(record, "max_linear_speed", 100.0),
            "angular": _display_metric(record, "max_angular_speed"),
            "drift": _display_metric(record, "max_position_drift", 1000.0),
            "rotation": _display_metric(record, "max_rotation_drift_deg"),
            "contact": _display_metric(record, "min_contact_persistence"),
        }
        failures = ",".join(record.failure_reasons) or "-"
        lines.append(
            f"{slot:>4}  {record.composite_id:>9}  {record.status:<11}  "
            f"{values['pen']:>7}  {values['linear']:>7}  "
            f"{values['angular']:>5}  {values['drift']:>9}  "
            f"{values['rotation']:>10}  {values['contact']:>11}  {failures}"
        )
    return "\n".join(lines)


def _display_metric(
    record: ArchiveRecord, name: str, scale: float = 1.0
) -> str:
    value = record.metric(name)
    return "-" if not np.isfinite(value) else f"{value * scale:.3f}"


def _parse_ids(value: str | None) -> list[int]:
    if not value:
        return []
    try:
        result = [int(token.strip()) for token in value.split(",") if token.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--ids must be comma-separated integers") from exc
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("--ids must not contain duplicates")
    return result


def _load_world_hypotheses(records: Sequence[ArchiveRecord]):
    from sim_newton_world.PhysicsDR.core import OBJECT_NAMES, WorldHypothesis

    hypotheses = []
    for record in records:
        payload = record.hypothesis
        poses = {
            name: np.asarray(payload["poses"][name], dtype=np.float64)
            for name in OBJECT_NAMES
        }
        offsets_payload = payload.get("com_offsets", {})
        com_offsets = {
            name: np.asarray(offsets_payload.get(name, np.zeros(3)), dtype=np.float64)
            for name in OBJECT_NAMES
        }
        for name, pose in poses.items():
            if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                raise ValueError(
                    f"composite {record.composite_id}: invalid pose for {name}"
                )
        hypotheses.append(WorldHypothesis(poses=poses, com_offsets=com_offsets))
    return hypotheses


def run_viewer(args: argparse.Namespace, records: Sequence[ArchiveRecord]) -> None:
    # Heavy CUDA/OpenGL imports are intentionally delayed so --list works in a
    # normal Python environment as well as the Newton environment.
    import warp as wp
    import newton

    from sim_newton_world.PhysicsDR import QD_Sampling
    from sim_newton_world.PhysicsDR.core import OBJECT_NAMES
    from sim_newton_world.src.viewer import LimitedWorldViewerGL

    # here the configs is loaded from run_config.json
    config_path = args.archive / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing archive run config: {config_path}")
    config = copy.deepcopy(_read_json(config_path))
    if args.device:
        config["device"] = args.device
    if args.collision_proxies:
        config["meshes"]["render_collision_proxies"] = True

    # Load exactly the same geometry and physics settings used by the run.
    sampler = QD_Sampling(config, repository=REPOSITORY, viewer=None)
    hypotheses = _load_world_hypotheses(records)

    if args.backend == "gl":
        viewer = LimitedWorldViewerGL(
            visible_world_limit=len(records), paused=args.paused or args.static
        )
    else:
        viewer = newton.viewer.ViewerViser(
            port=args.port,
            paused=args.paused or args.static,
            label=f"Initial archive: {args.archive.name}",
        )

    evaluator = sampler.evaluator
    evaluator.viewer = viewer
    batch = None
    try:
        # This is the same batch constructor used by validation; no QD sampling
        # is rerun.  The batch is local to this read-only viewer process.
        batch = evaluator._build_batch(hypotheses, tuple(OBJECT_NAMES))
        _rename_worlds(batch, records)

        spacing = float(args.spacing)
        viewer.set_world_offsets(wp.vec3(spacing, spacing, 0.0))
        side = math.ceil(math.sqrt(len(records)))
        camera_distance = max(0.9, 0.48 * spacing * side + 0.7)
        viewer.set_camera(
            wp.vec3(camera_distance, -camera_distance, 0.7 * camera_distance),
            -25.0,
            135.0,
        )

        initial_q = wp.clone(batch.state_in.body_q)
        initial_qd = wp.clone(batch.state_in.body_qd)
        cycle_time = 0.0

        def reset() -> None:
            nonlocal cycle_time
            for state in (batch.state_in, batch.state_out):
                wp.copy(state.body_q, initial_q)
                wp.copy(state.body_qd, initial_qd)
                state.clear_forces()
            cycle_time = 0.0

        viewer.set_reset_callback(reset)
        frame_dt = evaluator.solver_config.sim_substeps * evaluator.solver_config.dt
        print(
            "Viewer controls: use the viewer's Play/Pause, Step, and Reset controls; "
            "close the window (or Ctrl-C for viser) to exit.",
            flush=True,
        )

        while viewer.is_running():
            frame_start = time.perf_counter()
            if not args.static and not viewer.is_paused():
                evaluator.simulate(batch)
                evaluator.sim_time += frame_dt
                cycle_time += frame_dt
                if args.loop and cycle_time + 1.0e-12 >= args.loop_seconds:
                    reset()
                        # mujoco viewer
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
        viewer.close()


def _rename_worlds(batch: Any, records: Sequence[ArchiveRecord]) -> None:
    """Make picked bodies identify their archive composite instead of a slot."""
    for slot, (body_ids, record) in enumerate(zip(batch.body_ids, records)):
        for body_id in body_ids:
            old_label = batch.model.body_label[int(body_id)]
            object_name = old_label.rsplit("/", 1)[-1]
            batch.model.body_label[int(body_id)] = (
                f"slot_{slot:03d}/composite_{record.composite_id:06d}/{object_name}"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter and replay saved initial-archive hypotheses in a tiled viewer."
        )
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--status",
        choices=("all", "passed", "failed", "unvalidated"),
        default="all",
    )
    parser.add_argument(
        "--failure-reason",
        action="append",
        default=[],
        choices=FAILURE_REASONS,
        help="Keep records matching any supplied failure reason (repeatable).",
    )
    parser.add_argument("--sort", choices=SORT_FIELDS, default="composite_id")
    parser.add_argument("--descending", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument(
        "--ids", help="Comma-separated composite IDs; bypass filtering and paging."
    )
    parser.add_argument(
        "--list", action="store_true", help="Print the selected page without rendering."
    )
    parser.add_argument("--backend", choices=("gl", "viser"), default="gl")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", help="Override run_config.json, e.g. cuda:1.")
    parser.add_argument("--spacing", type=float, default=0.5)
    parser.add_argument("--paused", action="store_true")
    parser.add_argument(
        "--static", action="store_true", help="Inspect initial poses without simulation."
    )
    parser.add_argument(
        "--no-loop", dest="loop", action="store_false", help="Do not auto-reset replay."
    )
    parser.set_defaults(loop=True)
    parser.add_argument("--loop-seconds", type=float, default=2.0)
    parser.add_argument(
        "--no-realtime",
        dest="realtime",
        action="store_false",
        help="Run as fast as possible instead of approximately wall-clock speed.",
    )
    parser.set_defaults(realtime=True)
    parser.add_argument("--collision-proxies", action="store_true")
    args = parser.parse_args(argv)
    args.archive = args.archive.expanduser().resolve()
    if args.start < 0 or args.count < 1:
        parser.error("--start must be >= 0 and --count must be >= 1")
    if args.spacing <= 0.0 or args.loop_seconds <= 0.0:
        parser.error("--spacing and --loop-seconds must be positive")
    try:
        args.composite_ids = _parse_ids(args.ids)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    all_records = load_archive(args.archive)
    selected = select_records(
        all_records,
        status=args.status,
        failure_reasons=args.failure_reason,
        sort_by=args.sort,
        descending=args.descending,
        start=args.start,
        count=args.count,
        composite_ids=args.composite_ids,
    )
    print(f"Archive: {args.archive}")
    print(f"Summary: {summarize(all_records)}")
    if not selected:
        raise SystemExit("No hypotheses match the requested filters.")
    print(format_table(selected))
    if not args.list:
        run_viewer(args, selected)


if __name__ == "__main__":
    main()
