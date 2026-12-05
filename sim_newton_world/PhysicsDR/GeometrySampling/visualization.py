"""Per-hypothesis diagnostics and read-only Newton rollout replays.

Physics sampling owns one topology cache entry, so rollout videos are queued and
rendered only after an epoch's bootstrap/DGE/final evaluations have completed.
The replay evaluator is separate and never writes settled poses back to the
dataset candidates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import warp as wp

from sim_newton_world.PhysicsDR.core import WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import (
    TopologyMesh,
    transform_points,
)
from sim_newton_world.PhysicsDR.PoseTransfer.visualization import (
    PoseTransferVisualizationConfig,
    render_transferred_contact_anchors,
)
from sim_newton_world.src.viewer import LimitedWorldViewerGL

from .config import DatasetVisualizationConfig
from .models import BranchLineage, PhysicsSnapshot, hypothesis_poses_to_dict


_COLORS = (
    (0.25, 0.52, 0.86),
    (0.95, 0.52, 0.20),
    (0.35, 0.68, 0.42),
    (0.62, 0.42, 0.78),
    (0.78, 0.63, 0.25),
)


def _slug(value: str, *, limit: int = 72) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-") or "event"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:limit]}-{digest}"


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    return plt, Poly3DCollection


def _draw_hypothesis(
    ax: Any,
    hypothesis: WorldHypothesis,
    meshes: Mapping[str, TopologyMesh],
    *,
    face_limit: int,
) -> None:
    _, poly_collection = _matplotlib()
    bounds = []
    for object_index, (name, mesh) in enumerate(meshes.items()):
        if name not in hypothesis.poses:
            continue
        vertices = transform_points(hypothesis.poses[name], mesh.vertices)
        faces = mesh.faces
        if len(faces) > face_limit:
            ids = np.linspace(0, len(faces) - 1, face_limit, dtype=np.int64)
            faces = faces[ids]
        color = _COLORS[object_index % len(_COLORS)]
        ax.add_collection3d(
            poly_collection(
                vertices[faces],
                facecolor=(*color, 0.38),
                edgecolor=(*color, 0.12),
                linewidth=0.06,
            )
        )
        bounds.append((vertices.min(axis=0), vertices.max(axis=0)))
    if not bounds:
        raise ValueError("A hypothesis visualization needs at least one mesh")
    minimum = np.min(np.asarray([value[0] for value in bounds]), axis=0)
    maximum = np.max(np.asarray([value[1] for value in bounds]), axis=0)
    padding = max(0.03, 0.1 * float(np.max(maximum[:2] - minimum[:2])))
    x0, y0 = minimum[:2] - padding
    x1, y1 = maximum[:2] + padding
    plane = np.asarray([[[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]])
    ax.add_collection3d(
        poly_collection(
            plane,
            facecolor=(0.56, 0.60, 0.64, 0.14),
            edgecolor=(0.35, 0.38, 0.42, 0.32),
            linewidth=0.5,
        )
    )
    center = 0.5 * (minimum + maximum)
    radius = max(0.04, 0.58 * float(np.max(maximum - minimum)))
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(-0.02, center[2] - radius), center[2] + radius)
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.view_init(elev=23.0, azim=-58.0)
    ax.set_axis_off()


def render_geometry_hypothesis_grid(
    output_path: str | Path,
    title: str,
    hypotheses: Sequence[WorldHypothesis],
    meshes: Mapping[str, TopologyMesh],
    config: DatasetVisualizationConfig,
    *,
    snapshots: Sequence[PhysicsSnapshot | None] | None = None,
    labels: Sequence[str] | None = None,
) -> Path:
    """Render one compact grid containing the configured hypotheses."""
    if not hypotheses:
        raise ValueError("Cannot visualize an empty hypothesis list")
    if snapshots is not None and len(snapshots) != len(hypotheses):
        raise ValueError("snapshots and hypotheses must have equal length")
    if labels is not None and len(labels) != len(hypotheses):
        raise ValueError("labels and hypotheses must have equal length")
    scores = [
        -math.inf
        if snapshots is None or snapshots[index] is None
        else float(snapshots[index].quality)
        for index in range(len(hypotheses))
    ]
    if snapshots is None:
        order = list(range(len(hypotheses)))
    else:
        order = sorted(
            range(len(hypotheses)),
            key=lambda index: (
                -scores[index] if np.isfinite(scores[index]) else math.inf,
                index,
            ),
        )
    selected = order[: config.hypothesis_top_k]
    columns = min(4, max(1, math.ceil(math.sqrt(len(selected)))))
    rows = math.ceil(len(selected) / columns)
    plt, _ = _matplotlib()
    figure = plt.figure(figsize=(4.0 * columns, 3.35 * rows + 0.65))
    for slot, candidate_index in enumerate(selected, start=1):
        axis = figure.add_subplot(rows, columns, slot, projection="3d")
        _draw_hypothesis(
            axis,
            hypotheses[candidate_index],
            meshes,
            face_limit=config.mesh_face_limit,
        )
        label = (
            f"candidate {candidate_index:02d}"
            if labels is None
            else str(labels[candidate_index])
        )
        snapshot = None if snapshots is None else snapshots[candidate_index]
        if snapshot is not None:
            contact_ok = all(snapshot.required_contacts.values())
            status = "POS" if snapshot.positive else "ZERO"
            label += (
                f"  {status}  q={snapshot.quality:.3f}\n"
                f"motion={snapshot.motion_cost:.3g} drift={snapshot.drift_cost:.3g} "
                f"contacts={'ok' if contact_ok else 'missing'}"
            )
        axis.set_title(label, fontsize=8, pad=1)
    for slot in range(len(selected) + 1, rows * columns + 1):
        axis = figure.add_subplot(rows, columns, slot)
        axis.axis("off")
    figure.suptitle(
        f"{title}\nshowing {len(selected)}/{len(hypotheses)} hypotheses",
        fontsize=12,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=config.figure_dpi, bbox_inches="tight")
    plt.close(figure)
    return output


@dataclass(frozen=True)
class RolloutReplayEvent:
    event_id: str
    title: str
    output_path: Path
    hypotheses: tuple[WorldHypothesis, ...]
    snapshots: tuple[PhysicsSnapshot | None, ...]
    labels: tuple[str, ...]
    simulated_objects: tuple[str, ...]
    kinematic_objects: tuple[str, ...]
    duration: float


class GeometryRolloutVideoRenderer:
    """Replay a hypothesis set on an isolated evaluator and produce a tiled MP4."""

    def __init__(
        self,
        evaluator: NewtonBatchEvaluator,
        config: DatasetVisualizationConfig,
    ) -> None:
        self.config = config
        self.viewer = LimitedWorldViewerGL(
            headless=config.headless,
            paused=False,
            visible_world_limit=config.rollout_top_k,
        )
        self.evaluator = NewtonBatchEvaluator(
            evaluator.assets,
            evaluator.shape_config,
            evaluator.solver_config,
            evaluator.objective_config,
            device=evaluator.device,
            viewer=self.viewer,
            use_cuda_graph=False,
        )

    def close(self) -> None:
        self.evaluator.close()
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def render(self, event: RolloutReplayEvent) -> tuple[int, ...]:
        if not event.hypotheses:
            raise ValueError("Cannot replay an empty hypothesis list")
        if not np.isfinite(event.duration) or event.duration <= 0.0:
            raise ValueError("Rollout replay duration must be finite and positive")
        ranked = sorted(
            range(len(event.hypotheses)),
            key=lambda index: (
                -self._score(event.snapshots[index]),
                index,
            ),
        )[: self.config.rollout_top_k]
        prepared = self.evaluator.prepare_batch(
            [event.hypotheses[index] for index in ranked],
            event.simulated_objects,
            kinematic_objects=event.kinematic_objects,
        )
        batch = prepared.batch
        selected = [ranked[index] for index in prepared.slot_to_input]
        self._label_worlds(batch, event, selected)
        self._configure_grid(len(selected))
        self._render_batch(batch, event, selected)
        return tuple(selected)

    @staticmethod
    def _score(snapshot: PhysicsSnapshot | None) -> float:
        if snapshot is None or not np.isfinite(snapshot.quality):
            return -math.inf
        return float(snapshot.quality)

    def _configure_grid(self, world_count: int) -> None:
        spacing = 0.5
        self.viewer.set_world_offsets(wp.vec3(spacing, spacing, 0.0))
        side = math.ceil(math.sqrt(world_count))
        camera_distance = max(0.9, 0.48 * spacing * side + 0.7)
        self.viewer.set_camera(
            wp.vec3(camera_distance, -camera_distance, 0.7 * camera_distance),
            -25.0,
            135.0,
        )

    @staticmethod
    def _label_worlds(
        batch: Any, event: RolloutReplayEvent, selected: Sequence[int]
    ) -> None:
        for slot, (body_ids, candidate_index) in enumerate(
            zip(batch.body_ids, selected)
        ):
            snapshot = event.snapshots[candidate_index]
            quality = 0.0 if snapshot is None else snapshot.quality
            for body_id in body_ids:
                object_name = batch.model.body_label[int(body_id)].rsplit("/", 1)[-1]
                batch.model.body_label[int(body_id)] = (
                    f"slot_{slot:02d}/{event.labels[candidate_index]}/"
                    f"q_{quality:.3f}/{object_name}"
                )

    def _render_batch(
        self,
        batch: Any,
        event: RolloutReplayEvent,
        selected: Sequence[int],
    ) -> None:
        import cv2

        dt = self.evaluator.solver_config.dt
        total_steps = max(1, math.ceil(event.duration / dt))
        frame_count = max(2, math.ceil(total_steps * dt * self.config.video_fps) + 1)
        capture_steps = np.rint(np.linspace(0, total_steps, frame_count)).astype(
            np.int64
        )
        output = event.output_path.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f"{output.stem}.tmp{output.suffix}")
        temporary.unlink(missing_ok=True)
        writer = None
        completed_steps = 0
        try:
            for target_step in capture_steps:
                step_count = int(target_step) - completed_steps
                if step_count:
                    self.evaluator.simulate(batch, steps=step_count)
                    completed_steps += step_count
                self.viewer.begin_frame(completed_steps * dt)
                self.viewer.log_state(batch.state_in)
                self.viewer.end_frame()
                if not self.viewer.is_running():
                    raise RuntimeError("ViewerGL closed during geometry rollout replay")
                rgb = np.asarray(self.viewer.get_frame().numpy())[:, :, :3]
                frame = self._annotate_frame(
                    np.ascontiguousarray(rgb[:, :, ::-1]),
                    event,
                    selected,
                    completed_steps * dt,
                )
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(
                        str(temporary),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(self.config.video_fps),
                        (width, height),
                    )
                    if not writer.isOpened():
                        writer.release()
                        writer = None
                        raise RuntimeError(f"Could not open MP4 writer: {temporary}")
                writer.write(frame)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()
        if not temporary.is_file():
            raise RuntimeError("ViewerGL did not produce a rollout video")
        temporary.replace(output)

    @staticmethod
    def _annotate_frame(
        bgr: np.ndarray,
        event: RolloutReplayEvent,
        selected: Sequence[int],
        time_value: float,
    ) -> np.ndarray:
        import cv2

        per_line = 4
        line_count = math.ceil(len(selected) / per_line)
        banner_height = 35 + 22 * line_count
        output = np.zeros(
            (bgr.shape[0] + banner_height, bgr.shape[1], 3), dtype=np.uint8
        )
        output[:banner_height] = (28, 28, 31)
        output[banner_height:] = bgr
        cv2.putText(
            output,
            f"{event.title}  replay t={time_value:5.2f}s",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        width_per_label = max(180, bgr.shape[1] // per_line)
        for slot, candidate_index in enumerate(selected):
            snapshot = event.snapshots[candidate_index]
            quality = 0.0 if snapshot is None else snapshot.quality
            row, column = divmod(slot, per_line)
            cv2.putText(
                output,
                f"slot {slot}: {event.labels[candidate_index]} q={quality:.3f}",
                (12 + column * width_per_label, 49 + row * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (75, 205, 105) if quality > 0.0 else (90, 100, 235),
                1,
                cv2.LINE_AA,
            )
        return output


class GeometryVisualizationManager:
    """Write exact inputs, hypothesis grids, and deferred rollout replays."""

    def __init__(
        self,
        evaluator: NewtonBatchEvaluator,
        config: DatasetVisualizationConfig,
        output_dir: str | Path,
    ) -> None:
        self.evaluator = evaluator
        self.config = config
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.manifest_path = self.output_dir / "visualization_manifest.jsonl"
        self.entries: dict[str, dict[str, Any]] = {}
        self.pending: list[RolloutReplayEvent] = []
        self._renderer: GeometryRolloutVideoRenderer | None = None
        print(
            f"[visualization] enabled={config.enabled}, images={config.hypotheses}, "
            f"anchors={config.transferred_anchors}, "
            f"dge_videos={config.every_dge_round}, final_videos={config.final_validation}",
            flush=True,
        )

    def record_anchors(
        self, *, stage_name, group_id, clusters, source_meshes, target_meshes,
        reference_poses,
    ) -> None:
        """Use the standalone Pose Transfer renderer, independently of grids/videos."""
        if not self.config.enabled or not self.config.transferred_anchors or not clusters:
            return
        event_id = f"{stage_name}:anchors:{group_id}"
        output = (
            self.output_dir / _slug(stage_name, limit=36) / "anchors"
            / _slug(group_id) / "transferred_contact_anchors.png"
        )
        entry = {
            "event_id": event_id, "stage": stage_name, "phase": "anchors",
            "group_id": group_id, "image": str(output),
            "data": str(output.with_suffix(".json")),
            "image_status": "failed", "video": None, "video_status": "disabled",
        }
        try:
            render_transferred_contact_anchors(
                output, f"{stage_name} / {group_id}", clusters,
                source_meshes, target_meshes, reference_poses,
                PoseTransferVisualizationConfig(
                    figure_dpi=self.config.figure_dpi,
                    mesh_face_limit=self.config.mesh_face_limit,
                ),
            )
            entry["image_status"] = "complete"
        except Exception as exc:
            entry["image_error"] = f"{type(exc).__name__}: {exc}"
            print(f"[visualization] Anchor rendering failed: {entry['image_error']}", flush=True)
            if self.config.strict:
                raise
        finally:
            self.entries[event_id] = entry
            self._write_manifest()

    def record(
        self,
        *,
        stage_name: str,
        phase: str,
        group_id: str,
        iteration: int,
        hypotheses: Sequence[WorldHypothesis],
        meshes: Mapping[str, TopologyMesh],
        snapshots: Sequence[PhysicsSnapshot | None] | None = None,
        lineages: Sequence[BranchLineage | None] | None = None,
        simulated_objects: Sequence[str] = (),
        kinematic_objects: Sequence[str] = (),
        duration: float | None = None,
        queue_rollout: bool = False,
    ) -> str | None:
        if not self.config.enabled or not hypotheses:
            return None
        # Each physics phase controls its own replay; optimizer events have no video.
        record_video = queue_rollout and (
            (phase == "dge" and self.config.every_dge_round)
            or (phase == "final_validation" and self.config.final_validation)
        )
        count = len(hypotheses)
        if snapshots is None:
            snapshots = [None] * count
        if lineages is None:
            lineages = [None] * count
        if len(snapshots) != count or len(lineages) != count:
            raise ValueError("Visualization metadata must match hypothesis count")
        event_id = f"{stage_name}:{phase}:{group_id}:{iteration:04d}"
        event_dir = (
            self.output_dir
            / _slug(stage_name, limit=36)
            / _slug(phase, limit=28)
            / _slug(f"{group_id}-iteration-{iteration:04d}")
        )
        data_path = event_dir / "hypotheses.json"
        image_path = event_dir / "hypotheses.png"
        video_path = event_dir / "rollout.mp4"
        labels = tuple(f"H{index:02d}" for index in range(count))
        title = f"{stage_name} / {phase} / {group_id} / iteration {iteration}"
        event_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "event_id": event_id,
            "stage": stage_name,
            "phase": phase,
            "group_id": group_id,
            "iteration": iteration,
            "hypothesis_count": count,
            "simulated_objects": list(simulated_objects),
            "kinematic_objects": list(kinematic_objects),
            "rollout_duration": duration,
            "candidates": [
                {
                    "candidate_index": index,
                    "label": labels[index],
                    "hypothesis": hypothesis_poses_to_dict(hypothesis),
                    "physics": (
                        None if snapshots[index] is None else snapshots[index].to_dict()
                    ),
                    "lineage": (
                        None if lineages[index] is None else lineages[index].to_dict()
                    ),
                }
                for index, hypothesis in enumerate(
                    hypotheses[: self.config.hypothesis_top_k]
                )
            ],
        }
        data_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        entry = {
            "event_id": event_id,
            "stage": stage_name,
            "phase": phase,
            "group_id": group_id,
            "iteration": iteration,
            "hypothesis_count": count,
            "data": str(data_path),
            "image": str(image_path) if self.config.hypotheses else None,
            "video": str(video_path) if record_video else None,
            "image_status": "disabled",
            "video_status": "queued" if record_video else "disabled",
        }
        if self.config.hypotheses:
            try:
                render_geometry_hypothesis_grid(
                    image_path,
                    title,
                    hypotheses,
                    meshes,
                    self.config,
                    snapshots=snapshots,
                    labels=labels,
                )
                entry["image_status"] = "complete"
            except Exception as exc:
                entry["image_status"] = "failed"
                entry["image_error"] = f"{type(exc).__name__}: {exc}"
                if self.config.strict:
                    raise
        self.entries[event_id] = entry
        # Replays are deferred until sampling releases its GPU topology cache.
        if record_video:
            if video_path.is_file():
                entry["video_status"] = "complete"
            else:
                self.pending.append(
                    RolloutReplayEvent(
                        event_id=event_id,
                        title=title,
                        output_path=video_path,
                        hypotheses=tuple(value.copy() for value in hypotheses),
                        snapshots=tuple(snapshots),
                        labels=labels,
                        simulated_objects=tuple(simulated_objects),
                        kinematic_objects=tuple(kinematic_objects),
                        duration=float(duration or 0.0),
                    )
                )
        self._write_manifest()
        return event_id

    def flush_rollouts(self) -> None:
        if not self.pending:
            return
        print(f"[visualization] Rendering {len(self.pending)} rollout videos...", flush=True)
        if self._renderer is None:
            try:
                self._renderer = GeometryRolloutVideoRenderer(
                    self.evaluator, self.config
                )
            except Exception as exc:
                pending, self.pending = self.pending, []
                for event in pending:
                    entry = self.entries[event.event_id]
                    entry["video_status"] = "failed"
                    entry["video_error"] = f"{type(exc).__name__}: {exc}"
                self._write_manifest()
                print(
                    f"[visualization] Video renderer failed: {type(exc).__name__}: {exc}. "
                    f"Details: {self.manifest_path}",
                    flush=True,
                )
                if self.config.strict:
                    raise
                return
        pending, self.pending = self.pending, []
        for event in pending:
            entry = self.entries[event.event_id]
            try:
                selected = self._renderer.render(event)
                entry["video_status"] = "complete"
                entry["rollout_candidate_indices"] = list(selected)
                event.output_path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "event_id": event.event_id,
                            "video": str(event.output_path),
                            "duration": event.duration,
                            "video_fps": self.config.video_fps,
                            "candidate_indices": list(selected),
                            "note": (
                                "Read-only replay; settled poses are not written "
                                "back to dataset candidates."
                            ),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception as exc:
                entry["video_status"] = "failed"
                entry["video_error"] = f"{type(exc).__name__}: {exc}"
                if self.config.strict:
                    self._write_manifest()
                    raise
            self._write_manifest()
        failed = [self.entries[event.event_id] for event in pending
                  if self.entries[event.event_id]["video_status"] == "failed"]
        print(
            f"[visualization] Videos complete: saved={len(pending) - len(failed)}, "
            f"failed={len(failed)}. Paths/status: {self.manifest_path}",
            flush=True,
        )
        if failed:
            print(f"[visualization] First video error: {failed[0]['video_error']}", flush=True)

    @property
    def has_pending_rollouts(self) -> bool:
        return bool(self.pending)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _write_manifest(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.manifest_path.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for entry in self.entries.values():
                stream.write(json.dumps(entry) + "\n")
        temporary.replace(self.manifest_path)
