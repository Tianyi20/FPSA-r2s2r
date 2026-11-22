"""Post-iteration hypothesis selection, physics replay, and MP4 rendering."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import warp as wp

from sim_newton_world.src.viewer import LimitedWorldViewerGL

from .core import VisualizationConfig, WorldHypothesis
from .simulation import NewtonBatchEvaluator


@dataclass(frozen=True)
class ReplaySelection:
    hypothesis: WorldHypothesis
    objective: float
    label: str


class HypothesisReplayVisualizer:
    """Render a read-only replay of selected hypotheses after each QD iteration."""

    def __init__(
        self,
        evaluator: NewtonBatchEvaluator,
        config: VisualizationConfig,
        output_dir: str | Path,
    ) -> None:
        if not config.enabled:
            raise ValueError(
                "HypothesisReplayVisualizer requires visualization.enabled"
            )

        self.config = config
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.viewer = LimitedWorldViewerGL(
            headless=config.headless,
            paused=False,
            visible_world_limit=config.top_k,
        )
        # Reuse the exact batch construction and solver settings without attaching
        # rendering to the evaluator used by QD or validation.
        self.evaluator = NewtonBatchEvaluator(
            evaluator.assets,
            evaluator.shape_config,
            evaluator.solver_config,
            evaluator.objective_config,
            device=evaluator.device,
            viewer=self.viewer,
            use_cuda_graph=False,
        )

    def select(
        self,
        *,
        archive: Any,
        records: Mapping[int, Any],
        feedback_hypotheses: Sequence[WorldHypothesis],
        feedback_objectives: Sequence[float],
    ) -> list[ReplaySelection]:
        """Select the configured Top K without mutating QD-owned state."""
        if self.config.source == "archive_top_elites":
            return self._select_archive_elites(archive, records)
        return self._select_feedback_ask(
            feedback_hypotheses, feedback_objectives
        )

    def visualize_iteration(
        self,
        *,
        stage_name: str,
        iteration: int,
        archive: Any,
        records: Mapping[int, Any],
        feedback_hypotheses: Sequence[WorldHypothesis],
        feedback_objectives: Sequence[float],
        simulated_objects: Sequence[str],
        kinematic_objects: Sequence[str] = (),
        duration: float | None = None,
    ) -> Path | None:
        visualization_start = time.perf_counter()
        selections = self.select(
            archive=archive,
            records=records,
            feedback_hypotheses=feedback_hypotheses,
            feedback_objectives=feedback_objectives,
        )
        if not selections:
            print(
                f"[visualization] {stage_name} iteration {iteration}: "
                "no hypotheses selected, "
                f"elapsed={time.perf_counter() - visualization_start:.2f}s",
                flush=True,
            )
            return None

        hypotheses = [selection.hypothesis for selection in selections]
        prepared = self.evaluator.prepare_batch(
            hypotheses,
            tuple(simulated_objects),
            kinematic_objects=kinematic_objects,
        )
        batch = prepared.batch
        slot_selections = [selections[index] for index in prepared.slot_to_input]
        self._label_worlds(batch, slot_selections)
        self._configure_grid(len(selections))

        output_path = (
            self.output_dir / stage_name / f"iteration_{iteration:04d}.mp4"
        )
        rollout_duration = (
            self.evaluator.solver_config.duration
            if duration is None
            else float(duration)
        )
        self._render_replay(batch, rollout_duration, output_path)
        objectives = [selection.objective for selection in selections]
        destination = str(output_path) if self.config.save_video else "viewer"
        visualization_elapsed = time.perf_counter() - visualization_start
        print(
            f"[visualization] {stage_name} iteration {iteration}: "
            f"source={self.config.source}, worlds={len(selections)}, "
            f"objective_range=[{min(objectives):.6f},{max(objectives):.6f}], "
            f"elapsed={visualization_elapsed:.2f}s, output={destination}",
            flush=True,
        )
        return output_path if self.config.save_video else None

    def close(self) -> None:
        self.evaluator.close()
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def _select_archive_elites(
        self, archive: Any, records: Mapping[int, Any]
    ) -> list[ReplaySelection]:
        if archive.empty:
            return []
        data = archive.data(fields=["record_id", "objective"], return_type="dict")
        pairs = sorted(
            zip(data["record_id"], data["objective"]),
            key=lambda item: (-self._sortable_objective(item[1]), int(item[0])),
        )[: self.config.top_k]
        return [
            ReplaySelection(
                hypothesis=records[int(record_id)].sampled_hypothesis.copy(),
                objective=float(objective),
                label=f"record_{int(record_id):06d}",
            )
            for record_id, objective in pairs
        ]

    def _select_feedback_ask(
        self,
        hypotheses: Sequence[WorldHypothesis],
        objectives: Sequence[float],
    ) -> list[ReplaySelection]:
        if len(hypotheses) != len(objectives):
            raise ValueError(
                "Physics feedback hypotheses and objectives must have equal length"
            )
        ranked = sorted(
            range(len(hypotheses)),
            key=lambda index: (-self._sortable_objective(objectives[index]), index),
        )[: self.config.top_k]
        return [
            ReplaySelection(
                hypothesis=hypotheses[index].copy(),
                objective=float(objectives[index]),
                label=f"feedback_ask_{index:06d}",
            )
            for index in ranked
        ]

    @staticmethod
    def _sortable_objective(value: float) -> float:
        objective = float(value)
        return objective if np.isfinite(objective) else -math.inf

    def _configure_grid(self, world_count: int) -> None:
        spacing = 0.5
        self.viewer.set_world_offsets(wp.vec3(spacing, spacing, 0.0))
        side = math.ceil(math.sqrt(world_count))
        camera_distance = max(0.9, 0.48 * spacing * side + 0.7)
        self.viewer.set_camera(
            wp.vec3(
                camera_distance,
                -camera_distance,
                0.7 * camera_distance,
            ),
            -25.0,
            135.0,
        )

    @staticmethod
    def _label_worlds(batch: Any, selections: Sequence[ReplaySelection]) -> None:
        for rank, (body_ids, selection) in enumerate(
            zip(batch.body_ids, selections), start=1
        ):
            for body_id in body_ids:
                object_name = batch.model.body_label[int(body_id)].rsplit("/", 1)[-1]
                batch.model.body_label[int(body_id)] = (
                    f"rank_{rank:03d}/{selection.label}/{object_name}"
                )

    def _render_replay(self, batch: Any, duration: float, output_path: Path) -> None:
        if not np.isfinite(duration) or duration <= 0.0:
            raise ValueError("Visualization duration must be finite and positive")

        dt = self.evaluator.solver_config.dt
        total_steps = max(1, math.ceil(duration / dt))
        simulated_duration = total_steps * dt
        frame_count = max(
            2, math.ceil(simulated_duration * self.config.video_fps) + 1
        )
        capture_steps = np.rint(
            np.linspace(0, total_steps, frame_count)
        ).astype(np.int64)

        writer = None
        temporary_path = output_path.with_name(
            f"{output_path.stem}.tmp{output_path.suffix}"
        )
        if self.config.save_video:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.unlink(missing_ok=True)

        completed_steps = 0
        try:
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
                        raise RuntimeError("ViewerGL closed during hypothesis replay")

                    if self.config.save_video:
                        frame = self.viewer.get_frame().numpy()
                        if writer is None:
                            writer = self._open_video_writer(temporary_path, frame)
                        writer.write(np.ascontiguousarray(frame[:, :, ::-1]))
            finally:
                if writer is not None:
                    writer.release()
        except BaseException:
            if self.config.save_video:
                temporary_path.unlink(missing_ok=True)
            raise

        if self.config.save_video:
            if writer is None:
                raise RuntimeError("ViewerGL did not produce any video frames")
            temporary_path.replace(output_path)

    def _open_video_writer(self, path: Path, frame: np.ndarray):
        import cv2

        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(self.config.video_fps),
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Could not open MP4 writer: {path}")
        return writer
