"""Scene-graph-guided Multi-Emitter MAP-Elites sampling."""

from __future__ import annotations

import gc
import json
import math
import random
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import warp as wp
from ribs.archives import GridArchive
from ribs.emitters import EvolutionStrategyEmitter, IsoLineEmitter
from ribs.schedulers import BanditScheduler

from .HypothesisReplayVisualizer import HypothesisReplayVisualizer
from .archive_compression import (
    ArchiveCompressionConfig,
    RelativePoseEdge,
    derive_relative_pose_edges,
    select_pose_representatives,
)
from .PhysicsFeedbackEmitter import PhysicsFeedbackEmitter
from .PhysicsFeedbackManager import PhysicsFeedbackManager
from .core import (
    PLANE,
    ContactConstraints,
    DescriptorEntry,
    DiversityConfig,
    GeometryProvider,
    HypothesisCodec,
    IdentityGeometryProvider,
    MeshCatalog,
    MeshConfig,
    MotionObjectiveConfig,
    PoseDescriptor,
    QDConfig,
    SceneGraphPlan,
    SearchBounds,
    ShapeConfig,
    SolverConfig,
    StagePlan,
    ValidationConfig,
    VisualizationConfig,
    WorldHypothesis,
)
from .simulation import BatchEvaluation, NewtonBatchEvaluator, ValidationResult


def _array_stats(values: np.ndarray) -> str:
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    shape = "x".join(map(str, array.shape)) or "scalar"
    if finite.size == 0:
        return f"shape={shape}, finite=0/{array.size}, range=[nan,nan]"
    return (
        f"shape={shape}, finite={finite.size}/{array.size}, "
        f"range=[{finite.min():.6g},{finite.max():.6g}], "
        f"p50={np.percentile(finite, 50):.6g}, "
        f"p90={np.percentile(finite, 90):.6g}"
    )


@dataclass
class EvaluationRecord:
    record_id: int
    stage_name: str
    solution: np.ndarray
    quality: float
    measures: np.ndarray
    motion_cost: float
    drift_cost: float
    max_penetration: float
    linear_terms: dict[str, float]
    angular_terms: dict[str, float]
    terminal_required_contacts: dict[str, bool]
    forbidden_contact_detected: bool
    position_drifts: dict[str, float]
    rotation_drifts_deg: dict[str, float]
    drift_terms: dict[str, float]
    sampled_hypothesis: WorldHypothesis
    settled_poses: dict[str, np.ndarray]

    def settled_hypothesis(self) -> WorldHypothesis:
        hypothesis = self.sampled_hypothesis.copy()
        hypothesis.poses.update(
            {name: pose.copy() for name, pose in self.settled_poses.items()}
        )
        return hypothesis

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "stage": self.stage_name,
            "solution": self.solution.tolist(),
            "quality": self.quality,
            "measures": self.measures.tolist(),
            "motion_cost": self.motion_cost,
            "drift_cost": self.drift_cost,
            "max_penetration": self.max_penetration,
            "linear_terms": self.linear_terms,
            "angular_terms": self.angular_terms,
            "terminal_required_contacts": self.terminal_required_contacts,
            "forbidden_contact_detected": self.forbidden_contact_detected,
            "position_drifts": self.position_drifts,
            "rotation_drifts_deg": self.rotation_drifts_deg,
            "drift_terms": self.drift_terms,
            "sampled": _hypothesis_to_dict(self.sampled_hypothesis),
            "settled_poses": {
                name: pose.tolist() for name, pose in self.settled_poses.items()
            },
        }


@dataclass(frozen=True)
class StageResult:
    plan: StagePlan
    archive: GridArchive
    record_ids: tuple[int, ...]
    reference_poses: dict[str, np.ndarray]
    reference_record_id: int | None


@dataclass(frozen=True)
class CompositeRecord:
    composite_id: int
    stage_record_ids: tuple[int, ...]
    hypothesis: WorldHypothesis

    def to_dict(self) -> dict[str, Any]:
        return {
            "composite_id": self.composite_id,
            "stage_record_ids": list(self.stage_record_ids),
            **{f"stage_{index + 1}_record_id": record_id
               for index, record_id in enumerate(self.stage_record_ids)},
            "hypothesis": _hypothesis_to_dict(self.hypothesis),
        }


class QD_Sampling:
    """Build sequentially referenced stage archives, compose, then validate."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        repository: str | Path | None = None,
        viewer=None,
        geometry_provider: GeometryProvider | None = None,
        visualization_output_dir: str | Path | None = None,
    ):
        self.config = config
        self.repository = (
            Path(repository).resolve()
            if repository is not None
            else Path(__file__).resolve().parents[2]
        )
        self.device = wp.get_device(str(config.get("device", "cuda:0")))
        if not self.device.is_cuda:
            raise RuntimeError(
                f"Initial archive sampling requires Newton CUDA, got {self.device}"
            )

        self.mesh_config = MeshConfig.from_mapping(
            config["meshes"], repository=self.repository
        )
        self.shape_config = ShapeConfig.from_mapping(config.get("shape", {}))
        self.solver_config = SolverConfig.from_mapping(config.get("simulation", {}))
        self.objective_config = MotionObjectiveConfig.from_mapping(
            config.get("objective", {})
        )
        self.qd_config = QDConfig.from_mapping(config.get("qd", {}))
        self.validation_config = ValidationConfig.from_mapping(
            config.get("validation", {})
        )
        self.visualization_config = VisualizationConfig.from_mapping(
            config.get("visualization", {})
        )
        if (
            self.visualization_config.enabled
            and self.visualization_config.source == "physics_feedback_ask"
            and not self.qd_config.physics_feedback.enabled
        ):
            raise ValueError(
                "visualization.source=physics_feedback_ask requires "
                "qd.physics_feedback.enabled"
            )
        self.visualization_output_dir = (
            Path(visualization_output_dir).expanduser().resolve()
            if visualization_output_dir is not None
            else self.repository / "outputs/initial_archive/visualization"
        )
        self.rng = np.random.default_rng(self.qd_config.seed)

        graph_config = config["scene_graph"]
        self.scene_graph = SceneGraphPlan(
            self._repository_path(graph_config["optimization_plan_path"]),
            relations_path=(self._repository_path(graph_config["relations_path"])
                            if graph_config.get("relations_path") else None),
            touch_policy=graph_config.get("touch_policy", "strong"),
            required_contact_pairs=graph_config.get("required_contact_pairs", ()),
        )
        self.object_names = self.scene_graph.object_names
        search_config = config.get("search", {})
        if "optimize_com_offset" in search_config:
            warnings.warn(
                "search.optimize_com_offset is obsolete and will be ignored; "
                "hypotheses now optimize pose only",
                UserWarning,
                stacklevel=2,
            )
        self.bounds = self._load_bounds(search_config)
        self.diversity_config = DiversityConfig.from_mapping(
            config.get("diversity", {})
        )

        mesh_start = time.perf_counter()
        # Keep mesh vertices object-local with the configured nominal world pose.
        base_assets = MeshCatalog(self.mesh_config).load(self.object_names)
        print(
            f"[mesh_preprocessing] pose_source={self.mesh_config.pose_source} (newton_world), "
            "collision=mujoco/coacd, inertia=watertight/coacd, "
            f"objects={len(base_assets)}, elapsed="
            f"{time.perf_counter() - mesh_start:.3f}s",
            flush=True,
        )
        provider = geometry_provider or IdentityGeometryProvider()
        self.assets = dict(
            provider.prepare(
                base_assets,
                scene_graph=self.scene_graph,
                phase="initial_archive",
            )
        )
        self.evaluator = NewtonBatchEvaluator(
            self.assets,
            self.shape_config,
            self.solver_config,
            self.objective_config,
            device=self.device,
            viewer=viewer,
        )
        self.records: dict[int, EvaluationRecord] = {}
        self.stage_results: list[StageResult] = []
        self.composites: dict[int, CompositeRecord] = {}
        self.validation_results: dict[int, ValidationResult] = {}
        self.validated_composite_ids: list[int] = []
        self.grouped_validation: list[dict[str, Any]] = []
        self._next_record_id = 0
        self._visualizer: HypothesisReplayVisualizer | None = None

    def sample(self) -> list[WorldHypothesis]:
        """Run graph stages, carrying the best settled parent into the next stage."""
        self.records.clear()
        self.stage_results.clear()
        self.composites.clear()
        self.validation_results.clear()
        self.validated_composite_ids.clear()
        self.grouped_validation.clear()
        self._next_record_id = 0

        try:
            if self.visualization_config.enabled:
                self._visualizer = HypothesisReplayVisualizer(
                    self.evaluator,
                    self.visualization_config,
                    self.visualization_output_dir,
                )
            for plan in self.scene_graph.stages:
                reference_poses, reference_record_id = self._stage_reference_poses(plan)
                result = self._sample_stage(
                    plan,
                    reference_poses,
                    reference_record_id,
                )
                self.stage_results.append(result)
                if not self._elite_records(result.archive):
                    raise RuntimeError(f"{plan.name} produced no archive elites")
                # The next stage has a different topology and may need nearly
                # the whole GPU. Retire the completed stage's solver and pool
                # before allocating the next full-iteration batch.
                self.evaluator.release_gpu_memory()
        finally:
            if self._visualizer is not None:
                self._visualizer.close()
                self._visualizer = None

        if self.validation_config.enabled and self.validation_config.composition_strategy == "grouped":
            self._validate_grouped_composites()
        else:
            self._compose_stage_elites()
            if self.validation_config.enabled:
                self._validate_composites()
            else:
                self.validated_composite_ids = list(self.composites)
        return self.return_hypotheses(validated=True)

    def return_hypotheses(self, *, validated: bool = True) -> list[WorldHypothesis]:
        if not self.stage_results:
            return []
        composite_ids = (
            self.validated_composite_ids if validated else list(self.composites)
        )
        return [self.composites[value].hypothesis.copy() for value in composite_ids]

    def save(self, output_dir: str | Path) -> Path:
        """Persist raw stage archives, full candidate ledger, and validation output."""
        if not self.stage_results:
            raise RuntimeError("sample() must be called before save()")
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        for stage in self.stage_results:
            data = stage.archive.data(return_type="dict")
            np.savez_compressed(
                output / f"{stage.plan.name}_raw_archive.npz",
                **{name: np.asarray(values) for name, values in data.items()},
            )

        with (output / "candidate_ledger.jsonl").open("w", encoding="utf-8") as stream:
            for record_id in sorted(self.records):
                stream.write(json.dumps(self.records[record_id].to_dict()) + "\n")

        with (output / "composite_ledger.jsonl").open("w", encoding="utf-8") as stream:
            for composite_id in sorted(self.composites):
                stream.write(json.dumps(self.composites[composite_id].to_dict()) + "\n")

        validation_payload = {
            "enabled": self.validation_config.enabled,
            "quality_threshold": self.validation_config.quality_threshold,
            "stage_elite_counts": [
                len(self._elite_records(stage.archive)) for stage in self.stage_results
            ],
            "composite_count": len(self.composites),
            "validated_count": len(self.validated_composite_ids),
            "composition_strategy": self.validation_config.composition_strategy,
            "groups": self.grouped_validation,
            "records": {
                str(composite_id): result.to_dict()
                for composite_id, result in self.validation_results.items()
            },
        }
        (output / "physics_validation.json").write_text(
            json.dumps(validation_payload, indent=2), encoding="utf-8"
        )
        validated_payload = [
            {
                **self.composites[composite_id].to_dict(),
                "validation": (
                    self.validation_results[composite_id].to_dict()
                    if composite_id in self.validation_results
                    else None
                ),
            }
            for composite_id in self.validated_composite_ids
        ]
        (output / "validated_initial_archive.json").write_text(
            json.dumps(validated_payload, indent=2), encoding="utf-8"
        )
        mesh_manifest = {
            "source": ("pose_optimization/optimized_params.npz"
                       if self.mesh_config.pose_source == "optimized" else "params.npz"),
            "pose_source": self.mesh_config.pose_source,
            "collision": "mujoco/coacd",
            "objects": {
                name: {
                    "source_path": asset.source_path,
                    "parameter_path": asset.parameter_path,
                    "coacd_path": asset.coacd_path,
                    "convex_part_count": len(asset.convex_parts),
                    "nominal_pose": asset.nominal_pose.tolist(),
                    "scale": asset.scale.tolist(),
                    "translation": asset.translation.tolist(),
                    "rotation_wxyz": asset.rotation_wxyz.tolist(),
                    "pose_frame": asset.pose_frame,
                    "local_frame_convention": asset.local_frame_convention,
                    "world_reconstruction_error": asset.world_reconstruction_error,
                    "extents": asset.extents.tolist(),
                    "mass": asset.mass * self.shape_config.density,
                    "com": asset.com.tolist(),
                    "inertia": (asset.inertia * self.shape_config.density).tolist(),
                }
                for name, asset in self.assets.items()
            },
        }
        (output / "mesh_manifest.json").write_text(
            json.dumps(mesh_manifest, indent=2), encoding="utf-8"
        )
        (output / "run_config.json").write_text(
            json.dumps(self.config, indent=2, default=str), encoding="utf-8"
        )
        stage_references = [
            {
                "stage": stage.plan.name,
                "source_record_id": stage.reference_record_id,
                "poses": {
                    name: pose.tolist() for name, pose in stage.reference_poses.items()
                },
            }
            for stage in self.stage_results
        ]
        (output / "stage_references.json").write_text(
            json.dumps(stage_references, indent=2), encoding="utf-8"
        )
        if self.visualization_config.archive_heatmaps:
            from .archive_heatmaps import plot_archive_heatmaps

            for stage in self.stage_results:
                stage_number = stage.plan.index + 1
                plot_archive_heatmaps(
                    stage.archive,
                    output
                    / "visualization"
                    / f"stage_{stage_number}"
                    / "archive_heatmaps.png",
                    title=f"Stage {stage_number} archive quality",
                )
        if self.visualization_config.quality_landscape:
            # Keep landscape analysis downstream of persistence: it consumes the
            # same complete ledger as offline re-runs and never changes QD state.
            from .quality_landscape import (
                QualityLandscapeSettings,
                generate_quality_landscapes,
            )

            generate_quality_landscapes(
                output,
                output_dir=output / "visualization",
                repository=self.repository,
                settings=QualityLandscapeSettings(
                    grid_size=self.visualization_config.landscape_grid_size,
                    bandwidth_bins=(
                        self.visualization_config.landscape_bandwidth_bins
                    ),
                    min_density=self.visualization_config.landscape_min_density,
                    export_png=self.visualization_config.landscape_export_png,
                ),
            )
        return output

    def _sample_stage(
        self,
        plan: StagePlan,
        reference_poses: Mapping[str, np.ndarray],
        reference_record_id: int | None,
    ) -> StageResult:
        codec = HypothesisCodec(
            plan,
            self.assets,
            self.bounds,
            reference_poses=reference_poses,
        )
        descriptor_entries = self._descriptor_for_stage(plan)
        descriptor_diversity = self._diversity_for_stage(plan, self.diversity_config)
        descriptor = PoseDescriptor(
            descriptor_entries,
            self.assets,
            self.bounds,
            descriptor_diversity,
            reference_poses=reference_poses,
        )
        expected_measure_dim = (
            len(descriptor_entries) * descriptor_diversity.dimensions_per_object
        )
        if descriptor.dimension != expected_measure_dim:
            raise RuntimeError(
                f"{plan.name}: descriptor dimension {descriptor.dimension} does not "
                f"match {len(descriptor_entries)} descriptor objects x "
                f"{descriptor_diversity.dimensions_per_object} diversity dimensions"
            )
        archive = GridArchive(
            solution_dim=codec.solution_dim,
            dims=_balanced_grid_dims(self.qd_config.grid_cells, descriptor.dimension),
            ranges=[(-1.0, 1.0)] * descriptor.dimension,
            seed=self.qd_config.seed + 101 * plan.index,
            extra_fields={"record_id": ((), np.int64)},
        )
        emitter_count = (
            self.qd_config.single_object_emitters
            if len(plan.unit) == 1
            else self.qd_config.multi_object_emitters
        )
        emitters = []
        physics_emitters: list[PhysicsFeedbackEmitter] = []
        feedback_manager = PhysicsFeedbackManager(codec.solution_dim)
        bounds = [(-1.0, 1.0)] * codec.solution_dim
        strategies = ["obj", "2imp", "2rd", "iso_line"]
        if self.qd_config.physics_feedback.enabled:
            strategies.append("physics_feedback")
        for emitter_id in range(emitter_count):
            x0 = np.zeros(codec.solution_dim, dtype=np.float64)
            if emitter_id:
                x0 = self.rng.uniform(
                    -self.qd_config.x0_spread,
                    self.qd_config.x0_spread,
                    codec.solution_dim,
                )
            emitter_kwargs = {
                "archive": archive,
                "x0": x0,
                "bounds": bounds,
                "batch_size": self.qd_config.emitter_batch_size,
                "seed": self.qd_config.seed + plan.index * 1000 + emitter_id,
            }
            strategy = strategies[emitter_id % len(strategies)]
            if strategy == "physics_feedback":
                feedback = self.qd_config.physics_feedback
                emitter = PhysicsFeedbackEmitter(
                    archive,
                    manager=feedback_manager,
                    bounds=bounds,
                    sigma=feedback.sigma,
                    bound_slack=feedback.bound_slack,
                    seed=self.qd_config.seed + plan.index * 1000 + emitter_id,
                )
                physics_emitters.append(emitter)
            elif strategy == "iso_line":
                emitter = IsoLineEmitter(
                    iso_sigma=self.qd_config.iso_sigma,
                    line_sigma=self.qd_config.line_sigma,
                    **emitter_kwargs,
                )
            else:
                emitter = _make_es_emitter(
                    sigma0=self.qd_config.es_sigma0,
                    ranker=strategy,
                    **emitter_kwargs,
                )
            emitters.append(emitter)
        scheduler = BanditScheduler(
            archive,
            emitters,
            num_active=emitter_count,
            reselect="all",
        )
        stage_record_ids = []
        simulated_objects = self._simulated_objects(plan)
        contact_constraints = plan.contact_constraints((*simulated_objects, PLANE))
        objective_objects = tuple(plan.unit)
        kinematic_objects = self._kinematic_objects(plan)
        print(
            f"[{plan.name}] optimized_objects={len(plan.unit)}, "
            f"diversity_objects="
            f"{','.join(entry.object_name for entry in descriptor_entries)}, "
            f"solution_dim={codec.solution_dim}, measure_dim={descriptor.dimension}, "
            f"reference_record={reference_record_id}, "
            f"worlds_per_iteration="
            f"{sum(emitter.batch_size for emitter in emitters)}",
            flush=True,
        )
        early_stop = self.qd_config.early_stop
        best_top_quality_sum = -np.inf
        iterations_without_improvement = 0

        for iteration in range(self.qd_config.iterations):
            emitter_start = time.perf_counter()
            solutions = np.asarray(scheduler.ask())
            feedback_candidate_indices = self._physics_feedback_candidate_indices(
                emitters, len(solutions)
            )
            emitter_elapsed = time.perf_counter() - emitter_start
            hypotheses = []
            measures = []
            for solution in solutions:
                # decode solutions to hypotheses
                hypothesis = codec.decode(solution)
                hypotheses.append(hypothesis)
                measures.append(descriptor.measure(hypothesis))

            measures_array = np.asarray(measures, dtype=np.float64)
            physics_start = time.perf_counter()
            evaluation = self.evaluator.evaluate(
                hypotheses,
                simulated_objects=simulated_objects,
                objective_objects=objective_objects,
                kinematic_objects=kinematic_objects,
                required_contact_pairs=contact_constraints.required,
                forbidden_contact_pairs=contact_constraints.forbidden,
            )
            physics_elapsed = time.perf_counter() - physics_start
            self._print_objective_diagnostics(evaluation, objective_objects)
            record_ids = np.empty(len(solutions), dtype=np.int64)
            for index, (solution, hypothesis) in enumerate(zip(solutions, hypotheses)):
                record_id = self._next_record_id
                self._next_record_id += 1
                record_ids[index] = record_id
                record = EvaluationRecord(
                    record_id=record_id,
                    stage_name=plan.name,
                    solution=np.asarray(solution, dtype=np.float64).copy(),
                    quality=float(evaluation.qualities[index]),
                    measures=measures_array[index].copy(),
                    motion_cost=float(evaluation.motion_costs[index]),
                    drift_cost=float(evaluation.drift_costs[index]),
                    max_penetration=float(evaluation.max_penetrations[index]),
                    linear_terms={
                        name: float(value)
                        for name, value in zip(
                            objective_objects, evaluation.linear_terms[index]
                        )
                    },
                    angular_terms={
                        name: float(value)
                        for name, value in zip(
                            objective_objects, evaluation.angular_terms[index]
                        )
                    },
                    terminal_required_contacts={
                        f"{child}->{parent}": bool(value)
                        for (child, parent), value in zip(
                            contact_constraints.required,
                            evaluation.terminal_required_contacts[index],
                        )
                    },
                    forbidden_contact_detected=bool(
                        evaluation.forbidden_contact_detected[index]
                    ),
                    position_drifts={
                        name: float(value)
                        for name, value in zip(
                            objective_objects, evaluation.position_drifts[index]
                        )
                    },
                    rotation_drifts_deg={
                        name: float(value)
                        for name, value in zip(
                            objective_objects, evaluation.rotation_drifts_deg[index]
                        )
                    },
                    drift_terms={
                        name: float(value)
                        for name, value in zip(
                            objective_objects, evaluation.drift_terms[index]
                        )
                    },
                    sampled_hypothesis=hypothesis,
                    settled_poses=evaluation.settled_poses[index],
                )
                self.records[record_id] = record
                stage_record_ids.append(record_id)
            scheduler.tell(
                evaluation.qualities,
                measures_array,
                record_id=record_ids,
            )
            if self._visualizer is not None:
                self._visualizer.visualize_iteration(
                    stage_name=f"stage_{plan.index + 1}",
                    iteration=iteration + 1,
                    archive=archive,
                    records=self.records,
                    feedback_hypotheses=[
                        hypotheses[index] for index in feedback_candidate_indices
                    ],
                    feedback_objectives=evaluation.qualities[
                        feedback_candidate_indices
                    ],
                    simulated_objects=simulated_objects,
                    kinematic_objects=kinematic_objects,
                )
            if physics_emitters:
                feedback_solutions, feedback_objectives, feedback_priorities, feedback_stats = (
                    self._collect_physics_feedback(codec, plan, hypotheses, evaluation)
                )
                feedback_manager.update_feedback(
                    feedback_solutions,
                    feedback_objectives,
                    priorities=feedback_priorities,
                )
                print(
                    "[physics_feedback] "
                    f"collected={feedback_stats['collected']} "
                    f"accepted={feedback_stats['accepted']} "
                    f"rejected_nonfinite={feedback_stats['rejected_nonfinite']} "
                    f"pool_size={feedback_manager.pool_size}",
                    flush=True,
                )
            elite_qualities = archive.data("objective")
            ranked_elite_qualities = np.sort(elite_qualities)[::-1]
            top_quality_sum = float(
                np.sum(ranked_elite_qualities[: early_stop.top_k], dtype=np.float64)
            )
            if top_quality_sum >= best_top_quality_sum + early_stop.min_delta:
                best_top_quality_sum = top_quality_sum
                iterations_without_improvement = 0
            else:
                iterations_without_improvement += 1

            print(
                f"[{plan.name}] iteration {iteration + 1}/{self.qd_config.iterations}: "
                f"quality(best/median)={evaluation.qualities.max():.6f}/"
                f"archive_best={np.max(elite_qualities):.6f},/"
                f"archive_mean={np.mean(elite_qualities):.6f},/"
                f"{np.median(evaluation.qualities):.6f}, elites={len(archive)}, "
                f"emitter_elapsed={emitter_elapsed:.4f}s, "
                f"physics_elapsed={physics_elapsed:.2f}s",
                flush=True,
            )
            print(
                f"[{plan.name}] top_10_elites={ranked_elite_qualities[:10].tolist()}",
                flush=True,
            )
            print(
                f"[{plan.name}] top_{early_stop.top_k}_quality_sum={top_quality_sum:.6f}, "
                f"best={best_top_quality_sum:.6f}, "
                f"patience={iterations_without_improvement}/{early_stop.patience}",
                flush=True,
            )
            gc.collect()
            wp.synchronize_device(self.device)
            if (
                early_stop.enabled
                and iteration + 1 >= early_stop.min_iterations
                and len(elite_qualities) >= early_stop.top_k
                and np.max(elite_qualities) > early_stop.min_best_quality
                and iterations_without_improvement >= early_stop.patience
            ):
                print(
                    f"[{plan.name}] early stopping at iteration {iteration + 1}: "
                    f"top_{early_stop.top_k}_quality_sum={top_quality_sum:.6f}, "
                    f"best={best_top_quality_sum:.6f}",
                    flush=True,
                )
                break

        return StageResult(
            plan,
            archive,
            tuple(stage_record_ids),
            {name: pose.copy() for name, pose in reference_poses.items()},
            reference_record_id,
        )

    def _collect_physics_feedback(
        self,
        codec: HypothesisCodec,
        plan: StagePlan,
        hypotheses: list[WorldHypothesis],
        evaluation: BatchEvaluation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
        """Rank sampled and settled poses using physical feasibility diagnostics."""
        missing = np.count_nonzero(~evaluation.terminal_required_contacts, axis=1)
        forbidden = np.count_nonzero(evaluation.terminal_forbidden_contacts, axis=1)
        penetration_excess = np.maximum(
            0.0, evaluation.max_penetrations - self.objective_config.max_penetration
        )
        cost = evaluation.motion_costs + self.objective_config.drift_weight * evaluation.drift_costs
        # This priority is used exclusively by the feedback pool. The archive
        # and scheduler receive the original hard-constrained quality.
        priorities = np.where(
            evaluation.qualities > 0.0,
            1.0 + evaluation.qualities,
            -(2.5 * missing + 1.5 * forbidden + 300.0 * penetration_excess
              + 0.03 * np.minimum(cost, 50.0)),
        )
        stats = {
            "collected": len(hypotheses),
            "accepted": 0,
            "rejected_nonfinite": 0,
        }
        accepted_solutions = []
        accepted_objectives = []
        accepted_priorities = []

        for index, sampled_hypothesis in enumerate(hypotheses):
            objective = evaluation.qualities[index]
            settled = [evaluation.settled_poses[index][name] for name in plan.unit]
            if not (
                np.isfinite(objective)
                and np.isfinite(priorities[index])
                and all(np.all(np.isfinite(pose)) for pose in settled)
            ):
                stats["rejected_nonfinite"] += 1
                continue

            # Preserve all conditioned objects exactly as sampled and replace only
            # the current stage's optimized poses with their settled transforms.
            settled_hypothesis = sampled_hypothesis.copy()
            for name, pose in zip(plan.unit, settled):
                settled_hypothesis.poses[name] = pose.copy()
            try:
                solution = codec.encode(settled_hypothesis)
                sampled_solution = codec.encode(sampled_hypothesis)
            except (ValueError, np.linalg.LinAlgError):
                stats["rejected_nonfinite"] += 1
                continue
            if not np.all(np.isfinite(solution)) or not np.all(np.isfinite(sampled_solution)):
                stats["rejected_nonfinite"] += 1
                continue

            # Replay both the actual evaluated pose and its settled state
            # (the latter may resolve a launch transient or penetration).
            accepted_solutions.extend((solution, sampled_solution))
            accepted_objectives.extend((float(objective), float(objective)))
            accepted_priorities.extend((priorities[index], priorities[index]))
            stats["accepted"] += 1

        solutions = np.asarray(accepted_solutions, dtype=np.float64).reshape(
            -1, codec.solution_dim
        )
        objectives = np.asarray(accepted_objectives, dtype=np.float64)
        return solutions, objectives, np.asarray(accepted_priorities), stats

    def _print_objective_diagnostics(
        self,
        evaluation: BatchEvaluation,
        objective_objects: tuple[str, ...],
    ) -> None:
        """Print per-iteration objective losses and their physical inputs."""
        linear_scales = np.asarray(
            [self.objective_config.linear_scale(name) for name in objective_objects]
        )
        angular_scales = np.asarray(
            [self.objective_config.angular_scale(name) for name in objective_objects]
        )
        mean_linear_speeds = evaluation.linear_terms * linear_scales[None, :]
        mean_angular_speeds = evaluation.angular_terms * angular_scales[None, :]
        total_losses = (
            evaluation.motion_costs
            + self.objective_config.drift_weight * evaluation.drift_costs
        )

        print(
            "[objective_loss] "
            f"total({_array_stats(total_losses)}) "
            f"formula=motion+{self.objective_config.drift_weight:g}*pose_drift",
            flush=True,
        )
        print(
            "[objective_motion] "
            f"cost({_array_stats(evaluation.motion_costs)}) "
            f"mean_linear_m_s({_array_stats(mean_linear_speeds)}) "
            f"mean_angular_rad_s({_array_stats(mean_angular_speeds)}) "
            f"linear_term({_array_stats(evaluation.linear_terms)}) "
            f"angular_term({_array_stats(evaluation.angular_terms)})",
            flush=True,
        )
        print(
            "[objective_pose_drift] "
            f"cost({_array_stats(evaluation.drift_costs)}) "
            f"position_m({_array_stats(evaluation.position_drifts)}) "
            f"rotation_deg({_array_stats(evaluation.rotation_drifts_deg)}) "
            f"term({_array_stats(evaluation.drift_terms)})",
            flush=True,
        )

    def _append_sampled_node(
        self, prefix: WorldHypothesis, stage: StageResult, record: EvaluationRecord
    ) -> WorldHypothesis:
        """Append a stage's sampled pose in the chosen parent's coordinate frame."""
        hypothesis = prefix.copy()
        source = record.sampled_hypothesis
        parent = self._transport_parent(stage.plan)
        if parent is not None and parent not in hypothesis.poses:
            raise ValueError(f"{stage.plan.name}: conditioning object {parent} is absent from the prefix")
        transport = (
            hypothesis.poses[parent] @ np.linalg.inv(stage.reference_poses[parent])
            if parent is not None else np.eye(4)
        )
        for name in stage.plan.unit:
            hypothesis.poses[name] = transport @ source.poses[name]
        hypothesis.geometries.update(source.geometries)
        return hypothesis

    def _compose_stage_elites(self) -> None:
        """Original Cartesian composition, using only sampled elite poses."""
        limit = self.validation_config.top_k_per_stage
        elite_lists = [
            self._elite_records(stage.archive)[:limit] for stage in self.stage_results
        ]
        counts = [len(elites) for elites in elite_lists]
        total = math.prod(counts)
        budget = self.validation_config.max_composites
        if total > budget:
            rng = random.Random(self.qd_config.seed)
            indices = [0, *sorted(rng.sample(range(1, total), budget - 1))]
        else:
            indices = range(total)
        print(
            f"[composition] stages={len(counts)}, elite_counts={counts}, "
            f"combinations={total}, selected={len(indices)}, pose_source=sampled",
            flush=True,
        )
        for composite_id, index in enumerate(indices):
            digits = []
            for count in reversed(counts):
                index, digit = divmod(index, count)
                digits.append(digit)
            hypothesis = WorldHypothesis(
                poses={name: asset.nominal_pose.copy() for name, asset in self.assets.items()}
            )
            record_ids = []
            for stage, elites, digit in zip(self.stage_results, elite_lists, reversed(digits)):
                record = elites[digit]
                hypothesis = self._append_sampled_node(hypothesis, stage, record)
                record_ids.append(record.record_id)
            self.composites[composite_id] = CompositeRecord(
                composite_id, tuple(record_ids), hypothesis
            )

    def _compress_group(
        self,
        records: list[CompositeRecord],
        results: Mapping[int, ValidationResult],
        stages: list[StageResult],
        active_objects: tuple[str, ...],
    ) -> list[CompositeRecord]:
        """Compress passed prefixes before using them as a node in the next merge."""
        if not records:
            return []
        config = ArchiveCompressionConfig.from_mapping(self.config.get("archive_compression", {}))
        config = replace(config, size_budget=min(config.size_budget, self.validation_config.top_k_per_stage))
        plan = {"steps": [
            {"unit": list(stage.plan.unit), "conditioned_on": list(stage.plan.conditioned_on)}
            for stage in stages
        ]}
        relative_edges = derive_relative_pose_edges(plan)
        # Keep world positioning as well as graph-relative poses. Future nodes
        # can rest on the plane or interact with a different part of this prefix.
        edges = (*relative_edges, *(
            RelativePoseEdge(PLANE, name, "world_anchor") for name in active_objects
        ))
        poses = [{**record.hypothesis.poses, PLANE: np.eye(4)} for record in records]
        indices = select_pose_representatives(
            poses, edges,
            np.asarray([results[record.composite_id].quality for record in records]),
            np.asarray([record.composite_id for record in records], dtype=np.int64),
            config,
        )
        return [records[index] for index in indices]

    def _validate_grouped_composites(self) -> None:
        """Merge a validated prefix with the next node in optimization order."""
        limit = self.validation_config.top_k_per_stage
        full_constraints = self.scene_graph.contact_constraints((*self.object_names, PLANE))
        optimized = {name for stage in self.stage_results for name in stage.plan.unit}
        active = set(self.object_names) - optimized
        fixed_poses = {name: self.assets[name].nominal_pose.copy() for name in active}
        prefixes = [CompositeRecord(0, (), WorldHypothesis(poses=fixed_poses))]
        for stage_index, stage in enumerate(self.stage_results):
            elites = self._elite_records(stage.archive)[:limit]
            active.update(stage.plan.unit)
            active_objects = tuple(name for name in self.object_names if name in active)
            candidates = []
            for prefix in prefixes:
                for elite in elites:
                    hypothesis = self._append_sampled_node(prefix.hypothesis, stage, elite)
                    candidates.append(CompositeRecord(
                        len(candidates), (*prefix.stage_record_ids, elite.record_id), hypothesis
                    ))

            is_final = stage_index == len(self.stage_results) - 1
            # The first node is already a QD archive; the first validation
            # merges it with the second node (or handles a one-node scene).
            if stage_index == 0 and not is_final:
                prefixes = candidates
                continue

            active_with_plane = active | {PLANE}
            constraints = ContactConstraints(
                required=tuple(pair for pair in full_constraints.required if set(pair) <= active_with_plane),
                allowed=tuple(pair for pair in full_constraints.allowed if set(pair) <= active_with_plane),
                forbidden=tuple(pair for pair in full_constraints.forbidden if set(pair) <= active_with_plane),
            )
            objective_objects = (
                active_objects if not is_final or self.validation_config.objective_all_objects
                else stage.plan.unit
            )
            label = f"group_{stage_index + 1}"
            print(
                f"[grouped_validation] {label}: nodes={stage_index + 1}, "
                f"inputs={len(prefixes)}x{len(elites)}, candidates={len(candidates)}",
                flush=True,
            )
            results = self._evaluate_composite_records(
                candidates, active_objects, objective_objects, constraints, label=label
            )
            passed = [record for record in candidates if results[record.composite_id].passed]
            retained = passed if is_final else self._compress_group(
                passed, results, self.stage_results[:stage_index + 1], active_objects
            )
            self.grouped_validation.append({
                "group": label,
                "stages": [item.plan.name for item in self.stage_results[:stage_index + 1]],
                "objects": list(active_objects),
                "input_counts": [len(prefixes), len(elites)],
                "composite_count": len(candidates),
                "validated_count": len(passed),
                "retained_count": len(retained),
                "retained_composite_ids": [record.composite_id for record in retained],
                "records": [
                    {**record.to_dict(), "validation": results[record.composite_id].to_dict()}
                    for record in candidates
                ],
            })
            print(
                f"[grouped_validation] {label}: passed={len(passed)}/{len(candidates)}, "
                f"retained={len(retained)}",
                flush=True,
            )
            if is_final:
                self.composites = {record.composite_id: record for record in candidates}
                self.validation_results = results
                self.validated_composite_ids = [record.composite_id for record in passed]
                return
            if not retained:
                print(f"[grouped_validation] {label}: no validated prefix remains", flush=True)
                return
            prefixes = retained
            self.evaluator.release_gpu_memory()

    def _validate_composites(self) -> None:
        records = list(self.composites.values())
        contact_constraints = self.scene_graph.contact_constraints(
            (*self.object_names, PLANE)
        )
        objective_objects = (
            self.object_names if self.validation_config.objective_all_objects
            else self.stage_results[-1].plan.unit
        )
        self.validation_results = self._evaluate_composite_records(
            records, self.object_names, objective_objects, contact_constraints,
            label="physics_validation"
        )
        self.validated_composite_ids = [
            record.composite_id for record in records
            if self.validation_results[record.composite_id].passed
        ]

    def _evaluate_composite_records(
        self,
        records: list[CompositeRecord],
        simulated_objects: tuple[str, ...],
        objective_objects: tuple[str, ...],
        contact_constraints: ContactConstraints,
        *,
        label: str,
    ) -> dict[int, ValidationResult]:
        batch_size = self.validation_config.batch_size
        groups: dict[str, list[tuple[int, CompositeRecord]]] = {}
        for record_index, record in enumerate(records):
            signature = self.evaluator.geometry_signature(
                record.hypothesis, simulated_objects
            )
            groups.setdefault(signature, []).append((record_index, record))
        ordered_results: list[ValidationResult | None] = [None] * len(records)
        checked = 0
        for group in groups.values():
            for start in range(0, len(group), batch_size):
                indexed_records = group[start : start + batch_size]
                batch_records = [record for _, record in indexed_records]
                evaluation = self.evaluator.evaluate(
                    [record.hypothesis for record in batch_records],
                    simulated_objects=simulated_objects,
                    objective_objects=objective_objects,
                    required_contact_pairs=contact_constraints.required,
                    forbidden_contact_pairs=contact_constraints.forbidden,
                    duration=self.validation_config.duration,
                )
                for batch_index, (record_index, _) in enumerate(indexed_records):
                    ordered_results[record_index] = ValidationResult.from_evaluation(
                        evaluation,
                        batch_index,
                        self.validation_config.quality_threshold,
                    )
                checked += len(indexed_records)
                passed = sum(
                    result is not None and result.passed for result in ordered_results
                )
                print(
                    f"[{label}] {checked}/{len(records)} checked, passed={passed}",
                    flush=True,
                )

        results = {}
        for record, result in zip(records, ordered_results):
            if result is None:
                raise RuntimeError("Validation result was not written back")
            results[record.composite_id] = result
        return results

    def _elite_records(self, archive: GridArchive) -> list[EvaluationRecord]:
        if archive.empty:
            return []
        data = archive.data(fields=["record_id", "objective"], return_type="dict")
        pairs = sorted(
            zip(data["record_id"], data["objective"]),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [self.records[int(record_id)] for record_id, _ in pairs]

    def _stage_reference_poses(
        self, plan: StagePlan
    ) -> tuple[dict[str, np.ndarray], int | None]:
        references = {
            name: asset.nominal_pose.copy() for name, asset in self.assets.items()
        }
        parent = self._transport_parent(plan)
        reference_record_id = None
        for previous in self.stage_results:
            parents = set(plan.conditioned_on).intersection(previous.plan.unit)
            if not parents:
                continue
            source = self._elite_records(previous.archive)[0]
            if source.quality <= 0.0:
                raise RuntimeError(f"{previous.plan.name} has no feasible elite for {plan.name}")
            settled = source.settled_hypothesis()
            for name in parents:
                references[name] = settled.poses[name].copy()
            if parent in parents:
                reference_record_id = source.record_id
        if parent is not None:
            transport = references[parent] @ np.linalg.inv(self.assets[parent].nominal_pose)
            for name in plan.unit:
                references[name] = transport @ self.assets[name].nominal_pose
        return references, reference_record_id

    def _transport_parent(self, plan: StagePlan) -> str | None:
        # Plane is a fixed world constraint. Otherwise use a deterministic
        # conditioning object as the rigid reference for the entire unit.
        return next((name for name in plan.conditioned_on if name != PLANE), None)

    @staticmethod
    def _physics_feedback_candidate_indices(
        emitters: list[Any], solution_count: int
    ) -> np.ndarray:
        """Map scheduler output rows back to PhysicsFeedbackEmitter.ask()."""
        indices = []
        offset = 0
        for emitter in emitters:
            emitted = int(emitter.batch_size)
            if isinstance(emitter, PhysicsFeedbackEmitter):
                indices.extend(range(offset, offset + emitted))
            offset += emitted
        if offset != solution_count:
            raise RuntimeError(
                "Emitter batch sizes do not match BanditScheduler.ask() output"
            )
        return np.asarray(indices, dtype=np.int64)

    def _simulated_objects(self, plan: StagePlan) -> tuple[str, ...]:
        active = set(plan.unit) | {
            name for name in plan.conditioned_on if name in self.object_names
        }
        return tuple(name for name in self.object_names if name in active)

    def _kinematic_objects(self, plan: StagePlan) -> tuple[str, ...]:
        return tuple(
            name for name in plan.conditioned_on if name in self.object_names
        )

    @staticmethod
    def _descriptor_for_stage(plan: StagePlan) -> tuple[DescriptorEntry, ...]:
        # Once objects in a joint unit touch, their poses are coupled. Using one
        # deterministic representative avoids spending archive dimensions on
        # effectively redundant object poses.
        if len(plan.unit) > 1:
            return (DescriptorEntry(plan.unit[0]),)
        return tuple(DescriptorEntry(name) for name in plan.unit)

    @staticmethod
    def _diversity_for_stage(
        plan: StagePlan, configured: DiversityConfig
    ) -> DiversityConfig:
        # Joint-node diversity is deliberately fixed to xyz translation. The
        # user-configured axes continue to apply to single-object stages.
        return DiversityConfig() if len(plan.unit) > 1 else configured

    def _load_bounds(self, search_config: Mapping[str, Any]) -> dict[str, SearchBounds]:
        default = search_config.get("default", {})
        return {
            name: SearchBounds.from_mapping(
                {**default, **search_config.get(name, {})}, name=name
            )
            for name in self.object_names
        }

    def _repository_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return (
            path.resolve() if path.is_absolute() else (self.repository / path).resolve()
        )


def _hypothesis_to_dict(hypothesis: WorldHypothesis) -> dict[str, Any]:
    return {
        "poses": {name: pose.tolist() for name, pose in hypothesis.poses.items()},
    }


def _balanced_grid_dims(cell_count: int, measure_dim: int) -> tuple[int, ...]:
    """Distribute a target number of cells evenly across measure dimensions."""
    factors = []
    remaining = cell_count
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors.append(remaining)

    dims = [1] * measure_dim
    for factor in reversed(factors):
        index = min(range(measure_dim), key=dims.__getitem__)
        dims[index] *= factor
    return tuple(dims)


def _make_es_emitter(**kwargs) -> EvolutionStrategyEmitter:
    """Construct pyribs 0.12 with the project's NumPy 1.26 environment."""
    original_asarray = np.asarray

    def compatible_asarray(value, dtype=None, order=None, *, copy=None, like=None):
        if copy is None:
            return original_asarray(value, dtype=dtype, order=order, like=like)
        return np.array(value, dtype=dtype, order=order, copy=copy, like=like)

    np.asarray = compatible_asarray
    try:
        return EvolutionStrategyEmitter(**kwargs)
    finally:
        np.asarray = original_asarray
