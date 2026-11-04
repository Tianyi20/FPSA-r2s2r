"""Scene-graph-guided CMA-ME sampling for the initial physics archive."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import warp as wp
from ribs.archives import CVTArchive
from ribs.emitters import EvolutionStrategyEmitter
from ribs.schedulers import Scheduler

from .core import (
    OBJECT_NAMES,
    DescriptorEntry,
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
    WorldHypothesis,
)
from .simulation import NewtonBatchEvaluator, ValidationResult


@dataclass
class EvaluationRecord:
    record_id: int
    stage_name: str
    parent_record_id: int
    solution: np.ndarray
    quality: float
    measures: np.ndarray
    motion_cost: float
    linear_terms: dict[str, float]
    angular_terms: dict[str, float]
    sampled_hypothesis: WorldHypothesis
    settled_poses: dict[str, np.ndarray]

    def settled_hypothesis(self) -> WorldHypothesis:
        hypothesis = self.sampled_hypothesis.copy()
        hypothesis.poses.update(
            {name: pose.copy() for name, pose in self.settled_poses.items()}
        )
        hypothesis.parent_record_id = self.record_id
        return hypothesis

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "stage": self.stage_name,
            "parent_record_id": self.parent_record_id,
            "solution": self.solution.tolist(),
            "quality": self.quality,
            "measures": self.measures.tolist(),
            "motion_cost": self.motion_cost,
            "linear_terms": self.linear_terms,
            "angular_terms": self.angular_terms,
            "sampled": _hypothesis_to_dict(self.sampled_hypothesis),
            "settled_poses": {
                name: pose.tolist() for name, pose in self.settled_poses.items()
            },
        }


@dataclass(frozen=True)
class StageResult:
    plan: StagePlan
    archive: CVTArchive
    record_ids: tuple[int, ...]


class QD_Sampling:
    """Build a raw QD archive, then independently validate its final elites."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        repository: str | Path | None = None,
        viewer=None,
        geometry_provider: GeometryProvider | None = None,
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
        self.rng = np.random.default_rng(self.qd_config.seed)

        graph_config = config["scene_graph"]
        self.scene_graph = SceneGraphPlan(
            self._repository_path(graph_config["graph_path"]),
            self._repository_path(graph_config["optimization_plan_path"]),
        )
        self.bounds = self._load_bounds(config.get("search", {}))
        diversity_config = config.get(
            "diversity",
            {
                "relative_poses": [
                    {"object": "manipulated_cup", "reference": "mug_tree"}
                ]
            },
        )
        self.descriptor_entries = tuple(
            DescriptorEntry(
                object_name=str(entry["object"]),
                reference_name=str(entry["reference"]),
            )
            for entry in diversity_config["relative_poses"]
        )

        mesh_start = time.perf_counter()
        base_assets = MeshCatalog(self.mesh_config, device=self.device).load()
        print(
            f"[mesh_preprocessing] source={self.mesh_config.source}, "
            f"collision={self.mesh_config.collision_representation}, "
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
        self.validation_results: dict[int, ValidationResult] = {}
        self.validated_record_ids: list[int] = []
        self._next_record_id = 0

    def sample(self) -> list[WorldHypothesis]:
        """Run graph stages, then return independently validated hypotheses."""
        parent_records: list[EvaluationRecord] = []
        self.records.clear()
        self.stage_results.clear()
        self.validation_results.clear()
        self.validated_record_ids.clear()
        self._next_record_id = 0

        for plan in self.scene_graph.stages:
            result = self._sample_stage(plan, parent_records)
            self.stage_results.append(result)
            parent_records = self._elite_records(result.archive)
            if not parent_records:
                raise RuntimeError(f"{plan.name} produced no archive elites")

        final_records = self._elite_records(self.stage_results[-1].archive)
        if self.validation_config.enabled:
            self._validate(final_records)
        else:
            self.validated_record_ids = [record.record_id for record in final_records]
        return self.return_hypotheses(validated=True)

    def return_hypotheses(self, *, validated: bool = True) -> list[WorldHypothesis]:
        if not self.stage_results:
            return []
        if validated:
            record_ids = self.validated_record_ids
        else:
            record_ids = [
                record.record_id
                for record in self._elite_records(self.stage_results[-1].archive)
            ]
        return [
            self.records[record_id].settled_hypothesis() for record_id in record_ids
        ]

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

        final_archive = self.stage_results[-1].archive
        validation_payload = {
            "enabled": self.validation_config.enabled,
            "raw_elite_count": len(self._elite_records(final_archive)),
            "validated_count": len(self.validated_record_ids),
            "records": {
                str(record_id): result.to_dict()
                for record_id, result in self.validation_results.items()
            },
        }
        (output / "physics_validation.json").write_text(
            json.dumps(validation_payload, indent=2), encoding="utf-8"
        )
        validated_payload = [
            {
                "record_id": record_id,
                "hypothesis": _hypothesis_to_dict(
                    self.records[record_id].settled_hypothesis()
                ),
            }
            for record_id in self.validated_record_ids
        ]
        (output / "validated_initial_archive.json").write_text(
            json.dumps(validated_payload, indent=2), encoding="utf-8"
        )
        mesh_manifest = {
            "source": self.mesh_config.source,
            "collision_representation": self.mesh_config.collision_representation,
            "objects": {
                name: {
                    "source_path": asset.source_path,
                    "collision_source_path": asset.collision_source_path,
                    "collision_representation": asset.collision_representation,
                    "collision_shape_count": len(asset.collision_meshes),
                    "nominal_pose": asset.nominal_pose.tolist(),
                    "extents": asset.extents.tolist(),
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
        return output

    def _sample_stage(
        self,
        plan: StagePlan,
        parent_records: Sequence[EvaluationRecord],
    ) -> StageResult:
        codec = HypothesisCodec(plan, self.assets, self.bounds)
        descriptor = PoseDescriptor(
            self._descriptor_for_stage(plan), self.assets, self.bounds
        )
        archive = CVTArchive(
            solution_dim=codec.solution_dim,
            centroids=self.qd_config.centroids,
            ranges=[(-1.0, 1.0)] * descriptor.dimension,
            samples=max(self.qd_config.centroids, self.qd_config.centroid_samples),
            seed=self.qd_config.seed + 101 * plan.index,
            extra_fields={"record_id": ((), np.int64)},
        )
        emitter_parents = self._emitter_parents(parent_records)
        emitters = []
        for emitter_id, _ in enumerate(emitter_parents):
            x0 = np.zeros(codec.solution_dim, dtype=np.float64)
            if emitter_id:
                x0 = self.rng.uniform(
                    -self.qd_config.seed_spread,
                    self.qd_config.seed_spread,
                    codec.solution_dim,
                )
            emitters.append(
                _make_es_emitter(
                    archive=archive,
                    x0=x0,
                    sigma0=self.qd_config.sigma0,
                    bounds=[(-1.0, 1.0)] * codec.solution_dim,
                    batch_size=self.qd_config.batch_size,
                    restart_rule=self.qd_config.iterations + 1,
                    seed=self.qd_config.seed + plan.index * 1000 + emitter_id,
                )
            )
        scheduler = Scheduler(archive, emitters)
        stage_record_ids = []
        simulated_objects = self._simulated_objects(plan)
        print(
            f"[{plan.name}] solution_dim={codec.solution_dim}, "
            f"measure_dim={descriptor.dimension}, worlds_per_iteration="
            f"{len(emitters) * self.qd_config.batch_size}",
            flush=True,
        )

        for iteration in range(self.qd_config.iterations):
            iteration_start = time.perf_counter()
            solutions = np.asarray(scheduler.ask())
            hypotheses = []
            measures = []
            parents = []
            for solution_id, solution in enumerate(solutions):
                emitter_id = solution_id // self.qd_config.batch_size
                parent_record = emitter_parents[emitter_id]
                parent = (
                    None
                    if parent_record is None
                    else parent_record.settled_hypothesis()
                )
                hypothesis = codec.decode(solution, parent)
                hypothesis.parent_record_id = (
                    -1 if parent_record is None else parent_record.record_id
                )
                hypotheses.append(hypothesis)
                measures.append(descriptor.measure(hypothesis))
                parents.append(parent_record)

            measures_array = np.asarray(measures, dtype=np.float64)
            evaluation = self.evaluator.evaluate(
                hypotheses,
                simulated_objects=simulated_objects,
                objective_objects=simulated_objects,
            )
            record_ids = np.empty(len(solutions), dtype=np.int64)
            for index, (solution, hypothesis, parent) in enumerate(
                zip(solutions, hypotheses, parents)
            ):
                record_id = self._next_record_id
                self._next_record_id += 1
                record_ids[index] = record_id
                record = EvaluationRecord(
                    record_id=record_id,
                    stage_name=plan.name,
                    parent_record_id=-1 if parent is None else parent.record_id,
                    solution=np.asarray(solution, dtype=np.float64).copy(),
                    quality=float(evaluation.qualities[index]),
                    measures=measures_array[index].copy(),
                    motion_cost=float(evaluation.motion_costs[index]),
                    linear_terms={
                        name: float(value)
                        for name, value in zip(
                            simulated_objects, evaluation.linear_terms[index]
                        )
                    },
                    angular_terms={
                        name: float(value)
                        for name, value in zip(
                            simulated_objects, evaluation.angular_terms[index]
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
            print(
                f"[{plan.name}] iteration {iteration + 1}/{self.qd_config.iterations}: "
                f"quality(best/median)={evaluation.qualities.max():.6f}/"
                f"{np.median(evaluation.qualities):.6f}, elites={len(archive)}, "
                f"elapsed={time.perf_counter() - iteration_start:.2f}s",
                flush=True,
            )

        return StageResult(plan, archive, tuple(stage_record_ids))

    def _validate(self, records: Sequence[EvaluationRecord]) -> None:
        required_edges = self.scene_graph.required_edges(
            self.validation_config.required_relation_types
        )
        batch_size = self.validation_config.batch_size
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            results, _ = self.evaluator.validate(
                [record.settled_hypothesis() for record in batch_records],
                simulated_objects=OBJECT_NAMES,
                required_edges=required_edges,
                config=self.validation_config,
            )
            for record, result in zip(batch_records, results):
                self.validation_results[record.record_id] = result
                if result.passed:
                    self.validated_record_ids.append(record.record_id)
            print(
                f"[physics_validation] {min(start + batch_size, len(records))}/"
                f"{len(records)} checked, passed={len(self.validated_record_ids)}",
                flush=True,
            )

    def _elite_records(self, archive: CVTArchive) -> list[EvaluationRecord]:
        if archive.empty:
            return []
        data = archive.data(fields=["record_id", "objective"], return_type="dict")
        pairs = sorted(
            zip(data["record_id"], data["objective"]),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [self.records[int(record_id)] for record_id, _ in pairs]

    def _emitter_parents(
        self, parent_records: Sequence[EvaluationRecord]
    ) -> list[EvaluationRecord | None]:
        if not parent_records:
            return [None] * self.qd_config.emitters
        pool = list(parent_records[: self.qd_config.parent_elites])
        return [pool[index % len(pool)] for index in range(self.qd_config.emitters)]

    def _simulated_objects(self, plan: StagePlan) -> tuple[str, ...]:
        active = set(plan.unit) | {
            name for name in plan.conditioned_on if name in OBJECT_NAMES
        }
        for previous in self.scene_graph.stages[: plan.index]:
            active.update(previous.unit)
        return tuple(name for name in OBJECT_NAMES if name in active)

    def _descriptor_for_stage(self, plan: StagePlan) -> tuple[DescriptorEntry, ...]:
        if plan.index == len(self.scene_graph.stages) - 1:
            return self.descriptor_entries
        return tuple(DescriptorEntry(name, plan.references[name]) for name in plan.unit)

    def _load_bounds(self, search_config: Mapping[str, Any]) -> dict[str, SearchBounds]:
        default = search_config.get("default", {})
        return {
            name: SearchBounds.from_mapping(
                {**default, **search_config.get(name, {})}, name=name
            )
            for name in OBJECT_NAMES
        }

    def _repository_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        return (
            path.resolve() if path.is_absolute() else (self.repository / path).resolve()
        )


def _hypothesis_to_dict(hypothesis: WorldHypothesis) -> dict[str, Any]:
    return {
        "poses": {name: pose.tolist() for name, pose in hypothesis.poses.items()},
        "com_offsets": {
            name: offset.tolist() for name, offset in hypothesis.com_offsets.items()
        },
        "frictions": hypothesis.frictions,
        "parent_record_id": hypothesis.parent_record_id,
    }


def _make_es_emitter(**kwargs) -> EvolutionStrategyEmitter:
    """Construct pyribs 0.12 on the project's NumPy 1.26 environment."""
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
