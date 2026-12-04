"""SceneGraph-guided FPSA geometry dataset generation.

This controller composes the existing contact-aware optimizer and Newton batch
evaluator without changing the initial-archive QD path.  Pairings are created
stage-by-stage, bootstrap candidates must have positive physical objective, and
only then may strict branch-local DGE refinement run.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from sim_newton_world.PhysicsDR import QD_Sampling
from sim_newton_world.PhysicsDR.core import (
    PLANE,
    HypothesisCodec,
    MeshCatalog,
    SceneGraphPlan,
    SearchBounds,
    StagePlan,
    WorldHypothesis,
)
from sim_newton_world.PhysicsDR.simulation import BatchEvaluation
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import TopologyMesh
from sim_newton_world.archive_compression import derive_relative_pose_edges
from sim_newton_world.src.config import load_config

from .catalog import FPSAGeometryCatalog, GeometrySampleRef, LoadedGeometrySample
from .config import GeometryDatasetRuntimeConfig
from .feedback import PositiveSeedPool, SeededPhysicsFeedbackEmitter
from .models import (
    ArchiveSeed,
    BranchLineage,
    FailureRecord,
    PhysicsSnapshot,
    SceneRecord,
    StageBranch,
    hypothesis_from_poses,
)
from .scheduler import (
    AdaptiveCoverageScheduler,
    GeometryAwareDeduplicator,
    farthest_point_order,
    pack_geometry_epochs,
)
from .visualization import GeometryVisualizationManager
from .selection import passes_quality
from ..PoseTransfer.engine import PoseTransferEngine
from ..PoseTransfer.config import optimizer_config
from ..batch_scheduler import SimulationBatchScheduler


def _repository_path(repository: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (repository / path).resolve() if not path.is_absolute() else path.resolve()


def _stable_seed(text: str, base: int) -> int:
    value = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")
    return (value + int(base)) % (2**32)


def _physics_snapshot(
    evaluation: BatchEvaluation,
    index: int,
    required_pairs: Sequence[tuple[str, str]],
) -> PhysicsSnapshot:
    return PhysicsSnapshot(
        quality=float(evaluation.qualities[index]),
        motion_cost=float(evaluation.motion_costs[index]),
        drift_cost=float(evaluation.drift_costs[index]),
        max_penetration=float(evaluation.max_penetrations[index]),
        required_contacts={
            f"{first}->{second}": bool(
                evaluation.terminal_required_contacts[index, pair_index]
            )
            for pair_index, (first, second) in enumerate(required_pairs)
        },
        forbidden_contact_detected=bool(evaluation.forbidden_contact_detected[index]),
    )


def _archive_descriptor(
    hypothesis: WorldHypothesis, scene_graph: SceneGraphPlan
) -> tuple[float, ...]:
    values: list[float] = []
    for stage in scene_graph.stages:
        for name in stage.unit:
            for parent in stage.conditioned_on:
                relative = (
                    hypothesis.poses[name]
                    if parent == PLANE
                    else np.linalg.inv(hypothesis.poses[parent])
                    @ hypothesis.poses[name]
                )
                values.extend((relative[:3, 3] / 0.02).tolist())
                values.extend(
                    (
                        Rotation.from_matrix(relative[:3, :3]).as_rotvec()
                        / math.radians(15.0)
                    ).tolist()
                )
        for first, second in combinations(stage.unit, 2):
            relative = np.linalg.inv(hypothesis.poses[first]) @ hypothesis.poses[second]
            values.extend((relative[:3, 3] / 0.02).tolist())
    return tuple(values)


@dataclass(frozen=True)
class GeometryPairing:
    pairing_id: str
    stage: StagePlan
    source_seed: ArchiveSeed
    base_hypothesis: WorldHypothesis
    geometry_refs: Mapping[str, GeometrySampleRef]
    coverage_key: str
    parent_branch_id: str | None = None

    @property
    def geometry_group_key(self) -> str:
        return "|".join(
            f"{name}:{reference.key}"
            for name, reference in sorted(self.geometry_refs.items())
        )


@dataclass
class GeneratedPairing:
    pairing: GeometryPairing
    hypotheses: list[WorldHypothesis]
    lineages: list[BranchLineage]
    codec: HypothesisCodec


@dataclass(frozen=True)
class EvaluatedCandidate:
    hypothesis: WorldHypothesis
    solution: np.ndarray
    snapshot: PhysicsSnapshot
    lineage: BranchLineage


@dataclass
class RefinementContext:
    generated: GeneratedPairing
    pool: PositiveSeedPool
    best_hypothesis: WorldHypothesis
    best_snapshot: PhysicsSnapshot
    best_lineage: BranchLineage
    eligible: list[EvaluatedCandidate]
    bootstrap_best: PhysicsSnapshot
    best_top_k_sum: float
    rounds_without_improvement: int = 0
    rounds: int = 0
    done: bool = False


@dataclass(frozen=True)
class FinalCandidate:
    hypothesis: WorldHypothesis
    geometry_keys: Mapping[str, str]
    lineage: BranchLineage
    dge_snapshot: PhysicsSnapshot


class GeometryDatasetPipeline:
    """Generate a quality/diversity-selected, geometry-covered physics dataset."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        repository: str | Path,
        output: str | Path | None = None,
    ) -> None:
        self.started_at = time.perf_counter()
        self.raw_config = dict(config)
        self.repository = Path(repository).expanduser().resolve()
        self.runtime = GeometryDatasetRuntimeConfig.from_mapping(
            config.get("dataset_generation", {})
        )
        self.optimizer_config = optimizer_config(config.get("optimizer", {}))
        physics_path = _repository_path(
            self.repository,
            config.get(
                "physics_config",
                "sim_newton_world/PhysicsDR/configs/Config_InitialArchive.yaml",
            ),
        )
        physics_config = load_config(physics_path)
        physics_config.setdefault("visualization", {})["enabled"] = False
        physics_config["visualization"]["archive_heatmaps"] = False
        self.sampler = QD_Sampling(physics_config, repository=self.repository)
        self.engine = PoseTransferEngine(
            self.sampler,
            self.optimizer_config,
            config.get("contacts", {}),
            parent_hypothesis_count=config.get("optimizer", {}).get(
                "parent_hypothesis_count", 1
            ),
        )
        self.batch_scheduler = SimulationBatchScheduler(self.sampler.evaluator)
        self.scene_graph = self.sampler.scene_graph
        if len(self.scene_graph.stages) != 2:
            raise ValueError(
                "The v1 dataset controller requires exactly two SceneGraph stages"
            )
        self.assets = self.sampler.assets
        self.source_meshes = {
            name: TopologyMesh.load(name, asset.source_path, asset.scale)
            for name, asset in self.assets.items()
        }
        geometry_config = config.get("geometry", {})
        dataset = str(geometry_config.get("dataset", "geometry_dataset"))
        raw_manifests = geometry_config.get("manifests", {})
        manifests = {
            str(name): _repository_path(self.repository, path)
            for name, path in raw_manifests.items()
        }
        self.catalog = FPSAGeometryCatalog(
            dataset=dataset,
            mesh_catalog=MeshCatalog(self.sampler.mesh_config),
            base_assets=self.assets,
            manifest_paths=manifests,
        )
        self.randomized_objects = tuple(manifests)
        self.stage_focus: dict[int, str] = {}
        for stage in self.scene_graph.stages:
            randomized = tuple(name for name in stage.unit if name in manifests)
            if len(randomized) != 1:
                raise ValueError(
                    f"{stage.name} must contain exactly one manifest-backed object; "
                    f"got {randomized}"
                )
            self.stage_focus[stage.index] = randomized[0]
        self.first_stage, self.final_stage = self.scene_graph.stages
        self.tree_object = self.stage_focus[self.first_stage.index]
        self.child_object = self.stage_focus[self.final_stage.index]
        self.tree_samples = list(self.catalog.list_samples(self.tree_object))
        self.child_samples = list(self.catalog.list_samples(self.child_object))
        expected_counts = config.get("expected_counts", {})
        expected_geometries = expected_counts.get("geometries", {})
        for object_name, samples in (
            (self.tree_object, self.tree_samples),
            (self.child_object, self.child_samples),
        ):
            if object_name in expected_geometries and len(samples) != int(
                expected_geometries[object_name]
            ):
                raise ValueError(
                    f"Expected {expected_geometries[object_name]} geometries for "
                    f"{object_name}, found {len(samples)}"
                )
        limits = config.get("limits", {})
        if limits.get("tree_samples") is not None:
            self.tree_samples = self.tree_samples[: int(limits["tree_samples"])]
        if limits.get("child_samples") is not None:
            self.child_samples = self.child_samples[: int(limits["child_samples"])]
        for name, attr in (
            (self.tree_object, "tree_samples"),
            (self.child_object, "child_samples"),
        ):
            ids = config.get("sampling", {}).get("sample_ids", {}).get(name)
            if ids is not None:
                available = {ref.sample_id: ref for ref in getattr(self, attr)}
                if set(ids) - set(available):
                    raise ValueError(
                        f"Unknown samples for {name}: {set(ids) - set(available)}"
                    )
                setattr(self, attr, [available[i] for i in ids])
        self.tree_scheduler = AdaptiveCoverageScheduler(self.tree_samples)
        self.child_scheduler = AdaptiveCoverageScheduler(self.child_samples)
        self.identity_refs = {
            name: self.catalog.identity(name) for name in self.scene_graph.object_names
        }
        self.references = {
            reference.key: reference
            for reference in (
                *self.identity_refs.values(),
                *self.tree_samples,
                *self.child_samples,
            )
        }
        archive_path = _repository_path(
            self.repository,
            config.get(
                "initial_archive",
                "outputs/initial_archive/ExtractCupOnRack/compressed_initial_archive.json",
            ),
        )
        if archive_path.name != "compressed_initial_archive.json":
            raise ValueError(
                "Geometry datasets require compressed_initial_archive.json"
            )
        self.seeds = self._load_archive_seeds(archive_path)
        if "initial_seeds" in expected_counts and len(self.seeds) != int(
            expected_counts["initial_seeds"]
        ):
            raise ValueError(
                f"Expected {expected_counts['initial_seeds']} initial seeds, "
                f"found {len(self.seeds)}"
            )
        self.sampling = dict(config.get("sampling", {}))
        if self.sampling.get("strategy", "adaptive") not in ("adaptive", "exhaustive"):
            raise ValueError("sampling.strategy must be adaptive or exhaustive")
        budget = self.sampling.get("max_pairings")
        if budget is not None and (
            isinstance(budget, bool) or int(budget) != budget or budget < 1
        ):
            raise ValueError("sampling.max_pairings must be a positive integer")
        selected_ids = self.sampling.get("composite_ids")
        if selected_ids is not None:
            available = {seed.seed_id: seed for seed in self.seeds}
            missing = set(selected_ids) - set(available)
            if missing:
                raise ValueError(
                    f"Composite IDs absent from compressed archive: {sorted(missing)}"
                )
            self.seeds = [available[i] for i in selected_ids]
        if limits.get("initial_seeds") is not None:
            self.seeds = self.seeds[: int(limits["initial_seeds"])]
        if not self.seeds:
            raise ValueError("No initial archive seeds were loaded")
        self.seed_by_id = {seed.seed_id: seed for seed in self.seeds}
        self.seed_rank = {seed.seed_id: rank for rank, seed in enumerate(self.seeds)}
        self.output = _repository_path(
            self.repository,
            output or config.get("output", "outputs/geometry_dataset/ExtractCupOnRack"),
        )
        self.raw_config.update(
            output=str(self.output),
            optimizer={
                **asdict(self.optimizer_config),
                "parent_hypothesis_count": self.engine.parent_hypothesis_count,
            },
            contacts=asdict(self.engine.contacts),
            dataset_generation=asdict(self.runtime),
            physics_config_resolved=physics_config,
        )
        self.output.mkdir(parents=True, exist_ok=True)
        self.visualization = GeometryVisualizationManager(
            self.sampler.evaluator,
            self.runtime.visualization,
            self.output / "visualization",
        )
        self.rng = np.random.default_rng(self.runtime.seed)
        self.failures: list[FailureRecord] = []
        self.stage1_branches: list[StageBranch] = []
        self.scenes: list[SceneRecord] = []
        self.qualified_scenes: list[SceneRecord] = []
        self.selection_counts = {"validated": 0, "quality_passed": 0}
        self.combination_attempts = set()
        self.source_attempts = set()
        self.completed_pairings: set[str] = set()
        self.epoch_metrics: list[dict[str, Any]] = []
        optimization_plan = json.loads(
            self.scene_graph_path(physics_config).read_text(encoding="utf-8")
        )
        pose_edges = derive_relative_pose_edges(optimization_plan)
        edges = [(edge.source, edge.target) for edge in pose_edges]
        self.deduplicator = GeometryAwareDeduplicator(
            edges,
            distance_threshold=self.runtime.coverage.dedup_distance_threshold,
            translation_scale=self.runtime.coverage.translation_scale,
            rotation_scale_deg=self.runtime.coverage.rotation_scale_deg,
        )
        self.contact_cache = self._load_or_build_contact_cache()

    def scene_graph_path(self, physics_config: Mapping[str, Any]) -> Path:
        return _repository_path(
            self.repository,
            physics_config["scene_graph"]["optimization_plan_path"],
        )

    def _load_archive_seeds(self, path: Path) -> list[ArchiveSeed]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"Compressed archive must be a non-empty list: {path}")
        seeds = []
        for row in payload:
            hypothesis = hypothesis_from_poses(row["hypothesis"])
            validation = row.get("validation") or {}
            if validation.get("passed") is not True:
                continue
            seeds.append(
                ArchiveSeed(
                    seed_id=int(row["composite_id"]),
                    hypothesis=hypothesis,
                    quality=float(validation["quality"]),
                    descriptor=_archive_descriptor(hypothesis, self.scene_graph),
                )
            )
        if not seeds:
            return []
        best = int(np.argmax([seed.quality for seed in seeds]))
        order = farthest_point_order(
            [seed.descriptor for seed in seeds], first_index=best
        )
        return [seeds[index] for index in order]

    def _write_static_manifests(self) -> None:
        manifest = self.catalog.manifest_snapshot()
        (self.output / "geometry_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        (self.output / "run_config.json").write_text(
            json.dumps(self.raw_config, indent=2, default=str), encoding="utf-8"
        )

    def _source_contact_pairs(self) -> tuple[tuple[str, str], ...]:
        constraints = self.scene_graph.contact_constraints(
            (*self.scene_graph.object_names, PLANE)
        )
        # Include intra-node contacts in the source trace/cache. They remain
        # optional for pose generation and are never required by validation.
        return constraints.required + constraints.allowed

    def _load_or_build_contact_cache(self):
        return self.engine.prepare_sources(self.seeds)

    def _loaded_geometries(
        self, references: Mapping[str, GeometrySampleRef]
    ) -> dict[str, LoadedGeometrySample]:
        return self.engine.load_geometries(self.catalog, references)

    def _visualization_meshes(
        self, references: Mapping[str, GeometrySampleRef]
    ) -> dict[str, Any]:
        return {
            name: self.catalog.load(reference).topology_mesh
            for name, reference in references.items()
        }

    def _physics_failure_reason(self, snapshot: PhysicsSnapshot) -> str:
        reasons = []
        if not np.isfinite(snapshot.quality):
            reasons.append("nonfinite_quality")
        if snapshot.max_penetration > self.sampler.objective_config.max_penetration:
            reasons.append("initial_penetration")
        missing = [
            name for name, present in snapshot.required_contacts.items() if not present
        ]
        if missing:
            reasons.append("missing_required_contacts:" + ",".join(missing))
        if snapshot.forbidden_contact_detected:
            reasons.append("forbidden_contact")
        if snapshot.quality < self.runtime.dge.success_threshold and not reasons:
            reasons.append("quality_below_threshold")
        return ";".join(reasons) or "quality_below_threshold"

    def _geometry_hypothesis(
        self,
        hypothesis: WorldHypothesis,
        references: Mapping[str, GeometrySampleRef],
    ) -> WorldHypothesis:
        output = hypothesis.copy()
        output.geometries = {
            name: self.catalog.load(reference).asset.geometry
            for name, reference in references.items()
        }
        return output

    def _stage_runtime(
        self, stage: StagePlan
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
    ]:
        active = set(stage.unit) | {
            name
            for name in stage.conditioned_on
            if name in self.scene_graph.object_names
        }
        simulated = tuple(
            name for name in self.scene_graph.object_names if name in active
        )
        kinematic = tuple(
            name
            for name in stage.conditioned_on
            if name in self.scene_graph.object_names
        )
        constraints = stage.contact_constraints((*simulated, PLANE))
        return simulated, kinematic, constraints.required, constraints.forbidden

    def _prepare_pairing(self, pairing):
        loaded = self._loaded_geometries(pairing.geometry_refs)
        return self.engine.stage_request(
            pairing.stage,
            self.contact_cache[pairing.source_seed.seed_id],
            pairing.base_hypothesis,
            loaded,
        )

    def _generated_pairing(self, pairing, filtered, reference_poses):
        if not filtered:
            raise ValueError("All hypotheses failed contact/collision gates")
        hypotheses, lineages = [], []
        geometry_keys = {name: ref.key for name, ref in pairing.geometry_refs.items()}
        for candidate in filtered:
            hypothesis = pairing.base_hypothesis.copy()
            hypothesis.poses.update(
                {name: pose.copy() for name, pose in candidate.poses.items()}
            )
            hypotheses.append(
                self._geometry_hypothesis(hypothesis, pairing.geometry_refs)
            )
            lineages.append(
                BranchLineage(
                    source_seed_id=pairing.source_seed.seed_id,
                    stage_index=pairing.stage.index,
                    geometry_keys=geometry_keys,
                    parent_branch_id=pairing.parent_branch_id,
                    hypothesis_id=f"{pairing.pairing_id}:generation:{candidate.candidate_id}",
                )
            )
        bounds = {
            name: SearchBounds(
                translation=np.full(3, self.optimizer_config.translation_bound),
                rotation=np.full(
                    3, math.radians(self.optimizer_config.rotation_bound_deg)
                ),
            )
            for name in self.scene_graph.object_names
        }
        codec = HypothesisCodec(
            pairing.stage, self.assets, bounds, reference_poses=reference_poses
        )
        return GeneratedPairing(pairing, hypotheses, lineages, codec)

    def _bootstrap_epoch(
        self,
        generated: Sequence[GeneratedPairing],
        scheduler: AdaptiveCoverageScheduler,
    ) -> list[RefinementContext]:
        if not generated:
            return []
        stage = generated[0].pairing.stage
        simulated, kinematic, required, forbidden = self._stage_runtime(stage)
        hypotheses = [
            hypothesis for item in generated for hypothesis in item.hypotheses
        ]
        evaluation = self.batch_scheduler.evaluate(
            hypotheses,
            phase="bootstrap",
            max_worlds=(
                self.runtime.batch.stage_1_max_worlds
                if stage.index == 0
                else self.runtime.batch.stage_2_max_worlds
            ),
            simulated_objects=simulated,
            objective_objects=stage.unit,
            kinematic_objects=kinematic,
            required_contact_pairs=required,
            forbidden_contact_pairs=forbidden,
            duration=self.runtime.bootstrap_duration,
        )
        contexts = []
        offset = 0
        for item in generated:
            pairing = item.pairing
            count = len(item.hypotheses)
            local = range(offset, offset + count)
            snapshots = [
                _physics_snapshot(evaluation, index, required) for index in local
            ]
            self.visualization.record(
                stage_name=stage.name,
                phase="bootstrap",
                group_id=item.pairing.pairing_id,
                iteration=0,
                hypotheses=item.hypotheses,
                meshes=self._visualization_meshes(item.pairing.geometry_refs),
                snapshots=snapshots,
                lineages=item.lineages,
                simulated_objects=simulated,
                kinematic_objects=kinematic,
                duration=self.runtime.bootstrap_duration,
                queue_rollout=True,
            )
            positive = [
                index for index, snapshot in enumerate(snapshots) if snapshot.positive
            ]
            scheduler.record_attempt(pairing.coverage_key, positive=bool(positive))
            if not positive:
                best_snapshot = max(snapshots, key=lambda value: value.quality)
                self.failures.append(
                    FailureRecord(
                        phase="bootstrap",
                        reason="bootstrap_zero",
                        source_seed_id=pairing.source_seed.seed_id,
                        geometry_keys={
                            name: ref.key for name, ref in pairing.geometry_refs.items()
                        },
                        parent_branch_id=pairing.parent_branch_id,
                        optimizer_status="success",
                        bootstrap_best=best_snapshot.quality,
                        detail=json.dumps(best_snapshot.to_dict(), sort_keys=True),
                    )
                )
                offset += count
                continue
            pool = PositiveSeedPool(
                item.codec.solution_dim, max_size=self.runtime.dge.max_pool_size
            )
            solutions = []
            objectives = []
            history = []
            for local_index in positive:
                global_index = offset + local_index
                hypothesis = item.hypotheses[local_index]
                snapshot = snapshots[local_index]
                try:
                    solution = item.codec.encode(hypothesis)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                solutions.append(solution)
                objectives.append(snapshot.quality)
                history.append(
                    EvaluatedCandidate(
                        hypothesis.copy(),
                        solution.copy(),
                        snapshot,
                        item.lineages[local_index],
                    )
                )
                settled = hypothesis.copy()
                for name in item.codec.plan.unit:
                    settled.poses[name] = evaluation.settled_poses[global_index][
                        name
                    ].copy()
                try:
                    settled_solution = item.codec.encode(settled)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                slack = 1.0 + self.runtime.dge.bound_slack
                if np.all(np.abs(settled_solution) <= slack):
                    solutions.append(settled_solution)
                    objectives.append(snapshot.quality)
            pool.merge(np.asarray(solutions), np.asarray(objectives))
            if not len(pool.solutions) or not history:
                self.failures.append(
                    FailureRecord(
                        phase="bootstrap",
                        reason="positive_candidates_not_encodable",
                        source_seed_id=pairing.source_seed.seed_id,
                        geometry_keys={
                            name: ref.key for name, ref in pairing.geometry_refs.items()
                        },
                        parent_branch_id=pairing.parent_branch_id,
                        bootstrap_best=max(snapshot.quality for snapshot in snapshots),
                    )
                )
                offset += count
                continue
            best = max(history, key=lambda value: value.snapshot.quality)
            contexts.append(
                RefinementContext(
                    generated=item,
                    pool=pool,
                    best_hypothesis=best.hypothesis.copy(),
                    best_snapshot=best.snapshot,
                    best_lineage=best.lineage,
                    eligible=history if stage.index == self.final_stage.index else [],
                    bootstrap_best=best.snapshot,
                    best_top_k_sum=pool.top_k_sum(self.runtime.dge.top_k),
                )
            )
            offset += count
        return contexts

    @staticmethod
    def _stats_delta(
        before: Mapping[str, float | int], after: Mapping[str, float | int]
    ) -> dict[str, float | int]:
        return {
            key: after[key] - before.get(key, 0)
            for key in after
            if key != "live_entries"
        } | {"live_entries": after["live_entries"]}

    def _record_generation_failure(self, pairing, scheduler, exc):
        scheduler.record_attempt(pairing.coverage_key, positive=False)
        self.failures.append(
            FailureRecord(
                phase="optimizer",
                reason="optimizer_empty",
                source_seed_id=pairing.source_seed.seed_id,
                geometry_keys={
                    name: ref.key for name, ref in pairing.geometry_refs.items()
                },
                parent_branch_id=pairing.parent_branch_id,
                optimizer_status="failed",
                detail=str(exc),
            )
        )

    def _run_pairings(
        self,
        stage: StagePlan,
        pairings: Sequence[GeometryPairing],
        scheduler: AdaptiveCoverageScheduler,
    ) -> list[StageBranch]:
        pending = [
            pairing
            for pairing in pairings
            if pairing.pairing_id not in self.completed_pairings
        ]
        budget = self.sampling.get("max_pairings")
        if budget is not None:
            pending = pending[: max(0, int(budget) - len(self.completed_pairings))]
        if not pending:
            return []
        max_worlds = (
            self.runtime.batch.stage_1_max_worlds
            if stage.index == self.first_stage.index
            else self.runtime.batch.stage_2_max_worlds
        )
        epochs = pack_geometry_epochs(
            pending,
            geometry_key=lambda value: value.geometry_group_key,
            max_geometries=self.runtime.batch.max_geometries_per_epoch,
            max_worlds=self.runtime.batch.max_geometries_per_epoch
            * self.optimizer_config.hypothesis_count,
            worlds_per_pairing=self.optimizer_config.hypothesis_count,
        )
        all_branches = []
        for packed in epochs:
            start = time.perf_counter()
            before = self.sampler.evaluator.batch_cache_stats()
            generated, prepared = [], []
            for pairing in packed.pairings:
                self.source_attempts.add(pairing.source_seed.seed_id)
                try:
                    request, references = self._prepare_pairing(pairing)
                    prepared.append((pairing, request, references))
                except (ValueError, RuntimeError) as exc:
                    self._record_generation_failure(pairing, scheduler, exc)
            results = self.engine.generate_stage([item[1] for item in prepared])
            for (pairing, request, references), candidates in zip(prepared, results):
                try:
                    item = self._generated_pairing(pairing, candidates, references)
                    generated.append(item)
                    self.visualization.record(
                        stage_name=stage.name,
                        phase="optimizer",
                        iteration=0,
                        group_id=pairing.pairing_id,
                        hypotheses=item.hypotheses,
                        meshes=self._visualization_meshes(pairing.geometry_refs),
                        lineages=item.lineages,
                    )
                except ValueError as exc:
                    self._record_generation_failure(pairing, scheduler, exc)
                if stage.index == self.final_stage.index:
                    self.combination_attempts.add(
                        tuple(
                            sorted((n, r.key) for n, r in pairing.geometry_refs.items())
                        )
                    )
            before_bootstrap = self.sampler.evaluator.batch_cache_stats()
            contexts = self._bootstrap_epoch(generated, scheduler)
            after_bootstrap = self.sampler.evaluator.batch_cache_stats()
            for context in contexts:
                scheduler.record_refinement(context.generated.pairing.coverage_key)
            before_dge = self.sampler.evaluator.batch_cache_stats()
            branches, final_candidates = self._refine_contexts(contexts)
            after_dge = self.sampler.evaluator.batch_cache_stats()
            all_branches.extend(branches)
            if stage.index == self.first_stage.index:
                self.stage1_branches.extend(branches)
            else:
                self._validate_final_candidates(final_candidates)
            after_final = self.sampler.evaluator.batch_cache_stats()
            # Rollout replay uses a separate evaluator and is deliberately delayed
            # until all sampling evaluations in this epoch are complete.  This
            # preserves DGE topology-cache hits across refinement rounds.  The
            # next epoch needs a different topology anyway, so release the large
            # sampling batch before allocating the small replay batch.
            if self.visualization.has_pending_rollouts:
                self.sampler.evaluator.clear_batch_cache()
            self.visualization.flush_rollouts()
            self.completed_pairings.update(
                pairing.pairing_id for pairing in packed.pairings
            )
            after = after_final
            self.epoch_metrics.append(
                {
                    "epoch": len(self.epoch_metrics),
                    "stage": stage.name,
                    "geometry_count": len(packed.geometry_keys),
                    "pairing_count": len(packed.pairings),
                    "optimizer_success_count": len(generated),
                    "positive_branch_count": len(contexts),
                    "refined_success_count": len(branches),
                    "world_limit": max_worlds,
                    "wall_seconds": time.perf_counter() - start,
                    "batch_cache": self._stats_delta(before, after),
                    "phase_batch_cache": {
                        "bootstrap": self._stats_delta(
                            before_bootstrap, after_bootstrap
                        ),
                        "dge": self._stats_delta(before_dge, after_dge),
                        "final_validation": self._stats_delta(after_dge, after_final),
                    },
                }
            )
        return all_branches

    def _validate_final_candidates(self, candidates: Sequence[FinalCandidate]) -> None:
        if not candidates:
            return
        constraints = self.scene_graph.contact_constraints(
            (*self.scene_graph.object_names, PLANE)
        )
        batch_size = self.runtime.batch.final_max_worlds
        start = 0
        batch = list(candidates)
        evaluation = self.batch_scheduler.evaluate(
            [candidate.hypothesis for candidate in batch],
            phase="final_validation",
            max_worlds=batch_size,
            simulated_objects=self.scene_graph.object_names,
            objective_objects=self.scene_graph.object_names,
            required_contact_pairs=constraints.required,
            forbidden_contact_pairs=constraints.forbidden,
            duration=self.runtime.final_duration,
        )
        snapshots = [
            _physics_snapshot(evaluation, index, constraints.required)
            for index in range(len(batch))
        ]
        if self.runtime.visualization.final_validation:
            grouped: dict[tuple[tuple[str, str], ...], list[int]] = {}
            for index, candidate in enumerate(batch):
                signature = tuple(sorted(candidate.geometry_keys.items()))
                grouped.setdefault(signature, []).append(index)
            for group_index, (signature, indices) in enumerate(grouped.items()):
                references = {name: self.references[key] for name, key in signature}
                identity = json.dumps(
                    [batch[index].lineage.to_dict() for index in indices],
                    sort_keys=True,
                )
                group_token = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
                self.visualization.record(
                    stage_name="full_scene",
                    phase="final_validation",
                    group_id=(
                        f"batch-{start // batch_size:04d}-"
                        f"geometry-{group_index:04d}-{group_token}"
                    ),
                    iteration=0,
                    hypotheses=[batch[index].hypothesis for index in indices],
                    meshes=self._visualization_meshes(references),
                    snapshots=[snapshots[index] for index in indices],
                    lineages=[batch[index].lineage for index in indices],
                    simulated_objects=self.scene_graph.object_names,
                    duration=self.runtime.final_duration,
                    queue_rollout=True,
                )
        for index, candidate in enumerate(batch):
            snapshot = snapshots[index]
            self.selection_counts["validated"] += 1
            if not passes_quality(snapshot, self.runtime.quality_threshold):
                self.failures.append(
                    FailureRecord(
                        phase="final_validation",
                        reason=self._physics_failure_reason(snapshot),
                        source_seed_id=candidate.lineage.source_seed_id,
                        geometry_keys=candidate.geometry_keys,
                        parent_branch_id=candidate.lineage.parent_branch_id,
                        dge_best=candidate.dge_snapshot.quality,
                        detail=f"final_quality={snapshot.quality:.9g}",
                    )
                )
                continue
            scene = SceneRecord(
                scene_id=len(self.scenes),
                hypothesis=candidate.hypothesis.copy(),
                geometry_keys=dict(candidate.geometry_keys),
                lineage=candidate.lineage,
                validation=snapshot,
                fpsa_sample_ids={
                    name: self.references[key].sample_id
                    for name, key in candidate.geometry_keys.items()
                },
            )
            self.qualified_scenes.append(scene)
            self.tree_scheduler.record_scene(scene.geometry_keys[self.tree_object])
            self.child_scheduler.record_scene(scene.geometry_keys[self.child_object])
            self.selection_counts["quality_passed"] += 1

    def _select_scenes(self):
        self.scenes = self.deduplicator.select(self.qualified_scenes)
        for scheduler in (self.tree_scheduler, self.child_scheduler):
            for record in scheduler.records.values():
                record.final_scenes = 0
                if record.status == "success":
                    record.status = "attempted"
        for scene in self.scenes:
            self.tree_scheduler.record_scene(scene.geometry_keys[self.tree_object])
            self.child_scheduler.record_scene(scene.geometry_keys[self.child_object])

    def _base_geometry_refs(self) -> dict[str, GeometrySampleRef]:
        return dict(self.identity_refs)

    def _stage1_pairing(
        self, sample: GeometrySampleRef, seed: ArchiveSeed
    ) -> GeometryPairing:
        references = self._base_geometry_refs()
        references[self.tree_object] = sample
        return GeometryPairing(
            pairing_id=f"s1:{sample.key}:seed-{seed.seed_id}",
            stage=self.first_stage,
            source_seed=seed,
            base_hypothesis=seed.hypothesis.copy(),
            geometry_refs=references,
            coverage_key=sample.key,
        )

    def _branch_reference(self, branch: StageBranch, name: str) -> GeometrySampleRef:
        return self.references[branch.geometry_keys[name]]

    def _stage2_pairing(
        self,
        sample: GeometrySampleRef,
        parent: StageBranch,
        *,
        coverage_key: str | None = None,
    ) -> GeometryPairing:
        references = {
            name: self._branch_reference(parent, name)
            for name in self.scene_graph.object_names
        }
        references[self.child_object] = sample
        seed = self.seed_by_id[parent.source_seed_id]
        return GeometryPairing(
            pairing_id=f"s2:{parent.branch_id}:{sample.key}",
            stage=self.final_stage,
            source_seed=seed,
            base_hypothesis=parent.hypothesis.copy(),
            geometry_refs=references,
            coverage_key=sample.key if coverage_key is None else coverage_key,
            parent_branch_id=parent.lineage.hypothesis_id,
        )

    def _branches_for_tree(self, key: str) -> list[StageBranch]:
        return [
            branch
            for branch in self.stage1_branches
            if branch.geometry_keys.get(self.tree_object) == key
        ]

    def _ordered_parent_branches(self) -> list[StageBranch]:
        grouped = {
            sample.key: sorted(
                self._branches_for_tree(sample.key),
                key=lambda branch: (
                    self.seed_rank[branch.source_seed_id],
                    -branch.quality,
                    branch.branch_id,
                ),
            )
            for sample in self.tree_scheduler.ordered_samples()
        }
        keys = sorted(
            grouped,
            key=lambda key: (
                self.tree_scheduler.records[key].final_scenes,
                self.tree_scheduler.records[key].attempts,
                key,
            ),
        )
        output = []
        depth = 0
        while True:
            added = False
            for key in keys:
                values = grouped[key]
                if depth < len(values):
                    output.append(values[depth])
                    added = True
            if not added:
                break
            depth += 1
        return output

    def _run_stage1_coverage(self) -> None:
        tiers = tuple(
            min(value, len(self.seeds))
            for value in self.runtime.coverage.tree_attempt_tiers
        )
        tiers = tuple(dict.fromkeys(tiers))
        for target in tiers:
            pairings = []
            for sample in self.tree_scheduler.ordered_samples():
                if self._branches_for_tree(sample.key):
                    continue
                record = self.tree_scheduler.records[sample.key]
                if record.status == "exhausted":
                    continue
                needed = max(0, target - record.attempts)
                if needed == 0:
                    continue
                sample_offset = int(sample.sample_id or 0) % len(self.seeds)
                ordered_seeds = self.seeds[sample_offset:] + self.seeds[:sample_offset]
                for seed in ordered_seeds:
                    pairing = self._stage1_pairing(sample, seed)
                    if pairing.pairing_id in self.completed_pairings:
                        continue
                    pairings.append(pairing)
                    needed -= 1
                    if needed == 0:
                        break
            self._run_pairings(
                self.first_stage,
                pairings,
                self.tree_scheduler,
            )
        for sample in self.tree_samples:
            if not self._branches_for_tree(sample.key):
                self.tree_scheduler.exhaust(
                    sample.key,
                    f"no stage-1 success after {self.tree_scheduler.records[sample.key].attempts} seeds",
                )

    def _run_child_coverage(self) -> None:
        parents = self._ordered_parent_branches()
        if not parents:
            return
        for target in self.runtime.coverage.child_attempt_tiers:
            pairings = []
            for sample in self.child_scheduler.ordered_samples():
                record = self.child_scheduler.records[sample.key]
                if record.status in {"success", "exhausted"}:
                    continue
                needed = max(0, target - record.attempts)
                if needed == 0:
                    continue
                offset = int(sample.sample_id or 0) % len(parents)
                ordered = parents[offset:] + parents[:offset]
                for parent in ordered:
                    pairing = self._stage2_pairing(sample, parent)
                    if pairing.pairing_id in self.completed_pairings:
                        continue
                    pairings.append(pairing)
                    needed -= 1
                    if needed == 0:
                        break
            self._run_pairings(
                self.final_stage,
                pairings,
                self.child_scheduler,
            )
        for sample in self.child_samples:
            record = self.child_scheduler.records[sample.key]
            if record.final_scenes == 0:
                self.child_scheduler.exhaust(
                    sample.key,
                    f"no final-valid scene after {record.attempts} diverse parent branches",
                )

    def _cover_tree_geometries(self) -> None:
        cup_candidates = [
            sample
            for sample in self.child_scheduler.ordered_samples()
            if self.child_scheduler.records[sample.key].status == "success"
        ]
        if not cup_candidates:
            cup_candidates = list(self.child_scheduler.ordered_samples())
        for tree in self.tree_samples:
            record = self.tree_scheduler.records[tree.key]
            if record.status in {"success", "exhausted"}:
                continue
            parents = self._branches_for_tree(tree.key)
            pairings = []
            for parent in parents:
                for cup in cup_candidates:
                    pairing = self._stage2_pairing(cup, parent, coverage_key=tree.key)
                    if pairing.pairing_id in self.completed_pairings:
                        continue
                    pairings.append(pairing)
                    if len(pairings) >= 32:
                        break
                if len(pairings) >= 32:
                    break
            self._run_pairings(self.final_stage, pairings, self.tree_scheduler)
            if self.tree_scheduler.records[tree.key].final_scenes == 0:
                self.tree_scheduler.exhaust(
                    tree.key,
                    "no full-scene success after diverse child-geometry refinement",
                )

    def run(self):
        try:
            if self.sampling.get("strategy", "adaptive") == "exhaustive":
                parents = [
                    self._stage1_pairing(sample, seed)
                    for sample in self.tree_samples
                    for seed in self.seeds
                ]
                self._run_pairings(
                    self.first_stage,
                    parents,
                    self.tree_scheduler,
                )
                children = [
                    self._stage2_pairing(sample, branch)
                    for branch in self.stage1_branches
                    for sample in self.child_samples
                ]
                self._run_pairings(
                    self.final_stage,
                    children,
                    self.child_scheduler,
                )
            else:
                self._run_stage1_coverage()
                self._run_child_coverage()
                self._cover_tree_geometries()
            for scheduler in (self.tree_scheduler, self.child_scheduler):
                for ref in scheduler.unresolved():
                    scheduler.exhaust(ref.key, "attempt_budget_exhausted")
            start = time.perf_counter()
            self._select_scenes()
            self.engine.timings["deduplication"] += time.perf_counter() - start
            self._export()
            return self.output
        finally:
            try:
                self.visualization.close()
            finally:
                self.engine.close()
                self.sampler.evaluator.close()

    def _export(self) -> None:
        export_start = time.perf_counter()
        self._write_static_manifests()
        self._write_jsonl(
            self.output / "scenes.jsonl", [scene.to_dict() for scene in self.scenes]
        )
        self._write_jsonl(
            self.output / "failures.jsonl",
            [failure.to_dict() for failure in self.failures],
        )
        records = self.batch_scheduler.records
        elapsed = time.perf_counter() - self.started_at
        stages = dict(self.engine.timings)
        for row in records:
            stages[row["phase"]] = stages.get(row["phase"], 0) + row["wall_seconds"]
        metrics = dict(
            total_seconds=elapsed,
            stage_seconds=stages,
            validated_hypotheses=self.selection_counts["validated"],
            outputs=len(self.scenes),
            hypotheses_per_second=self.selection_counts["validated"]
            / max(elapsed, 1e-9),
            outputs_per_second=len(self.scenes) / max(elapsed, 1e-9),
            gpu_memory_peak_observed_bytes=max(
                (r["device_used_bytes"] for r in records), default=0
            ),
            valid_slots=sum(r["valid_worlds"] for r in records),
            allocated_slots=sum(r["capacity"] for r in records),
            padding=sum(r["padding"] for r in records),
            validation_success_rate=self.selection_counts["quality_passed"]
            / max(1, self.selection_counts["validated"]),
            before_deduplication=len(self.qualified_scenes),
            after_deduplication=len(self.scenes),
        )
        metrics["batch_utilization"] = metrics["valid_slots"] / max(
            1, metrics["allocated_slots"]
        )
        if self.raw_config.get("debug_profiling", False):
            self._write_jsonl(self.output / "batch_metrics.jsonl", records)
            self._write_jsonl(self.output / "epoch_metrics.jsonl", self.epoch_metrics)
            (self.output / "gpu_profile.json").write_text(
                json.dumps(self.engine.report(), indent=2)
            )
        metrics["stage_validation"] = {
            phase: {
                "evaluated": sum(
                    r["valid_worlds"] for r in records if r["phase"] == phase
                ),
                "positive": sum(
                    r["positive_count"] for r in records if r["phase"] == phase
                ),
            }
            for phase in ("bootstrap", "dge", "final_validation")
        }
        for values in metrics["stage_validation"].values():
            values["success_rate"] = values["positive"] / max(1, values["evaluated"])
        metrics["maximum_geometries_per_simulation_batch"] = max(
            (r["geometry_count"] for r in records), default=0
        )
        metrics["maximum_geometries_per_generation_batch"] = max(
            (r["geometry_count"] for r in self.engine.gpu.batch_records), default=0
        )
        coverage = {
            "source_count": len(self.seeds),
            "attempted_sources": sorted(self.source_attempts),
            "successful_sources": sorted(
                {source for scene in self.scenes for source in scene.merged_source_ids}
            ),
            "selection": {
                **self.selection_counts,
                "after_deduplication": len(self.scenes),
            },
            "quality_threshold": self.runtime.quality_threshold,
            "combination_attempts": len(self.combination_attempts),
            "combination_count": len(self.tree_samples) * len(self.child_samples),
            "successful_combinations": len(
                {tuple(sorted(x.geometry_keys.items())) for x in self.scenes}
            ),
            "status": "covered"
            if all(
                r.final_scenes > 0
                for scheduler in (self.tree_scheduler, self.child_scheduler)
                for r in scheduler.records.values()
            )
            else "budget_exhausted",
            "scene_count": len(self.scenes),
            "tree": self.tree_scheduler.to_dict(),
            "child": self.child_scheduler.to_dict(),
            "tree_resolved": self.tree_scheduler.coverage_resolved(),
            "child_resolved": self.child_scheduler.coverage_resolved(),
        }
        (self.output / "coverage_report.json").write_text(
            json.dumps(coverage, indent=2), encoding="utf-8"
        )
        metrics["stage_seconds"]["export"] = time.perf_counter() - export_start
        metrics["total_seconds"] = time.perf_counter() - self.started_at
        metrics["hypotheses_per_second"] = (
            metrics["validated_hypotheses"] / metrics["total_seconds"]
        )
        metrics["outputs_per_second"] = len(self.scenes) / metrics["total_seconds"]
        (self.output / "metrics.json").write_text(json.dumps(metrics, indent=2))

    @staticmethod
    def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def _refine_contexts(
        self, contexts: Sequence[RefinementContext]
    ) -> tuple[list[StageBranch], list[FinalCandidate]]:
        if not contexts:
            return [], []
        stage = contexts[0].generated.pairing.stage
        simulated, kinematic, required, forbidden = self._stage_runtime(stage)
        count = self.runtime.dge.proposals_per_round
        slack = 1.0 + self.runtime.dge.bound_slack
        emitters = []
        for context in contexts:
            bounds = np.tile(
                np.asarray((-slack, slack), dtype=np.float64),
                (context.pool.solution_dim, 1),
            )
            emitters.append(
                SeededPhysicsFeedbackEmitter(
                    context.pool,
                    bounds=bounds,
                    batch_size=count,
                    sigma=self.runtime.dge.sigma,
                    direct_seed_count=count // 2,
                    seed=_stable_seed(
                        context.generated.pairing.pairing_id, self.runtime.seed
                    ),
                )
            )
        for round_index in range(1, self.runtime.dge.max_rounds + 1):
            hypotheses: list[WorldHypothesis] = []
            solutions_by_context: list[np.ndarray] = []
            active_by_context: list[bool] = []
            for context, emitter in zip(contexts, emitters):
                active = not context.done
                active_by_context.append(active)
                if active:
                    solutions = emitter.ask()
                else:
                    solutions = np.empty((0, context.pool.solution_dim))
                solutions_by_context.append(solutions)
                geometry = context.best_hypothesis.geometries
                for solution in solutions:
                    hypothesis = context.generated.codec.decode(solution)
                    hypothesis.geometries = dict(geometry)
                    hypotheses.append(hypothesis)
            evaluation = self.batch_scheduler.evaluate(
                hypotheses,
                phase="dge",
                max_worlds=(
                    self.runtime.batch.stage_1_max_worlds
                    if stage.index == 0
                    else self.runtime.batch.stage_2_max_worlds
                ),
                simulated_objects=simulated,
                objective_objects=stage.unit,
                kinematic_objects=kinematic,
                required_contact_pairs=required,
                forbidden_contact_pairs=forbidden,
                duration=self.runtime.bootstrap_duration,
            )
            offset = 0
            for context_index, context in enumerate(contexts):
                local_solutions = solutions_by_context[context_index]
                if not active_by_context[context_index]:
                    continue
                pool_solutions = []
                pool_objectives = []
                local_snapshots = []
                local_lineages = []
                round_lineage = replace(
                    context.best_lineage,
                    generation_method="dge",
                    dge_round=round_index,
                )
                for local_index in range(count):
                    global_index = offset + local_index
                    round_lineage = replace(
                        round_lineage,
                        hypothesis_id=f"{context.generated.pairing.pairing_id}:dge:{round_index}:{local_index}",
                    )
                    local_lineages.append(round_lineage)
                    snapshot = _physics_snapshot(evaluation, global_index, required)
                    local_snapshots.append(snapshot)
                    if not snapshot.positive:
                        continue
                    sampled = hypotheses[global_index]
                    solution = local_solutions[local_index]
                    if stage.index == self.final_stage.index:
                        context.eligible.append(
                            EvaluatedCandidate(
                                sampled.copy(), solution.copy(), snapshot, round_lineage
                            )
                        )
                    pool_solutions.append(solution)
                    pool_objectives.append(snapshot.quality)
                    if snapshot.quality > context.best_snapshot.quality:
                        context.best_hypothesis = sampled.copy()
                        context.best_snapshot = snapshot
                        context.best_lineage = round_lineage
                    settled = sampled.copy()
                    for name in context.generated.codec.plan.unit:
                        settled.poses[name] = evaluation.settled_poses[global_index][
                            name
                        ].copy()
                    try:
                        settled_solution = context.generated.codec.encode(settled)
                    except (ValueError, np.linalg.LinAlgError):
                        continue
                    if np.all(np.abs(settled_solution) <= slack):
                        pool_solutions.append(settled_solution)
                        pool_objectives.append(snapshot.quality)
                context.pool.merge(
                    np.asarray(pool_solutions, dtype=np.float64).reshape(
                        -1, context.pool.solution_dim
                    ),
                    np.asarray(pool_objectives, dtype=np.float64),
                )
                top_sum = context.pool.top_k_sum(self.runtime.dge.top_k)
                if top_sum >= context.best_top_k_sum + self.runtime.dge.min_delta:
                    context.best_top_k_sum = top_sum
                    context.rounds_without_improvement = 0
                else:
                    context.rounds_without_improvement += 1
                context.rounds = round_index
                if round_index >= self.runtime.dge.min_rounds and (
                    context.best_snapshot.quality >= self.runtime.dge.success_threshold
                    or context.rounds_without_improvement >= self.runtime.dge.patience
                ):
                    context.done = True
                if self.runtime.visualization.every_dge_round:
                    self.visualization.record(
                        stage_name=stage.name,
                        phase="dge",
                        group_id=context.generated.pairing.pairing_id,
                        iteration=round_index,
                        hypotheses=hypotheses[offset : offset + count],
                        meshes=self._visualization_meshes(
                            context.generated.pairing.geometry_refs
                        ),
                        snapshots=local_snapshots,
                        lineages=local_lineages,
                        simulated_objects=simulated,
                        kinematic_objects=kinematic,
                        duration=self.runtime.bootstrap_duration,
                        queue_rollout=True,
                    )
                offset += count
            if all(context.done for context in contexts):
                break

        branches = []
        final_candidates = []
        for context in contexts:
            pairing = context.generated.pairing
            geometry_keys = {
                name: ref.key for name, ref in pairing.geometry_refs.items()
            }
            if (
                stage.index != self.final_stage.index
                and context.best_snapshot.quality < self.runtime.dge.success_threshold
            ):
                self.failures.append(
                    FailureRecord(
                        phase="dge",
                        reason="quality_below_threshold",
                        source_seed_id=pairing.source_seed.seed_id,
                        geometry_keys=geometry_keys,
                        parent_branch_id=pairing.parent_branch_id,
                        bootstrap_best=context.bootstrap_best.quality,
                        dge_best=context.best_snapshot.quality,
                        detail=self._physics_failure_reason(context.best_snapshot),
                    )
                )
                continue
            branch = StageBranch(
                branch_id=f"stage{stage.index + 1}:{pairing.pairing_id}",
                stage_index=stage.index,
                source_seed_id=pairing.source_seed.seed_id,
                hypothesis=context.best_hypothesis.copy(),
                geometry_keys=geometry_keys,
                lineage=context.best_lineage,
                bootstrap=context.bootstrap_best,
                best=context.best_snapshot,
                dge_rounds=context.rounds,
            )
            branches.append(branch)
            if stage.index == self.final_stage.index:
                qualified = sorted(
                    (
                        candidate
                        for candidate in context.eligible
                        if candidate.snapshot.positive
                    ),
                    key=lambda value: (
                        value.snapshot.quality,
                        value.lineage.dge_round,
                    ),
                    reverse=True,
                )
                for candidate in qualified:
                    final_candidates.append(
                        FinalCandidate(
                            candidate.hypothesis.copy(),
                            geometry_keys,
                            candidate.lineage,
                            candidate.snapshot,
                        )
                    )
        return branches, final_candidates
