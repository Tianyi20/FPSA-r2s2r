"""SceneGraph-guided FPSA geometry dataset generation.

This controller composes the existing contact-aware optimizer and Newton batch
evaluator without changing the initial-archive QD path.  Pairings are created
stage-by-stage, bootstrap candidates must have positive physical objective, and
only then may strict branch-local DGE refinement run.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass, replace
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
from sim_newton_world.PoseTransfer.contacts import TopologyMesh
from sim_newton_world.PoseTransfer.joint_optimizer import (
    filter_and_deduplicate_joint, optimize_joint_pose_hypotheses,
)
from sim_newton_world.PoseTransfer.optimizer import (
    ConvexCollisionModel,
    FixedObject,
    OptimizerConfig,
    build_contact_targets,
)
from sim_newton_world.archive_compression import derive_relative_pose_edges
from sim_newton_world.src.config import load_config

from .catalog import FPSAGeometryCatalog, GeometrySampleRef, LoadedGeometrySample
from .config import GeometryDatasetRuntimeConfig
from .contact_cache import SourceContactCache, contact_cache_key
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


def _repository_path(repository: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (repository / path).resolve() if not path.is_absolute() else path.resolve()


def _optimizer_config(data: Mapping[str, Any]) -> OptimizerConfig:
    allowed = set(OptimizerConfig.__dataclass_fields__)
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown optimizer fields: {sorted(unknown)}")
    return OptimizerConfig(**dict(data))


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
        forbidden_contact_detected=bool(
            evaluation.forbidden_contact_detected[index]
        ),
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
    history: list[EvaluatedCandidate]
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
    """Generate a fixed-size, geometry-covered physics dataset."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        repository: str | Path,
        output: str | Path | None = None,
        resume: bool = False,
    ) -> None:
        self.raw_config = dict(config)
        self.repository = Path(repository).expanduser().resolve()
        self.runtime = GeometryDatasetRuntimeConfig.from_mapping(
            config.get("dataset_generation", {})
        )
        self.optimizer_config = _optimizer_config(config.get("optimizer", {}))
        if (
            self.optimizer_config.hypothesis_count
            != self.runtime.batch.hypotheses_per_pairing
        ):
            raise ValueError(
                "optimizer.hypothesis_count must equal "
                "dataset_generation.batch.hypotheses_per_pairing"
            )
        physics_path = _repository_path(
            self.repository,
            config.get(
                "physics_config",
                "sim_newton_world/PhysicsDR/Config_InitialArchive.yaml",
            ),
        )
        physics_config = load_config(physics_path)
        physics_config.setdefault("visualization", {})["enabled"] = False
        physics_config["visualization"]["archive_heatmaps"] = False
        self.sampler = QD_Sampling(physics_config, repository=self.repository)
        self.scene_graph = self.sampler.scene_graph
        if len(self.scene_graph.stages) != 2:
            raise ValueError(
                "The v1 dataset controller requires exactly two SceneGraph stages"
            )
        self.assets = self.sampler.assets
        self.source_meshes = {
            name: TopologyMesh.load(
                name, asset.source_path, asset.scale
            )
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
        self.seeds = self._load_archive_seeds(archive_path)
        if "initial_seeds" in expected_counts and len(self.seeds) != int(
            expected_counts["initial_seeds"]
        ):
            raise ValueError(
                f"Expected {expected_counts['initial_seeds']} initial seeds, "
                f"found {len(self.seeds)}"
            )
        if limits.get("initial_seeds") is not None:
            self.seeds = self.seeds[: int(limits["initial_seeds"])]
        if not self.seeds:
            raise ValueError("No initial archive seeds were loaded")
        self.seed_by_id = {seed.seed_id: seed for seed in self.seeds}
        self.seed_rank = {
            seed.seed_id: rank for rank, seed in enumerate(self.seeds)
        }
        self.output = _repository_path(
            self.repository,
            output or config.get("output", "outputs/geometry_dataset/ExtractCupOnRack"),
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
        self.completed_pairings: set[str] = set()
        self.epoch_metrics: list[dict[str, Any]] = []
        self._collision_cache: dict[str, ConvexCollisionModel] = {}
        optimization_plan = json.loads(
            self.scene_graph_path(physics_config).read_text(encoding="utf-8")
        )
        pose_edges = derive_relative_pose_edges(optimization_plan)
        # Plane edges are absent from archive compression; add the absolute root
        # pose so tree-only differences remain distinguishable.
        edges = [(edge.source, edge.target) for edge in pose_edges]
        self.deduplicator = GeometryAwareDeduplicator(
            edges,
            distance_threshold=self.runtime.coverage.dedup_distance_threshold,
            translation_scale=self.runtime.coverage.translation_scale,
            rotation_scale_deg=self.runtime.coverage.rotation_scale_deg,
        )
        self._write_static_manifests()
        if resume:
            self._restore_checkpoint()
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

    def _load_or_build_contact_cache(self) -> SourceContactCache:
        path = self.output / "source_contact_cache.json"
        expected = contact_cache_key(self.seeds, self.assets, self.runtime.contacts)
        if path.is_file():
            try:
                return SourceContactCache.load(path, expected_key=expected)
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
                print(f"[contact_cache] rebuilding incompatible cache: {exc}", flush=True)
        cache = SourceContactCache.build(
            evaluator=self.sampler.evaluator,
            seeds=self.seeds,
            object_names=self.scene_graph.object_names,
            required_pairs=self._source_contact_pairs(),
            assets=self.assets,
            config=self.runtime.contacts,
        )
        cache.save(path)
        return cache

    def _loaded_geometries(
        self, references: Mapping[str, GeometrySampleRef]
    ) -> dict[str, LoadedGeometrySample]:
        return {name: self.catalog.load(reference) for name, reference in references.items()}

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
        if (
            snapshot.quality < self.runtime.dge.success_threshold
            and not reasons
        ):
            reasons.append("quality_below_threshold")
        return ";".join(reasons) or "unknown_physics_failure"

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

    def _collision(self, loaded: LoadedGeometrySample) -> ConvexCollisionModel:
        signature = loaded.runtime_geometry_signature
        value = self._collision_cache.get(signature)
        if value is None:
            value = ConvexCollisionModel.from_geometry(
                loaded.asset.geometry,
                vertex_limit=self.optimizer_config.collision_vertex_limit,
            )
            self._collision_cache[signature] = value
        return value

    def _stage_runtime(
        self, stage: StagePlan
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
    ]:
        active = set(stage.unit) | {
            name for name in stage.conditioned_on if name in self.scene_graph.object_names
        }
        simulated = tuple(
            name for name in self.scene_graph.object_names if name in active
        )
        kinematic = tuple(
            name for name in stage.conditioned_on if name in self.scene_graph.object_names
        )
        constraints = stage.contact_constraints((*simulated, PLANE))
        return simulated, kinematic, constraints.required, constraints.forbidden

    def _generate_pairing(self, pairing: GeometryPairing) -> GeneratedPairing:
        stage = pairing.stage
        if not stage.conditioned_on:
            raise ValueError(f"{stage.name}: pose transfer needs a Parent Node")
        loaded = self._loaded_geometries(pairing.geometry_refs)
        target_meshes = {name: value.topology_mesh for name, value in loaded.items()}
        source = self.contact_cache[pairing.source_seed.seed_id]
        reference_poses = {
            name: pose.copy() for name, pose in pairing.base_hypothesis.poses.items()
        }
        targets = []
        for name in stage.unit:
            for counterpart in stage.conditioned_on:
                clusters = source.pair(name, counterpart)
                if not clusters:
                    raise RuntimeError(f"No persistent source contacts for {name}->{counterpart}")
                targets.extend(build_contact_targets(
                    clusters, target_meshes, self.optimizer_config, self.source_meshes,
                    mandatory=True,
                ))
        for name, counterpart in itertools.combinations(stage.unit, 2):
            targets.extend(build_contact_targets(
                source.pair(name, counterpart), target_meshes, self.optimizer_config,
                self.source_meshes, mandatory=False,
            ))
        fixed_objects = {PLANE: FixedObject(None, None)}
        for counterpart in stage.conditioned_on:
            if counterpart != PLANE:
                fixed_objects[counterpart] = FixedObject(
                    pairing.base_hypothesis.poses[counterpart], self._collision(loaded[counterpart])
                )
        parent_name = stage.conditioned_on[0]
        for name in stage.unit:
            reference_pose = source.source_poses[name].copy()
            if parent_name != PLANE:
                reference_pose = (pairing.base_hypothesis.poses[parent_name]
                                  @ np.linalg.inv(source.source_poses[parent_name])
                                  @ reference_pose)
            reference_poses[name] = reference_pose
        values = optimize_joint_pose_hypotheses(
            targets, {name: reference_poses[name] for name in stage.unit},
            collisions={name: self._collision(loaded[name]) for name in stage.unit},
            config=self.optimizer_config, fixed_objects=fixed_objects,
        )
        filtered = filter_and_deduplicate_joint(values, self.optimizer_config)
        if not filtered:
            raise RuntimeError(f"All optimized joint poses failed for {stage.unit}")

        hypotheses = []
        lineages = []
        count = self.runtime.batch.hypotheses_per_pairing
        geometry_keys = {
            name: reference.key for name, reference in pairing.geometry_refs.items()
        }
        for candidate_index in range(count):
            hypothesis = pairing.base_hypothesis.copy()
            candidate = filtered[candidate_index % len(filtered)]
            hypothesis.poses.update({name: pose.copy() for name, pose in candidate.poses.items()})
            candidate_ids = {name: candidate.candidate_id for name in stage.unit}
            hypothesis = self._geometry_hypothesis(hypothesis, pairing.geometry_refs)
            hypotheses.append(hypothesis)
            lineages.append(
                BranchLineage(
                    source_seed_id=pairing.source_seed.seed_id,
                    stage_index=stage.index,
                    geometry_keys=geometry_keys,
                    optimizer_candidate_ids=candidate_ids,
                    parent_branch_id=pairing.parent_branch_id,
                )
            )
        local_bounds = {
            name: SearchBounds(
                translation=np.full(3, self.optimizer_config.translation_bound),
                rotation=np.full(
                    3, math.radians(self.optimizer_config.rotation_bound_deg)
                ),
            )
            for name in self.scene_graph.object_names
        }
        codec = HypothesisCodec(
            stage,
            self.assets,
            local_bounds,
            reference_poses=reference_poses,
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
        evaluation = self.sampler.evaluator.evaluate(
            hypotheses,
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
            snapshots = [_physics_snapshot(evaluation, index, required) for index in local]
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
            positive = [index for index, snapshot in enumerate(snapshots) if snapshot.positive]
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
                    settled.poses[name] = evaluation.settled_poses[global_index][name].copy()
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
                    history=history,
                    best_top_k_sum=pool.top_k_sum(self.runtime.dge.top_k),
                )
            )
            offset += count
        return contexts

    def _select_refinement_contexts(
        self,
        contexts: Sequence[RefinementContext],
        scheduler: AdaptiveCoverageScheduler,
        *,
        enforce_budget: bool,
        refinement_cap: int | None,
    ) -> list[RefinementContext]:
        grouped: dict[str, list[RefinementContext]] = {}
        for context in contexts:
            grouped.setdefault(context.generated.pairing.coverage_key, []).append(context)
        selected = []
        for key, values in grouped.items():
            values.sort(key=lambda value: value.best_snapshot.quality, reverse=True)
            available = len(values)
            if enforce_budget:
                cap = (
                    self.runtime.dge.max_positive_branches_per_geometry
                    if refinement_cap is None
                    else min(
                        refinement_cap,
                        self.runtime.dge.max_positive_branches_per_geometry,
                    )
                )
                available = max(
                    0,
                    cap - scheduler.records[key].refinements,
                )
            for context in values[:available]:
                scheduler.record_refinement(key)
                selected.append(context)
        return selected

    def _refine_contexts(
        self, contexts: Sequence[RefinementContext]
    ) -> tuple[list[StageBranch], list[FinalCandidate]]:
        if not contexts:
            return [], []
        stage = contexts[0].generated.pairing.stage
        simulated, kinematic, required, forbidden = self._stage_runtime(stage)
        count = self.runtime.batch.hypotheses_per_pairing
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
                    solutions = np.repeat(context.pool.solutions[:1], count, axis=0)
                solutions_by_context.append(solutions)
                geometry = context.best_hypothesis.geometries
                for solution in solutions:
                    hypothesis = context.generated.codec.decode(solution)
                    hypothesis.geometries = dict(geometry)
                    hypotheses.append(hypothesis)
            evaluation = self.sampler.evaluator.evaluate(
                hypotheses,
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
                    offset += count
                    continue
                pool_solutions = []
                pool_objectives = []
                local_snapshots = []
                round_lineage = replace(
                    context.best_lineage,
                    optimizer_candidate_ids={},
                    dge_round=round_index,
                    padded=False,
                )
                for local_index in range(count):
                    global_index = offset + local_index
                    snapshot = _physics_snapshot(evaluation, global_index, required)
                    local_snapshots.append(snapshot)
                    if not snapshot.positive:
                        continue
                    sampled = hypotheses[global_index]
                    solution = local_solutions[local_index]
                    context.history.append(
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
                        settled.poses[name] = evaluation.settled_poses[global_index][name].copy()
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
                        lineages=[round_lineage] * count,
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
            if context.best_snapshot.quality < self.runtime.dge.success_threshold:
                self.failures.append(
                    FailureRecord(
                        phase="dge",
                        reason="quality_below_threshold",
                        source_seed_id=pairing.source_seed.seed_id,
                        geometry_keys=geometry_keys,
                        parent_branch_id=pairing.parent_branch_id,
                        bootstrap_best=max(
                            candidate.snapshot.quality for candidate in context.history
                        ),
                        dge_best=context.best_snapshot.quality,
                        detail=self._physics_failure_reason(
                            context.best_snapshot
                        ),
                    )
                )
                continue
            branch = StageBranch(
                branch_id=f"stage{stage.index + 1}:{pairing.pairing_id}",
                stage_index=stage.index,
                source_seed_id=pairing.source_seed.seed_id,
                hypothesis=context.best_hypothesis.copy(),
                geometry_keys=geometry_keys,
                lineage=replace(context.best_lineage, dge_round=context.rounds),
                bootstrap=max(
                    (
                        candidate.snapshot
                        for candidate in context.history
                        if candidate.lineage.dge_round == 0
                    ),
                    key=lambda value: value.quality,
                ),
                best=context.best_snapshot,
                dge_rounds=context.rounds,
            )
            branches.append(branch)
            if stage.index == self.final_stage.index:
                qualified = sorted(
                    (
                        candidate
                        for candidate in context.history
                        if candidate.snapshot.quality
                        >= self.runtime.dge.success_threshold
                        and candidate.lineage.dge_round > 0
                    ),
                    key=lambda value: (
                        value.snapshot.quality,
                        value.lineage.dge_round,
                    ),
                    reverse=True,
                )
                seen: set[bytes] = set()
                for candidate in qualified:
                    key = np.round(candidate.solution, 9).tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    final_candidates.append(
                        FinalCandidate(
                            candidate.hypothesis.copy(),
                            geometry_keys,
                            candidate.lineage,
                            candidate.snapshot,
                        )
                    )
                    if len(seen) >= self.runtime.coverage.final_candidates_per_branch:
                        break
        return branches, final_candidates

    @staticmethod
    def _stats_delta(
        before: Mapping[str, float | int], after: Mapping[str, float | int]
    ) -> dict[str, float | int]:
        return {
            key: after[key] - before.get(key, 0)
            for key in after
            if key != "live_entries"
        } | {"live_entries": after["live_entries"]}

    def _run_pairings(
        self,
        stage: StagePlan,
        pairings: Sequence[GeometryPairing],
        scheduler: AdaptiveCoverageScheduler,
        *,
        enforce_refinement_budget: bool = True,
        refinement_cap: int | None = None,
    ) -> list[StageBranch]:
        pending = [
            pairing for pairing in pairings if pairing.pairing_id not in self.completed_pairings
        ]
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
            max_worlds=max_worlds,
            worlds_per_pairing=self.runtime.batch.hypotheses_per_pairing,
        )
        all_branches = []
        for packed in epochs:
            start = time.perf_counter()
            before = self.sampler.evaluator.batch_cache_stats()
            generated = []
            for pairing in packed.pairings:
                try:
                    item = self._generate_pairing(pairing)
                    generated.append(item)
                    self.visualization.record(
                        stage_name=stage.name,
                        phase="optimizer",
                        group_id=pairing.pairing_id,
                        iteration=0,
                        hypotheses=item.hypotheses,
                        meshes=self._visualization_meshes(pairing.geometry_refs),
                        lineages=item.lineages,
                    )
                except Exception as exc:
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
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
            before_bootstrap = self.sampler.evaluator.batch_cache_stats()
            contexts = self._bootstrap_epoch(generated, scheduler)
            after_bootstrap = self.sampler.evaluator.batch_cache_stats()
            contexts = self._select_refinement_contexts(
                contexts,
                scheduler,
                enforce_budget=enforce_refinement_budget,
                refinement_cap=refinement_cap,
            )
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
                        "final_validation": self._stats_delta(
                            after_dge, after_final
                        ),
                    },
                }
            )
            self._write_checkpoint()
        return all_branches

    def _validate_final_candidates(
        self, candidates: Sequence[FinalCandidate]
    ) -> None:
        if not candidates:
            return
        constraints = self.scene_graph.contact_constraints(
            (*self.scene_graph.object_names, PLANE)
        )
        batch_size = self.runtime.batch.final_max_worlds
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            evaluation = self.sampler.evaluator.evaluate(
                [candidate.hypothesis for candidate in batch],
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
                    references = {
                        name: self.references[key] for name, key in signature
                    }
                    identity = json.dumps(
                        [batch[index].lineage.to_dict() for index in indices],
                        sort_keys=True,
                    )
                    group_token = hashlib.sha256(
                        identity.encode("utf-8")
                    ).hexdigest()[:12]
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
                if snapshot.quality < self.runtime.dge.success_threshold:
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
                )
                if not self.deduplicator.add(scene):
                    continue
                self.scenes.append(scene)
                tree_key = candidate.geometry_keys[self.tree_object]
                child_key = candidate.geometry_keys[self.child_object]
                self.tree_scheduler.record_scene(tree_key)
                self.child_scheduler.record_scene(child_key)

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
            parent_branch_id=parent.branch_id,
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
        for tier_index, target in enumerate(tiers):
            pairings = []
            for sample in self.tree_scheduler.ordered_samples():
                if self._branches_for_tree(sample.key):
                    continue
                record = self.tree_scheduler.records[sample.key]
                if record.status == "exhausted":
                    continue
                needed = max(0, target - record.attempts)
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
                refinement_cap=min(
                    self.runtime.dge.max_positive_branches_per_geometry,
                    2 ** (tier_index + 1),
                ),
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
            raise RuntimeError("No physically valid Stage-1 branches are available")
        for tier_index, target in enumerate(
            self.runtime.coverage.child_attempt_tiers
        ):
            pairings = []
            for sample in self.child_scheduler.ordered_samples():
                record = self.child_scheduler.records[sample.key]
                if record.status in {"success", "exhausted"}:
                    continue
                needed = max(0, target - record.attempts)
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
                refinement_cap=min(
                    self.runtime.dge.max_positive_branches_per_geometry,
                    2**tier_index,
                ),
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
                    pairing = self._stage2_pairing(
                        cup, parent, coverage_key=tree.key
                    )
                    if pairing.pairing_id in self.completed_pairings:
                        continue
                    pairings.append(pairing)
                    if len(pairings) >= 32:
                        break
                if len(pairings) >= 32:
                    break
            self._run_pairings(
                self.final_stage, pairings, self.tree_scheduler
            )
            if self.tree_scheduler.records[tree.key].final_scenes == 0:
                self.tree_scheduler.exhaust(
                    tree.key,
                    "no full-scene success after diverse child-geometry refinement",
                )

    def _fill_dataset(self) -> None:
        capacity = (
            self.runtime.batch.stage_2_max_worlds
            // self.runtime.batch.hypotheses_per_pairing
        )
        while len(self.scenes) < self.runtime.coverage.target_scenes:
            parents = [
                branch
                for branch in self._ordered_parent_branches()
                if self.tree_scheduler.records[
                    branch.geometry_keys[self.tree_object]
                ].status
                == "success"
            ]
            samples = [
                sample
                for sample in self.child_scheduler.ordered_samples()
                if self.child_scheduler.records[sample.key].status == "success"
            ]
            pairings = []
            for sample in samples:
                for parent in parents:
                    pairing = self._stage2_pairing(sample, parent)
                    if pairing.pairing_id in self.completed_pairings:
                        continue
                    pairings.append(pairing)
                    if len(pairings) >= capacity:
                        break
                if len(pairings) >= capacity:
                    break
            if not pairings:
                break
            before = len(self.scenes)
            self._run_pairings(
                self.final_stage,
                pairings,
                self.child_scheduler,
                enforce_refinement_budget=False,
            )
            print(
                f"[dataset_fill] scenes={len(self.scenes)}/"
                f"{self.runtime.coverage.target_scenes}, added={len(self.scenes) - before}",
                flush=True,
            )

    def run(self) -> Path:
        try:
            self._run_stage1_coverage()
            self._run_child_coverage()
            self._cover_tree_geometries()
            self._fill_dataset()
            self._write_checkpoint()
            if len(self.scenes) < self.runtime.coverage.target_scenes:
                raise RuntimeError(
                    f"Dataset exhausted at {len(self.scenes)} unique scenes; "
                    f"target is {self.runtime.coverage.target_scenes}"
                )
            if not self.tree_scheduler.coverage_resolved():
                raise RuntimeError("Tree geometry coverage remains unresolved")
            if not self.child_scheduler.coverage_resolved():
                raise RuntimeError("Child geometry coverage remains unresolved")
            return self.output
        finally:
            try:
                self.visualization.close()
            finally:
                self.sampler.evaluator.close()

    def _write_checkpoint(self) -> None:
        self._write_jsonl(
            self.output / "scenes.jsonl", [scene.to_dict() for scene in self.scenes]
        )
        self._write_jsonl(
            self.output / "failures.jsonl",
            [failure.to_dict() for failure in self.failures],
        )
        self._write_jsonl(
            self.output / "stage1_branches.jsonl",
            [branch.to_dict() for branch in self.stage1_branches],
        )
        self._write_jsonl(self.output / "epoch_metrics.jsonl", self.epoch_metrics)
        coverage = {
            "target_scenes": self.runtime.coverage.target_scenes,
            "scene_count": len(self.scenes),
            "tree": self.tree_scheduler.to_dict(),
            "child": self.child_scheduler.to_dict(),
            "tree_resolved": self.tree_scheduler.coverage_resolved(),
            "child_resolved": self.child_scheduler.coverage_resolved(),
        }
        (self.output / "coverage_report.json").write_text(
            json.dumps(coverage, indent=2), encoding="utf-8"
        )
        checkpoint = {
            "version": 3,
            "pose_optimization": "joint_6dof_per_object",
            "completed_pairings": sorted(self.completed_pairings),
            "rng_state": self.rng.bit_generator.state,
            "tree_coverage": self.tree_scheduler.to_dict(),
            "child_coverage": self.child_scheduler.to_dict(),
            "stage1_branches": [branch.to_dict() for branch in self.stage1_branches],
            "scenes": [scene.to_dict() for scene in self.scenes],
            "failures": [failure.to_dict() for failure in self.failures],
            "epoch_metrics": self.epoch_metrics,
        }
        temporary = self.output / "checkpoint.json.tmp"
        temporary.write_text(json.dumps(checkpoint), encoding="utf-8")
        temporary.replace(self.output / "checkpoint.json")

    @staticmethod
    def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def _hypothesis_from_checkpoint(
        self, data: Mapping[str, Any], geometry_keys: Mapping[str, str]
    ) -> WorldHypothesis:
        hypothesis = hypothesis_from_poses(data)
        references = {name: self.references[key] for name, key in geometry_keys.items()}
        return self._geometry_hypothesis(hypothesis, references)

    @staticmethod
    def _snapshot_from_dict(data: Mapping[str, Any] | None) -> PhysicsSnapshot | None:
        return None if data is None else PhysicsSnapshot(**dict(data))

    def _restore_checkpoint(self) -> None:
        path = self.output / "checkpoint.json"
        if not path.is_file():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("version", -1)) != 3:
            raise ValueError(
                f"Unsupported checkpoint version: {path}; use a new output directory "
                "for simultaneous joint-node pose transfer"
            )
        if payload.get("pose_optimization") != "joint_6dof_per_object":
            raise ValueError("Checkpoint pose_optimization does not match simultaneous joint optimization")
        self.completed_pairings = set(payload.get("completed_pairings", ()))
        self.rng.bit_generator.state = payload["rng_state"]
        self.tree_scheduler.restore(payload.get("tree_coverage", {}))
        self.child_scheduler.restore(payload.get("child_coverage", {}))
        self.stage1_branches = []
        for raw in payload.get("stage1_branches", ()):
            lineage = BranchLineage(**raw["lineage"])
            geometry_keys = dict(raw["geometry_keys"])
            self.stage1_branches.append(
                StageBranch(
                    branch_id=str(raw["branch_id"]),
                    stage_index=int(raw["stage_index"]),
                    source_seed_id=int(raw["source_seed_id"]),
                    hypothesis=self._hypothesis_from_checkpoint(
                        raw["hypothesis"], geometry_keys
                    ),
                    geometry_keys=geometry_keys,
                    lineage=lineage,
                    bootstrap=self._snapshot_from_dict(raw.get("bootstrap")),
                    best=self._snapshot_from_dict(raw.get("best")),
                    dge_rounds=int(raw.get("dge_rounds", 0)),
                )
            )
        self.scenes = []
        for raw in payload.get("scenes", ()):
            geometry_keys = dict(raw["geometry_keys"])
            scene = SceneRecord(
                scene_id=int(raw["scene_id"]),
                hypothesis=self._hypothesis_from_checkpoint(
                    raw["hypothesis"], geometry_keys
                ),
                geometry_keys=geometry_keys,
                lineage=BranchLineage(**raw["lineage"]),
                validation=PhysicsSnapshot(**raw["validation"]),
            )
            if self.deduplicator.add(scene):
                self.scenes.append(scene)
        self.failures = [
            FailureRecord(**raw) for raw in payload.get("failures", ())
        ]
        self.epoch_metrics = list(payload.get("epoch_metrics", ()))
