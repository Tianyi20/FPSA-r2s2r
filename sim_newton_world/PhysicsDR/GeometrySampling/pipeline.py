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
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from tqdm.auto import tqdm

from sim_newton_world.PhysicsDR import QD_Sampling
from sim_newton_world.PhysicsDR.core import (
    PLANE,
    HypothesisCodec,
    MeshCatalog,
    StagePlan,
    WorldHypothesis,
)
from sim_newton_world.PhysicsDR.simulation import BatchEvaluation
from sim_newton_world.PhysicsDR.archive_compression import derive_relative_pose_edges
from sim_newton_world.src.config import load_config

from .catalog import FPSAGeometryCatalog, GeometrySampleRef, LoadedGeometrySample
from .config import GeometryDatasetRuntimeConfig, _positive_int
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
    GeometryAwareDeduplicator,
)
from .visualization import GeometryVisualizationManager
from .selection import passes_quality
from ..PoseTransfer.engine import PoseTransferEngine
from ..PoseTransfer.gpu_optimizer import uses_support_shortcut
from ..PoseTransfer.joint_optimizer import (
    filter_and_deduplicate_joint,
    generation_diagnostics,
)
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


@dataclass(frozen=True)
class GeometryPairing:
    pairing_id: str
    stage: StagePlan
    source_seed: ArchiveSeed
    base_hypothesis: WorldHypothesis
    geometry_refs: Mapping[str, GeometrySampleRef]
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
    """Generate a target-sized, physics-validated geometry dataset."""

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
        self.sampling = {
            "target_num_scenes": 1000,
            "batch_size": 500,
            "uniform_sampling_ratio": 0.8,
            "test_mode": False,
            "composite_ids": None,
            "sample_ids": {},
            **config.get("sampling", {}),
        }
        unknown = set(self.sampling) - {
            "target_num_scenes", "batch_size", "uniform_sampling_ratio",
            "test_mode", "composite_ids", "sample_ids"
        }
        if unknown:
            raise ValueError(f"Unknown sampling fields: {sorted(unknown)}")
        self.sampling_batch_size = _positive_int(
            self.sampling["batch_size"], "sampling.batch_size"
        )
        ratio = self.sampling["uniform_sampling_ratio"]
        if (isinstance(ratio, bool) or not isinstance(ratio, (int, float))
                or not math.isfinite(ratio) or not 0 <= ratio <= 1):
            raise ValueError("sampling.uniform_sampling_ratio must be a finite number in [0, 1]")
        self.uniform_sampling_ratio = float(ratio)
        self.test_mode = self.sampling["test_mode"]
        if not isinstance(self.test_mode, bool):
            raise ValueError("sampling.test_mode must be a boolean")
        self.target_num_scenes = (
            None if self.test_mode else _positive_int(
                self.sampling["target_num_scenes"], "sampling.target_num_scenes"
            )
        )
        self.optimizer_config = optimizer_config(config.get("optimizer", {}))
        physics_path = _repository_path(
            self.repository,
            config.get(
                "physics_config",
                "sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml",
            ),
        )
        physics_config = load_config(physics_path)
        physics_config.setdefault("visualization", {})["enabled"] = False
        physics_config["visualization"]["archive_heatmaps"] = False
        tqdm.write("[geometry_dataset] Initializing physics and pose transfer...")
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
        self.assets = self.sampler.assets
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
        unknown = set(manifests) - set(self.scene_graph.object_names)
        if unknown:
            raise ValueError(f"Unknown manifest objects: {sorted(unknown)}")
        self.final_stage = self.scene_graph.stages[-1]
        self.samples_by_object = {
            name: list(self.catalog.list_samples(name))
            for name in self.scene_graph.object_names
            if name in manifests
        }
        selected_samples = self.sampling["sample_ids"] if self.test_mode else {}
        unknown = set(selected_samples) - set(self.samples_by_object)
        if unknown:
            raise ValueError(f"Unknown sample objects: {sorted(unknown)}")
        for name, samples in self.samples_by_object.items():
            ids = selected_samples.get(name)
            if ids is not None:
                available = {ref.sample_id: ref for ref in samples}
                missing = set(ids) - set(available)
                if missing:
                    raise ValueError(f"Unknown samples for {name}: {missing}")
                samples = [available[i] for i in dict.fromkeys(ids)]
                self.samples_by_object[name] = samples
            if not samples:
                raise ValueError(f"No geometry samples selected for {name}")
        self.identity_refs = {
            name: self.catalog.identity(name) for name in self.scene_graph.object_names
        }
        self.references = {ref.key: ref for ref in self.identity_refs.values()}
        self.references.update(
            (ref.key, ref)
            for samples in self.samples_by_object.values()
            for ref in samples
        )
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
        selected_ids = self.sampling["composite_ids"] if self.test_mode else None
        if selected_ids is not None:
            available = {seed.seed_id: seed for seed in self.seeds}
            missing = set(selected_ids) - set(available)
            if missing:
                raise ValueError(
                    f"Composite IDs absent from compressed archive: {sorted(missing)}"
                )
            self.seeds = [available[i] for i in dict.fromkeys(selected_ids)]
        if not self.seeds:
            raise ValueError("No initial archive seeds were loaded")
        self.output = _repository_path(
            self.repository,
            output or config.get("output", "outputs/geometry_dataset/ExtractCupOnRack"),
        )
        self.raw_config.update(
            sampling=self.sampling,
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
        self.scenes: list[SceneRecord] = []
        self.qualified_scenes: list[SceneRecord] = []
        self.selection_counts = {"validated": 0, "quality_passed": 0}
        self.source_attempts = set()
        self.attempted_combinations: set[tuple] = set()
        self.stage_cache: dict[str, StageBranch | None] = {}
        self.geometry_counts: Counter[str] = Counter()
        self.cache_hits = 0
        self.composite_cursor = 0
        self.combination_count = len(self.seeds) * math.prod(
            len(samples) for samples in self.samples_by_object.values()
        )
        self.fallback_combinations = (
            (seed, dict(zip(self.samples_by_object, refs)))
            for refs in product(*self.samples_by_object.values())
            for seed in self.seeds
        )
        self.exhausted = False
        self.stop_reason = "combinations_exhausted"
        self.epoch_metrics: list[dict[str, Any]] = []
        optimization_plan = json.loads(
            self.scene_graph_path(physics_config).read_text(encoding="utf-8")
        )
        pose_edges = derive_relative_pose_edges(optimization_plan)
        edges = [(edge.source, edge.target) for edge in pose_edges]
        self.deduplicator = GeometryAwareDeduplicator(
            edges,
            max_scenes_per_geometry=self.runtime.coverage.max_scenes_per_geometry,
            distance_threshold=self.runtime.coverage.dedup_distance_threshold,
            translation_scale=self.runtime.coverage.translation_scale,
            rotation_scale_deg=self.runtime.coverage.rotation_scale_deg,
        )
        # Source contacts are prepared once and reused by all sampled geometries.
        tqdm.write(
            f"[geometry_dataset] Preparing source contacts: {len(self.seeds)} composites...",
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
                )
            )
        return seeds

    def _write_static_manifests(self) -> None:
        from sim_newton_world.scene_visualization import visual_assets

        (self.output / "visual_assets.json").write_text(
            json.dumps(visual_assets(self.assets), indent=2), encoding="utf-8"
        )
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
        codec = HypothesisCodec(
            pairing.stage, self.assets, reference_poses=reference_poses
        )
        return GeneratedPairing(pairing, hypotheses, lineages, codec)

    def _bootstrap_epoch(
        self,
        generated: Sequence[GeneratedPairing],
    ) -> list[RefinementContext]:
        if not generated:
            return []
        stage = generated[0].pairing.stage
        simulated, kinematic, required, forbidden = self._stage_runtime(stage)
        hypotheses = [
            hypothesis for item in generated for hypothesis in item.hypotheses
        ]
        tqdm.write(
            f"[geometry_dataset] {stage.name}: Bootstrap, {len(hypotheses)} hypotheses",
        )
        evaluation = self.batch_scheduler.evaluate(
            hypotheses,
            phase="bootstrap",
            progress_desc=f"{stage.name} Bootstrap simulation",
            max_worlds=self.runtime.batch.stage_max_worlds,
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
            # Bootstrap initializes the DGE pool: visualize it as DGE round 0.
            if self.runtime.visualization.every_dge_round:
                self.visualization.record(
                    stage_name=stage.name,
                    phase="dge",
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
                solutions.append(settled_solution)
                objectives.append(snapshot.quality)
            # Keep evaluated starts in history; only settled poses seed refinement.
            pool.update(np.asarray(solutions), np.asarray(objectives))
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

    def _record_generation_failure(self, pairing, exc):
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
        self, stage: StagePlan, pairings: Sequence[GeometryPairing]
    ) -> list[FinalCandidate]:
        """Run uncached stage work in mixed-geometry batches."""
        limits = self.runtime.batch
        max_worlds = limits.stage_max_worlds
        groups = {"support": [], "complex": []}
        for pairing in pairings:
            # None remains the cached failure marker unless refinement succeeds.
            self.stage_cache[pairing.pairing_id] = None
            try:
                request, references = self._prepare_pairing(pairing)
            except (ValueError, RuntimeError) as exc:
                self._record_generation_failure(pairing, exc)
                continue
            solver = "support" if uses_support_shortcut(request) else "complex"
            groups[solver].append((pairing, request, references))
        epochs = [
            (solver, group[start : start + capacity])
            for solver, capacity in (
                ("support", limits.max_geometries_per_support_epoch),
                ("complex", limits.max_geometries_per_complex_epoch),
            )
            for group in (groups[solver],)
            for start in range(0, len(group), capacity)
        ]
        final_candidates = []
        # These are solver chunks after cache reuse, not the outer sampling batch.
        for epoch_index, (solver, prepared) in enumerate(tqdm(
            epochs,
            desc=f"{stage.name} solver chunks",
            unit="batch",
            dynamic_ncols=True,
            disable=None,
        )):
            start = time.perf_counter()
            tqdm.write(
                f"[geometry_dataset] {stage.name}: Pose Transfer {solver} "
                f"chunk {epoch_index + 1}/{len(epochs)}, "
                f"{len(prepared)} pairings, rollout capacity={max_worlds}",
            )
            before = self.sampler.evaluator.batch_cache_stats()
            generated = []
            for pairing, request, references in prepared:
                if (
                    self.runtime.visualization.enabled
                    and self.runtime.visualization.transferred_anchors
                ):
                    self.visualization.record_anchors(
                        stage_name=stage.name,
                        group_id=pairing.pairing_id,
                        clusters=[target.cluster for target in request.targets],
                        source_meshes=self.engine.source_meshes,
                        target_meshes=self._visualization_meshes(pairing.geometry_refs),
                        reference_poses=self.contact_cache[
                            pairing.source_seed.seed_id
                        ].source_poses,
                    )
            results = self.engine.generate_stage(
                [item[1] for item in prepared],
                max_complex_requests=limits.max_geometries_per_complex_epoch,
            )
            generation_counts = []
            for (pairing, request, references), raw_candidates in zip(prepared, results):
                candidates = filter_and_deduplicate_joint(raw_candidates, request.config)
                counts = generation_diagnostics(raw_candidates, request.config)
                counts["retained_count"] = len(candidates)
                generation_counts.append(counts)
                try:
                    if not candidates:
                        # Show the best rejected poses only for debugging. Admission
                        # gates still run before any Bootstrap or DGE evaluation.
                        if (
                            raw_candidates
                            and self.runtime.visualization.enabled
                            and self.runtime.visualization.hypotheses
                        ):
                            rejected = sorted(
                                (c for c in raw_candidates if c.success),
                                key=lambda c: c.max_penetration,
                            )[: self.runtime.visualization.hypothesis_top_k]
                            if rejected:
                                debug = self._generated_pairing(
                                    pairing, rejected, references
                                )
                                self.visualization.record(
                                    stage_name=stage.name,
                                    phase="optimizer_rejected",
                                    iteration=0,
                                    group_id=pairing.pairing_id,
                                    hypotheses=debug.hypotheses,
                                    meshes=self._visualization_meshes(pairing.geometry_refs),
                                    lineages=debug.lineages,
                                )
                        detail = (
                            "No raw hypotheses generated" if not raw_candidates
                            else "All hypotheses failed contact/collision gates"
                        )
                        detail += ": " + json.dumps(counts)
                        ids = ", ".join(
                            f"{name}={ref.sample_id if ref.sample_id is not None else 'identity'}"
                            for name, ref in pairing.geometry_refs.items()
                        )
                        tqdm.write(
                            f"[geometry_dataset] {stage.name}: source={pairing.source_seed.seed_id}, "
                            f"{ids}: {detail} (rejection counts may overlap)"
                        )
                        raise ValueError(detail)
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
                    self._record_generation_failure(pairing, exc)
            tqdm.write(
                f"[geometry_dataset] {stage.name}: hypotheses "
                f"raw={sum(c['raw_count'] for c in generation_counts)}, "
                f"after gates/dedup={sum(c['retained_count'] for c in generation_counts)}"
            )
            contexts = self._bootstrap_epoch(generated)
            branches, candidates = self._refine_contexts(contexts)
            final_candidates.extend(candidates)
            self.stage_cache.update((branch.branch_id, branch) for branch in branches)
            after = self.sampler.evaluator.batch_cache_stats()
            self._flush_rollouts()
            self.epoch_metrics.append(
                {
                    "epoch": len(self.epoch_metrics),
                    "stage": stage.name,
                    "solver": solver,
                    "geometry_count": len({item[0].geometry_group_key for item in prepared}),
                    "pairing_count": len(prepared),
                    "optimizer_success_count": len(generated),
                    "raw_hypothesis_count": sum(c["raw_count"] for c in generation_counts),
                    "admitted_hypothesis_count": sum(c["retained_count"] for c in generation_counts),
                    "positive_branch_count": len(contexts),
                    "refined_success_count": len(branches),
                    "world_limit": max_worlds,
                    "wall_seconds": time.perf_counter() - start,
                    "batch_cache": self._stats_delta(before, after),
                }
            )
        return final_candidates

    def _flush_rollouts(self) -> None:
        # Replay uses a separate evaluator. Release the sampling batch first.
        if self.visualization.has_pending_rollouts:
            self.sampler.evaluator.clear_batch_cache()
        self.visualization.flush_rollouts()

    def _validate_final_candidates(self, candidates: Sequence[FinalCandidate]) -> None:
        if not candidates:
            tqdm.write("[geometry_dataset] Final validation skipped: no candidates")
            return
        tqdm.write(
            f"[geometry_dataset] Final validation: {len(candidates)} candidates, "
            f"duration={self.runtime.final_duration:g}s",
        )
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
        # Final-validation replay is independent of DGE visualization.
        # It covers validation candidates, before deduplication.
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
            self.selection_counts["quality_passed"] += 1

    def _select_scenes(self) -> list[SceneRecord]:
        # Target checks and sampling weights must use the deduplicated dataset.
        input_count = len(self.scenes) + len(self.qualified_scenes)
        # FPS replaces record metadata but preserves each hypothesis object.
        batch_hypotheses = {id(scene.hypothesis) for scene in self.qualified_scenes}
        self.scenes = self.deduplicator.select(self.scenes + self.qualified_scenes)
        batch_scenes = [scene for scene in self.scenes if id(scene.hypothesis) in batch_hypotheses]
        self.qualified_scenes.clear()
        tqdm.write(f"[geometry_dataset] FPS compression: {input_count} → {len(self.scenes)} scenes, "
        )
        self.geometry_counts = Counter(
            key for scene in self.scenes for key in scene.geometry_keys.values()
        )
        return batch_scenes

    def _visualize_scenes(self, batch_index, batch_scenes):
        settings = self.raw_config.get("scene_visualization", {})
        if not settings:
            return
        from sim_newton_world.scene_visualization import (
            SceneVisualizationConfig, save_render_input, scene_records, visual_assets,
        )
        config = SceneVisualizationConfig.from_mapping(settings)
        if config.visualize_sampling:
            from sim_newton_world.scene_visualization.sampling import render_sampling_heatmaps
            render_sampling_heatmaps(
                self.samples_by_object, self.attempted_combinations, self.scenes,
                self.output / "scene_visualization" / f"batch_{batch_index:04d}.png",
                batch_index,
            )
        if not config.visualize_configurations:
            return

        # Each batch gallery contains only its own retained outputs.
        records = scene_records([scene.to_dict() for scene in batch_scenes],
                                visual_assets(self.assets), self.catalog.manifest_snapshot())
        # The CLI renders only after this sampling process has exited.
        path = save_render_input(
            records, self.output / "scene_visualization" / f"batch_{batch_index:04d}", config
        )
        tqdm.write(f"[scene_visualization] Saved {len(records)} scenes for deferred rendering: {path}")
        return path

    @staticmethod
    def _combination_key(seed, references) -> tuple:
        return seed.seed_id, tuple(
            sorted((name, ref.key) for name, ref in references.items())
        )

    def _sample_batch(self) -> list[tuple[ArchiveSeed, dict[str, GeometrySampleRef]]]:
        """Weighted geometries, cyclic composites, then a linear exhaustion scan."""
        if self.exhausted:
            return []
        # One outer batch completes validation and FPS before sampling again.
        batch_size = self.sampling_batch_size
        probabilities = {}
        for name, samples in self.samples_by_object.items():
            weights = np.array([
                1.0 / (1 + self.geometry_counts[ref.key]) for ref in samples
            ])
            weighted_prob = weights / weights.sum()
            # Keep uniform exploration even when some geometries retain no scenes.
            ratio = self.uniform_sampling_ratio
            probabilities[name] = ratio / len(samples) + (1 - ratio) * weighted_prob
        batch = []

        def admit(seed, references):
            key = self._combination_key(seed, references)
            if key not in self.attempted_combinations:
                self.attempted_combinations.add(key)
                self.source_attempts.add(seed.seed_id)
                batch.append((seed, references))

        for _ in range(10 * batch_size):
            seed = self.seeds[self.composite_cursor % len(self.seeds)]
            self.composite_cursor += 1
            references = {
                name: samples[self.rng.choice(len(samples), p=probabilities[name])]
                for name, samples in self.samples_by_object.items()
            }
            admit(seed, references)
            if len(batch) == batch_size:
                break
        # Random repeats do not imply exhaustion. Scan the remaining product
        # lazily so rare untried combinations are eventually reached.
        while len(batch) < batch_size:
            try:
                seed, references = next(self.fallback_combinations)
            except StopIteration:
                self.exhausted = True
                break
            admit(seed, references)
        self.exhausted |= len(self.attempted_combinations) == self.combination_count
        return batch

    def _stage_pairing(self, stage, seed, selected, parent) -> GeometryPairing:
        references = (
            dict(self.identity_refs)
            if parent is None else {
                name: self.references[key] for name, key in parent.geometry_keys.items()
            }
        )
        # Geometry changes only when its object enters the plan. Condition-only
        # objects are fixed inputs and must be installed before the first stage.
        optimized = {name for item in self.scene_graph.stages for name in item.unit}
        for name, ref in selected.items():
            if name in stage.unit or name not in optimized:
                references[name] = ref
        parent_id = None if parent is None else parent.lineage.hypothesis_id
        identity = json.dumps([
            seed.seed_id, stage.index, parent_id,
            sorted((name, ref.key) for name, ref in references.items()),
        ])
        pairing_id = hashlib.sha256(identity.encode()).hexdigest()
        return GeometryPairing(
            pairing_id=pairing_id,
            stage=stage,
            source_seed=seed,
            base_hypothesis=(
                seed.hypothesis.copy() if parent is None else parent.hypothesis.copy()
            ),
            geometry_refs=references,
            parent_branch_id=parent_id,
        )

    def _generate_through_stages(self, combinations) -> list[FinalCandidate]:
        active = [(seed, selected, None) for seed, selected in combinations]
        for stage in self.scene_graph.stages:
            pairings = [
                self._stage_pairing(stage, seed, selected, parent)
                for seed, selected, parent in active
            ]
            pending = {}
            for pairing in pairings:
                if (
                    pairing.pairing_id in self.stage_cache
                    or pairing.pairing_id in pending
                ):
                    self.cache_hits += 1
                else:
                    pending[pairing.pairing_id] = pairing
            if len(pending) < len(pairings):
                tqdm.write(
                    f"[geometry_dataset] {stage.name}: {len(pending)} new pairings, "
                    f"{len(pairings) - len(pending)} cached/shared prefixes",
                )
            candidates = self._run_pairings(stage, list(pending.values()))
            if stage.index == self.final_stage.index:
                return candidates
            active = [
                (seed, selected, self.stage_cache[pairing.pairing_id])
                for (seed, selected, _), pairing in zip(active, pairings)
                if self.stage_cache[pairing.pairing_id] is not None
            ]
            if not active:
                break
        return []

    def run(self):
        self.render_inputs = []
        try:
            target = "exhaust selected inputs (test mode)" if self.test_mode else str(self.target_num_scenes)
            tqdm.write(f"[geometry_dataset] Sampling started: target={target}, output={self.output}")
            batch_index = 0
            while self.test_mode or len(self.scenes) < self.target_num_scenes:
                combinations = self._sample_batch()
                if not combinations:
                    break
                batch_index += 1
                batch_start = time.perf_counter()
                previous_count = len(self.scenes)
                tqdm.write(
                    f"[geometry_dataset] Batch {batch_index}: {len(combinations)} combinations, "
                    f"dataset={previous_count}",
                )
                for name in self.samples_by_object:
                    counts = Counter(refs[name].sample_id for _, refs in combinations)
                    tqdm.write(
                        f"[geometry_dataset] Batch {batch_index} {name}: "
                        f"sampled={sum(counts.values())}, unique_ids={len(counts)}, "
                        f"id_counts={dict(sorted(counts.items()))}"
                    )
                candidates = self._generate_through_stages(combinations)
                self._validate_final_candidates(candidates)
                passed_count = len(self.qualified_scenes)
                start = time.perf_counter()
                batch_scenes = self._select_scenes()
                self.engine.timings["deduplication"] += time.perf_counter() - start
                self._flush_rollouts()
                render_input = self._visualize_scenes(batch_index, batch_scenes)
                if render_input is not None:
                    self.render_inputs.append(str(render_input))
                tqdm.write(
                    f"[geometry_dataset] Batch {batch_index} complete: "
                    f"new_qualified={passed_count}, new_retained={len(batch_scenes)}, "
                    f"dataset={len(self.scenes)} "
                    f"(net {len(self.scenes) - previous_count:+d}), "
                    f"combinations={len(self.attempted_combinations)}/{self.combination_count}, "
                    f"elapsed={time.perf_counter() - batch_start:.1f}s",
                )
            self.stop_reason = (
                "target_reached"
                if not self.test_mode and len(self.scenes) >= self.target_num_scenes
                else "combinations_exhausted"
            )
            tqdm.write(
                f"[geometry_dataset] {self.stop_reason}: {len(self.scenes)} scenes. "
                f"Exporting to {self.output}...",
            )
            self._export()
            tqdm.write("[geometry_dataset] Export complete")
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
            before_deduplication=self.selection_counts["quality_passed"],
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
            "combination_attempts": len(self.attempted_combinations),
            "combination_count": self.combination_count,
            "successful_combinations": len({
                (source, tuple(sorted(scene.geometry_keys.items())))
                for scene in self.scenes for source in scene.merged_source_ids
            }),
            "test_mode": self.test_mode,
            "target_num_scenes": self.target_num_scenes,
            "status": self.stop_reason,
            "scene_count": len(self.scenes),
            "geometry_compression": {
                "algorithm": "fps",
                "candidate_scope": "previous_survivors_plus_new",
                "groups": self.deduplicator.group_reports,
            },
            "stage_cache_entries": len(self.stage_cache),
            "stage_cache_hits": self.cache_hits,
            "geometry_counts": {
                name: {ref.key: self.geometry_counts[ref.key] for ref in samples}
                for name, samples in self.samples_by_object.items()
            },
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
        tqdm.write(
            f"[geometry_dataset] {stage.name}: DGE, {len(contexts)} positive contexts, "
            f"up to {self.runtime.dge.max_rounds} rounds",
        )
        simulated, kinematic, required, forbidden = self._stage_runtime(stage)
        count = self.runtime.dge.proposals_per_round
        emitters = []
        for context in contexts:
            # Physical perturbation scales, independent of any reference/search box.
            sigma = np.tile(
                [self.runtime.dge.translation_sigma] * 3
                + [math.radians(self.runtime.dge.rotation_sigma_deg)] * 3,
                len(context.generated.codec.plan.unit),
            )
            emitters.append(
                SeededPhysicsFeedbackEmitter(
                    context.pool,
                    batch_size=count,
                    sigma=sigma,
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
                progress_desc=f"{stage.name} DGE {round_index}/{self.runtime.dge.max_rounds} simulation",
                max_worlds=self.runtime.batch.stage_max_worlds,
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
                    pool_solutions.append(settled_solution)
                    pool_objectives.append(snapshot.quality)
                context.pool.update(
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
                    context.rounds_without_improvement >= self.runtime.dge.patience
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
                branch_id=pairing.pairing_id,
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
