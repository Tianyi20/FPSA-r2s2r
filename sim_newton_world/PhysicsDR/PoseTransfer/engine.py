"""Reusable contact transfer stages; visualization and dataset policy live outside."""

from __future__ import annotations
import itertools
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Sequence
import numpy as np
from ..core import PLANE, StagePlan, WorldHypothesis
from ..simulation import ValidationResult
from .contact_trace import ContactRolloutTrace
from .contacts import (
    ContactCluster,
    TopologyMesh,
    attach_surface_anchors,
    cluster_contacts,
)
from .optimizer import (
    ConvexCollisionModel,
    FixedObject,
    OptimizerConfig,
    PoseCandidate,
    build_contact_targets,
    filter_and_deduplicate,
)
from .joint_optimizer import JointPoseCandidate, filter_and_deduplicate_joint
from .gpu_optimizer import BatchedHypothesisEngine, SolveRequest
from .config import ContactConfig

TREE_PLANE = ("mug_tree", PLANE)
CUP_TREE = ("manipulated_cup", "mug_tree")


@dataclass(frozen=True)
class PhysicsMetrics:
    passed: bool
    quality: float
    motion_cost: float
    drift_cost: float
    max_penetration: float
    terminal_required_contacts: dict[str, bool]
    forbidden_contact_detected: bool
    position_drifts: dict[str, float]
    rotation_drifts_deg: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SceneCandidate:
    candidate_id: int
    parent_candidate: PoseCandidate
    child_candidate: JointPoseCandidate
    hypothesis: WorldHypothesis
    physics: PhysicsMetrics | None = None

    def with_physics(self, physics: PhysicsMetrics) -> "SceneCandidate":
        return replace(self, physics=physics)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "parent_optimization": self.parent_candidate.to_dict(),
            "child_optimization": self.child_candidate.to_dict(),
            "hypothesis": {
                "poses": {
                    name: pose.tolist() for name, pose in self.hypothesis.poses.items()
                },
                "geometry_signatures": {
                    name: geometry.signature
                    for name, geometry in self.hypothesis.geometries.items()
                },
            },
            "physics": None if self.physics is None else self.physics.to_dict(),
        }


def _source_clusters(
    trace: ContactRolloutTrace,
    source_meshes: dict[str, TopologyMesh],
    config: Mapping[str, Any],
    contact_pairs: Sequence[tuple[str, str]] = (TREE_PLANE, CUP_TREE),
    *,
    input_index: int = 0,
) -> dict[str, list[ContactCluster]]:
    common = {
        "sampled_steps": trace.sampled_steps,
        "radius": float(config.get("cluster_radius", 0.015)),
        "normal_angle_deg": float(config.get("cluster_normal_angle_deg", 55.0)),
        "min_persistence_fraction": float(config.get("min_persistence_fraction", 0.20)),
    }
    poses = trace.final_poses[input_index]
    patch_radius = float(config.get("patch_radius", 0.015))
    patch_options = {
        "patch_radius": patch_radius,
        "child_patch_radius": float(config.get("child_patch_radius", patch_radius)),
        "parent_patch_radius": float(config.get("parent_patch_radius", patch_radius)),
        "global_patch_radius": float(config.get("global_patch_radius", patch_radius)),
        "child_global_patch_radius": float(
            config.get(
                "child_global_patch_radius",
                config.get("global_patch_radius", patch_radius),
            )
        ),
        "parent_global_patch_radius": float(
            config.get(
                "parent_global_patch_radius",
                config.get("global_patch_radius", patch_radius),
            )
        ),
        "patch_normal_angle_deg": float(config.get("patch_normal_angle_deg", 35.0)),
        "patch_global_normal_angle_deg": float(
            config.get("patch_global_normal_angle_deg", 60.0)
        ),
        "patch_curvature_weight": float(config.get("patch_curvature_weight", 1.0)),
        "patch_curvature_scale_deg": float(
            config.get("patch_curvature_scale_deg", 15.0)
        ),
        "child_global_patch_extent_fraction": float(
            config.get("child_global_patch_extent_fraction", 0.0)
        ),
        "parent_global_patch_extent_fraction": float(
            config.get("parent_global_patch_extent_fraction", 0.0)
        ),
        "stretch_quantile": float(config.get("stretch_quantile", 0.90)),
        "stretch_ratio_min": float(config.get("stretch_ratio_min", 0.50)),
        "stretch_ratio_max": float(config.get("stretch_ratio_max", 2.50)),
    }
    output = {}
    for child, parent in contact_pairs:
        output[f"{child}->{parent}"] = attach_surface_anchors(
            cluster_contacts(
                trace.samples_for(input_index), child=child, parent=parent, **common
            ),
            source_meshes,
            poses,
            **patch_options,
        )
    for child, parent in (TREE_PLANE, CUP_TREE):
        if not output.get(f"{child}->{parent}"):
            raise RuntimeError(
                f"Diagnostic rollout found no persistent {child}/{parent} contact"
            )
    return output


def _build_scene_candidates_iter(
    source_poses: dict[str, np.ndarray],
    clusters: dict[str, list[ContactCluster]],
    target_assets,
    source_meshes,
    target_meshes,
    optimizer_config: OptimizerConfig,
    parent_hypothesis_count: int,
    child_stage: StagePlan = StagePlan(
        1, ("manipulated_cup", "static_cup"), ("mug_tree",)
    ),
) -> tuple[list[SceneCandidate], list[SceneCandidate], dict[str, Any]]:
    parent_config = replace(
        optimizer_config,
        hypothesis_count=max(1, parent_hypothesis_count),
    )
    tree_targets = build_contact_targets(
        clusters["mug_tree->Plane"],
        target_meshes,
        parent_config,
        source_meshes,
    )
    tree_collision = ConvexCollisionModel.from_geometry(
        target_assets["mug_tree"].geometry,
        vertex_limit=optimizer_config.collision_vertex_limit,
    )
    from .gpu_optimizer import SolveRequest

    geometries = {name: asset.geometry for name, asset in target_assets.items()}
    raw_tree_candidates = (
        yield [
            SolveRequest(
                tree_targets,
                {"mug_tree": source_poses["mug_tree"]},
                {"mug_tree": tree_collision},
                {PLANE: FixedObject(None, None)},
                parent_config,
                geometries,
            )
        ]
    )[0]
    tree_candidates = filter_and_deduplicate(raw_tree_candidates, parent_config)
    if not tree_candidates:
        return (
            [],
            [],
            {
                "tree": _optimizer_stage_diagnostics(raw_tree_candidates, []),
                "cup": _optimizer_stage_diagnostics([], []),
                "contact_regions": [],
                "scene_unique_count": 0,
                "contact_modes": [],
                "failure_reason": "all_parent_hypotheses_failed_contact_or_collision_gates",
            },
        )
    tree_candidates = tree_candidates[:parent_hypothesis_count]

    cup_targets = []
    for name in child_stage.unit:
        for counterpart in child_stage.conditioned_on:
            values = clusters.get(f"{name}->{counterpart}", [])
            if not values:
                raise RuntimeError(f"Missing mandatory {name}/{counterpart} contacts")
            cup_targets.extend(
                build_contact_targets(
                    values,
                    target_meshes,
                    optimizer_config,
                    source_meshes,
                    mandatory=True,
                )
            )
    for name, counterpart in itertools.combinations(child_stage.unit, 2):
        cup_targets.extend(
            build_contact_targets(
                clusters.get(f"{name}->{counterpart}", []),
                target_meshes,
                optimizer_config,
                source_meshes,
                mandatory=False,
            )
        )
    collisions = {
        name: ConvexCollisionModel.from_geometry(
            asset.geometry,
            vertex_limit=optimizer_config.collision_vertex_limit,
        )
        for name, asset in target_assets.items()
    }
    source_relative = {
        name: np.linalg.inv(source_poses["mug_tree"]) @ source_poses[name]
        for name in child_stage.unit
    }
    total_child_budget = min(
        optimizer_config.hypothesis_count, optimizer_config.max_refinement_candidates
    )
    minimum_modes = 2 if any(not target.mandatory for target in cup_targets) else 1
    if total_child_budget < minimum_modes:
        raise ValueError("Child hypothesis budget cannot cover the contact modes")
    tree_candidates = tree_candidates[: total_child_budget // minimum_modes]
    mode_diagnostics: list[dict] = []
    scenes: list[SceneCandidate] = []
    raw_scenes: list[SceneCandidate] = []
    raw_child_candidates: list[JointPoseCandidate] = []
    admitted_child_candidates: list[JointPoseCandidate] = []
    child_requests = []
    child_contexts = []
    for tree_index, tree_candidate in enumerate(tree_candidates):
        child_count = total_child_budget // len(tree_candidates) + int(
            tree_index < total_child_budget % len(tree_candidates)
        )
        child_config = replace(
            optimizer_config,
            hypothesis_count=child_count,
            max_refinement_candidates=child_count,
        )
        reference_joint = {
            name: tree_candidate.pose @ relative
            for name, relative in source_relative.items()
        }
        fixed_poses = {
            name: pose.copy()
            for name, pose in source_poses.items()
            if name not in child_stage.unit
        }
        fixed_poses["mug_tree"] = tree_candidate.pose.copy()
        fixed_objects = {
            name: FixedObject(pose, collisions[name])
            for name, pose in fixed_poses.items()
        }
        fixed_objects[PLANE] = FixedObject(None, None)
        child_requests.append(
            SolveRequest(
                cup_targets,
                reference_joint,
                {name: collisions[name] for name in child_stage.unit},
                fixed_objects,
                child_config,
                geometries,
                mode_diagnostics,
            )
        )
        child_contexts.append((tree_candidate, fixed_poses, child_config))
    child_results = yield child_requests
    for (tree_candidate, fixed_poses, child_config), child_candidates in zip(
        child_contexts, child_results
    ):
        raw_child_candidates.extend(child_candidates)
        for child_candidate in child_candidates:
            raw_scenes.append(
                SceneCandidate(
                    candidate_id=len(raw_scenes),
                    parent_candidate=tree_candidate,
                    child_candidate=child_candidate,
                    hypothesis=WorldHypothesis(
                        poses={
                            **{name: pose.copy() for name, pose in fixed_poses.items()},
                            "mug_tree": tree_candidate.pose.copy(),
                            **{
                                name: pose.copy()
                                for name, pose in child_candidate.poses.items()
                            },
                        },
                        geometries={
                            **{
                                name: asset.geometry
                                for name, asset in target_assets.items()
                            },
                            "mug_tree": target_assets["mug_tree"].geometry,
                            "manipulated_cup": target_assets[
                                "manipulated_cup"
                            ].geometry,
                        },
                    ),
                )
            )
        child_candidates = filter_and_deduplicate_joint(child_candidates, child_config)
        admitted_child_candidates.extend(child_candidates)
        for child_candidate in child_candidates:
            hypothesis = WorldHypothesis(
                poses={
                    **{name: pose.copy() for name, pose in fixed_poses.items()},
                    "mug_tree": tree_candidate.pose.copy(),
                    **{
                        name: pose.copy()
                        for name, pose in child_candidate.poses.items()
                    },
                },
                geometries={
                    **{name: asset.geometry for name, asset in target_assets.items()},
                    "mug_tree": target_assets["mug_tree"].geometry,
                    "manipulated_cup": target_assets["manipulated_cup"].geometry,
                },
            )
            scenes.append(
                SceneCandidate(
                    candidate_id=len(scenes),
                    parent_candidate=tree_candidate,
                    child_candidate=child_candidate,
                    hypothesis=hypothesis,
                )
            )
    scenes.sort(
        key=lambda candidate: (
            candidate.parent_candidate.objective_cost
            + candidate.child_candidate.objective_cost
        )
    )
    from .gpu_matching import diverse_order, tensor

    names = tuple(source_poses)
    deduplicated = []
    if scenes:
        indices = (
            diverse_order(
                tensor(
                    [
                        [scene.hypothesis.poses[name] for name in names]
                        for scene in scenes
                    ]
                ),
                tensor(
                    [
                        scene.parent_candidate.objective_cost
                        + scene.child_candidate.objective_cost
                        for scene in scenes
                    ]
                ),
                optimizer_config,
                optimizer_config.hypothesis_count,
            )
            .cpu()
            .tolist()
        )
        deduplicated = [
            replace(scenes[index], candidate_id=i) for i, index in enumerate(indices)
        ]

    diagnostics = {
        "tree": _optimizer_stage_diagnostics(raw_tree_candidates, tree_candidates),
        "cup": _optimizer_stage_diagnostics(
            raw_child_candidates, admitted_child_candidates
        ),
        "contact_regions": _contact_region_diagnostics(cup_targets),
        "scene_unique_count": len(deduplicated),
        "contact_modes": mode_diagnostics,
    }
    return deduplicated, raw_scenes, diagnostics


def _build_scene_candidates_batched(argument_sets, engine):
    """Advance every FPSA world to its next Scene Graph dependency barrier.

    Parent hypotheses, modes, scales and seeds within a barrier are independent.
    The engine partitions collision/refinement by actual geometry signatures.
    """
    jobs = [_build_scene_candidates_iter(*args) for args in argument_sets]
    ready = {i: next(job) for i, job in enumerate(jobs)}
    completed = {}
    while ready:
        indices = list(ready)
        requests = [r for i in indices for r in ready[i]]
        results = engine.solve(requests)
        offset = 0
        following = {}
        for i in indices:
            count = len(ready[i])
            try:
                following[i] = jobs[i].send(results[offset : offset + count])
            except StopIteration as done:
                completed[i] = done.value
            offset += count
        ready = following
    return [completed[i] for i in range(len(jobs))]


def _summary_stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "maximum": None}
    return {
        "mean": float(np.mean(values)),
        "maximum": float(np.max(values)),
    }


def _optimizer_stage_diagnostics(
    raw: Sequence[PoseCandidate], admitted: Sequence[PoseCandidate]
) -> dict[str, Any]:
    initial_gaps = [value for item in raw for value in item.initial_gap_errors]
    initial_normals = [
        value for item in raw for value in item.initial_normal_errors_deg
    ]
    final_gaps = [value for item in raw for value in item.gap_errors]
    final_normals = [value for item in raw for value in item.normal_errors_deg]
    return {
        "generated_count": len(raw),
        "scipy_refined_count": sum(
            not item.strategy.startswith("gpu_")
            and "no SciPy refinement" not in item.message
            and item.strategy != "planar_support_alignment"
            for item in raw
        ),
        "contact_gate_pass_count": sum(item.contact_feasible for item in raw),
        "admitted_after_gate_and_dedup_count": len(admitted),
        "correspondence_mode_count": len({item.contact_mode_id for item in raw}),
        "admitted_correspondence_mode_count": len(
            {item.contact_mode_id for item in admitted}
        ),
        "contact_relation_mode_counts": dict(
            Counter(item.contact_relation_mode for item in raw)
        ),
        "strategy_counts": dict(Counter(item.strategy for item in raw)),
        "admitted_strategy_counts": dict(Counter(item.strategy for item in admitted)),
        "global_region_scale_counts": dict(
            Counter(str(item.global_region_scale) for item in raw)
        ),
        "admitted_global_region_scale_counts": dict(
            Counter(str(item.global_region_scale) for item in admitted)
        ),
        "initial_contact_gap": _summary_stats(initial_gaps),
        "initial_normal_error_deg": _summary_stats(initial_normals),
        "final_contact_gap": _summary_stats(final_gaps),
        "final_normal_error_deg": _summary_stats(final_normals),
    }


def _contact_region_diagnostics(targets: Sequence[Any]) -> list[dict[str, Any]]:
    output = []
    for target in targets:
        source_child = target.cluster.child_anchor
        source_parent = target.cluster.parent_anchor
        output.append(
            {
                "cluster_id": target.cluster.cluster_id,
                "child_object": target.cluster.child,
                "counterpart": target.cluster.parent,
                "mandatory": target.mandatory,
                "child": {
                    "source_local_faces": len(source_child.patch_face_ids),
                    "source_global_faces": len(
                        source_child.global_patch_face_ids
                        or source_child.patch_face_ids
                    ),
                    "target_local_faces": len(target.child_anchor.patch_face_ids),
                    "target_global_faces": len(
                        target.child_anchor.global_patch_face_ids
                        or target.child_anchor.patch_face_ids
                    ),
                    "source_global_radius": source_child.global_patch_radius,
                    "target_global_radius": target.child_anchor.global_patch_radius,
                    "fpsa_local_stretch": target.child_anchor.fpsa_local_stretch,
                    "fpsa_global_stretch": target.child_anchor.fpsa_global_stretch,
                },
                "parent": {
                    "source_local_faces": len(source_parent.patch_face_ids),
                    "source_global_faces": len(
                        source_parent.global_patch_face_ids
                        or source_parent.patch_face_ids
                    ),
                    "target_local_faces": len(target.parent_anchor.patch_face_ids),
                    "target_global_faces": len(
                        target.parent_anchor.global_patch_face_ids
                        or target.parent_anchor.patch_face_ids
                    ),
                    "source_global_radius": source_parent.global_patch_radius,
                    "target_global_radius": target.parent_anchor.global_patch_radius,
                    "fpsa_local_stretch": target.parent_anchor.fpsa_local_stretch,
                    "fpsa_global_stretch": target.parent_anchor.fpsa_global_stretch,
                },
            }
        )
    return output


def _physics_validate(
    sampler,
    scenes: Sequence[SceneCandidate],
    *,
    duration: float,
    quality_threshold: float,
) -> list[SceneCandidate]:
    if not scenes:
        return []
    scene_objects = tuple(sampler.scene_graph.object_names)
    constraints = sampler.scene_graph.contact_constraints((*scene_objects, PLANE))
    evaluation = sampler.evaluator.evaluate(
        [scene.hypothesis for scene in scenes],
        simulated_objects=scene_objects,
        objective_objects=scene_objects,
        required_contact_pairs=constraints.required,
        forbidden_contact_pairs=constraints.forbidden,
        duration=duration,
    )
    output = []
    for index, scene in enumerate(scenes):
        validation = ValidationResult.from_evaluation(
            evaluation, index, quality_threshold
        )
        output.append(
            scene.with_physics(
                PhysicsMetrics(
                    passed=validation.passed,
                    quality=validation.quality,
                    motion_cost=validation.motion_cost,
                    drift_cost=validation.drift_cost,
                    max_penetration=validation.max_penetration,
                    terminal_required_contacts={
                        f"{child}->{parent}": bool(value)
                        for (child, parent), value in zip(
                            constraints.required,
                            evaluation.terminal_required_contacts[index],
                        )
                    },
                    forbidden_contact_detected=bool(
                        evaluation.forbidden_contact_detected[index]
                    ),
                    position_drifts={
                        name: float(value)
                        for name, value in zip(
                            scene_objects, evaluation.position_drifts[index]
                        )
                    },
                    rotation_drifts_deg={
                        name: float(value)
                        for name, value in zip(
                            scene_objects, evaluation.rotation_drifts_deg[index]
                        )
                    },
                )
            )
        )
    return output


def _physics_validate_grouped(
    sampler, scene_groups, *, duration, quality_threshold, batch_size
):
    rows = [
        (group, index, scene)
        for group, scenes in enumerate(scene_groups)
        for index, scene in enumerate(scenes)
    ]
    output = [[None] * len(scenes) for scenes in scene_groups]
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        validated = _physics_validate(
            sampler,
            [row[2] for row in chunk],
            duration=duration,
            quality_threshold=quality_threshold,
        )
        for (group, index, _), scene in zip(chunk, validated):
            output[group][index] = scene
    return output


class PoseTransferEngine:
    """One reusable GPU engine shared by standalone transfer and dataset stages."""

    def __init__(self, sampler, config, contacts, *, parent_hypothesis_count=1):
        self.sampler = sampler
        self.evaluator = sampler.evaluator
        self.config = config
        self.contacts = (
            contacts
            if isinstance(contacts, ContactConfig)
            else ContactConfig.from_mapping(contacts)
        )
        self.parent_hypothesis_count = int(parent_hypothesis_count)
        self.gpu = BatchedHypothesisEngine(
            self.evaluator, capacity=config.gpu_batch_size
        )
        self.source_meshes = {
            name: TopologyMesh.load(name, asset.source_path, asset.scale)
            for name, asset in sampler.assets.items()
        }
        self.collision_cache = {}
        self.geometry_cache = {}
        self.source_cache = {}
        self.timings = Counter()

    def prepare_sources(self, seeds):
        from .contact_cache import SourceContactCache

        constraints = self.sampler.scene_graph.contact_constraints(
            (*self.sampler.scene_graph.object_names, PLANE)
        )
        start = time.perf_counter()
        cache = SourceContactCache.prepare(
            evaluator=self.evaluator,
            seeds=seeds,
            assets=self.sampler.assets,
            object_names=self.sampler.scene_graph.object_names,
            required_pairs=constraints.required + constraints.allowed,
            config=self.contacts,
            cache=self.source_cache,
        )
        self.timings["source_preparation"] += time.perf_counter() - start
        return cache

    def load_geometries(self, catalog, references):
        start = time.perf_counter()
        loaded = {}
        for name, ref in references.items():
            if ref.key not in self.geometry_cache:
                self.geometry_cache[ref.key] = catalog.load(ref)
            loaded[name] = self.geometry_cache[ref.key]
        self.timings["geometry_loading"] += time.perf_counter() - start
        return loaded

    def stage_request(self, stage, source, base, loaded):
        """Build the same mandatory/optional joint request as standalone transfer."""
        # Analytic support returns one candidate; complex roots use the full budget.
        config = self.config
        meshes = {name: item.topology_mesh for name, item in loaded.items()}
        targets = []
        for name in stage.unit:
            for parent in stage.conditioned_on:
                clusters = source.pair(name, parent)
                if not clusters:
                    raise ValueError(
                        f"Missing mandatory source contacts: {name}->{parent}"
                    )
                targets.extend(
                    build_contact_targets(
                        clusters, meshes, config, self.source_meshes, mandatory=True
                    )
                )
        for name, peer in itertools.combinations(stage.unit, 2):
            targets.extend(
                build_contact_targets(
                    source.pair(name, peer),
                    meshes,
                    config,
                    self.source_meshes,
                    mandatory=False,
                )
            )
        collisions = {}
        for name, item in loaded.items():
            key = item.asset.geometry.signature
            if key not in self.collision_cache:
                self.collision_cache[key] = ConvexCollisionModel.from_geometry(
                    item.asset.geometry, vertex_limit=config.collision_vertex_limit
                )
            collisions[name] = self.collision_cache[key]
        parent = next((name for name in stage.conditioned_on if name != PLANE), PLANE)
        references = {name: pose.copy() for name, pose in base.poses.items()}
        for name in stage.unit:
            references[name] = source.source_poses[name].copy()
            if parent != PLANE:
                references[name] = (
                    base.poses[parent]
                    @ np.linalg.inv(source.source_poses[parent])
                    @ references[name]
                )
        # Root optimization intentionally contains just the root and Plane.
        fixed = (
            {
                name: FixedObject(pose.copy(), collisions[name])
                for name, pose in base.poses.items()
                if name not in stage.unit
            }
            if parent != PLANE
            else {}
        )
        fixed[PLANE] = FixedObject(None, None)
        request = SolveRequest(
            targets,
            {name: references[name] for name in stage.unit},
            {name: collisions[name] for name in stage.unit},
            fixed,
            config,
            {name: item.asset.geometry for name, item in loaded.items()},
        )
        return request, references

    def generate_stage(self, requests, *, max_complex_requests=None):
        """Return raw optimized candidates; the caller applies admission gates.

        Keep rejected candidates available for generation diagnostics before
        they are discarded. They must never be sent directly to Bootstrap.
        """
        start = time.perf_counter()
        results = self.gpu.solve(requests, max_complex_requests=max_complex_requests)
        self.timings["hypothesis_generation"] += time.perf_counter() - start
        return results

    def generate(self, argument_sets):
        return _build_scene_candidates_batched(argument_sets, self.gpu)

    def validate(self, scene_groups, **kwargs):
        return _physics_validate_grouped(self.sampler, scene_groups, **kwargs)

    def report(self):
        return {**self.gpu.report(), "engine_seconds": dict(self.timings)}

    def close(self):
        self.gpu.close()
        self.collision_cache.clear()
        self.geometry_cache.clear()
        self.source_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
