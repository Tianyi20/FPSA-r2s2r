"""End-to-end Cup-on-Rack contact-aware pose-transfer experiment."""

from __future__ import annotations

import itertools
import json
import math
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim_newton_world.PhysicsDR import QD_Sampling
from sim_newton_world.PhysicsDR.core import MeshCatalog, PLANE, StagePlan, WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import ValidationResult

from .contact_trace import ContactRolloutTrace, trace_contacts
from .contacts import (
    ContactCluster,
    TopologyMesh,
    attach_surface_anchors,
    cluster_contacts,
    detect_planar_support,
)
from .fpsa_geometry import FPSASample, geometry_pair
from .optimizer import (
    ConvexCollisionModel,
    FixedObject,
    OptimizerConfig,
    PoseCandidate,
    build_contact_targets,
    filter_and_deduplicate,
    optimize_pose_hypotheses,
    pose_distance,
)
from .joint_optimizer import (
    JointPoseCandidate, filter_and_deduplicate_joint, optimize_joint_pose_hypotheses,
)
from .visualization import (
    PhysicsRolloutVideoRenderer,
    PoseTransferVisualizationConfig,
    render_hypothesis_grid,
    render_source_contacts,
    render_transferred_contact_anchors,
)


TREE_PLANE = ("mug_tree", PLANE)
CUP_TREE = ("manipulated_cup", "mug_tree")


def _run_visualization(
    label: str,
    report: dict[str, Any],
    config: PoseTransferVisualizationConfig,
    action,
    *,
    record_result: bool = True,
):
    """Run one optional artifact without hiding failures from the report."""
    try:
        result = action()
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        report.setdefault("errors", {})[label] = message
        if config.strict:
            raise
        warnings.warn(
            f"Pose-transfer visualization {label!r} failed: {message}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    if not record_result:
        return result
    if isinstance(result, Path):
        value: Any = str(result)
    elif isinstance(result, list) and all(
        isinstance(item, Path) for item in result
    ):
        value = [str(item) for item in result]
    elif (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], Path)
    ):
        value = {
            "path": str(result[0]),
            "candidate_ids": list(result[1]),
        }
    else:
        try:
            json.dumps(result)
        except TypeError:
            value = type(result).__name__
        else:
            value = result
    report.setdefault("artifacts", {})[label] = value
    return result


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


def _repository_path(repository: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = repository / path
    return path.resolve()


def _load_composite(
    archive_dir: Path, composite_id: int, *, require_validated: bool
) -> WorldHypothesis:
    ledger_path = archive_dir / "composite_ledger.jsonl"
    if not ledger_path.is_file():
        raise FileNotFoundError(ledger_path)
    record = None
    for line in ledger_path.open(encoding="utf-8"):
        value = json.loads(line)
        if int(value["composite_id"]) == composite_id:
            record = value
            break
    if record is None:
        candidate_path = archive_dir / "candidate_ledger.jsonl"
        candidate_exists = False
        if candidate_path.is_file():
            candidate_exists = any(
                int(json.loads(line)["record_id"]) == composite_id
                for line in candidate_path.open(encoding="utf-8")
            )
        detail = (
            " (that number is a candidate record_id, not a composite_id)"
            if candidate_exists
            else ""
        )
        raise KeyError(f"No composite_id={composite_id} in {ledger_path}{detail}")

    if require_validated:
        validation_path = archive_dir / "physics_validation.json"
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        result = validation.get("records", {}).get(str(composite_id))
        if not result or not result.get("passed", False):
            raise ValueError(
                f"composite_id={composite_id} is not a physics-validated scene"
            )
    return WorldHypothesis(
        poses={
            name: np.asarray(pose, dtype=np.float64)
            for name, pose in record["hypothesis"]["poses"].items()
        }
    )


def _optimizer_config(data: Mapping[str, Any]) -> OptimizerConfig:
    allowed = set(OptimizerConfig.__dataclass_fields__)
    unknown = set(data) - allowed - {"parent_hypothesis_count"}
    if unknown:
        raise ValueError(f"Unknown optimizer fields: {sorted(unknown)}")
    return OptimizerConfig(**{key: value for key, value in data.items() if key in allowed})


def _source_clusters(
    trace: ContactRolloutTrace,
    source_meshes: dict[str, TopologyMesh],
    config: Mapping[str, Any],
    contact_pairs: Sequence[tuple[str, str]] = (TREE_PLANE, CUP_TREE),
) -> dict[str, list[ContactCluster]]:
    common = {
        "sampled_steps": trace.sampled_steps,
        "radius": float(config.get("cluster_radius", 0.015)),
        "normal_angle_deg": float(config.get("cluster_normal_angle_deg", 55.0)),
        "min_persistence_fraction": float(
            config.get("min_persistence_fraction", 0.20)
        ),
    }
    poses = trace.final_poses[0]
    patch_radius = float(config.get("patch_radius", 0.015))
    patch_options = {
        "patch_radius": patch_radius,
        "child_patch_radius": float(
            config.get("child_patch_radius", patch_radius)
        ),
        "parent_patch_radius": float(
            config.get("parent_patch_radius", patch_radius)
        ),
        "global_patch_radius": float(
            config.get("global_patch_radius", patch_radius)
        ),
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
        "patch_normal_angle_deg": float(
            config.get("patch_normal_angle_deg", 35.0)
        ),
        "patch_global_normal_angle_deg": float(
            config.get("patch_global_normal_angle_deg", 60.0)
        ),
        "patch_curvature_weight": float(
            config.get("patch_curvature_weight", 1.0)
        ),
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
            cluster_contacts(trace.samples_for(0), child=child, parent=parent, **common),
            source_meshes, poses, **patch_options,
        )
    for child, parent in (TREE_PLANE, CUP_TREE):
        if not output.get(f"{child}->{parent}"):
            raise RuntimeError(f"Diagnostic rollout found no persistent {child}/{parent} contact")
    return output


def _build_scene_candidates_iter(
    source_poses: dict[str, np.ndarray],
    clusters: dict[str, list[ContactCluster]],
    target_assets,
    source_meshes,
    target_meshes,
    optimizer_config: OptimizerConfig,
    parent_hypothesis_count: int,
    child_stage: StagePlan = StagePlan(1, ("manipulated_cup", "static_cup"), ("mug_tree",)),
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
    raw_tree_candidates = (yield [SolveRequest(
        tree_targets, {"mug_tree": source_poses["mug_tree"]},
        {"mug_tree": tree_collision}, {PLANE: FixedObject(None, None)},
        parent_config, geometries,
    )])[0]
    tree_candidates = filter_and_deduplicate(
        raw_tree_candidates, parent_config
    )
    if not tree_candidates:
        return [], [], {
            "tree": _optimizer_stage_diagnostics(raw_tree_candidates, []),
            "cup": _optimizer_stage_diagnostics([], []),
            "contact_regions": [], "scene_unique_count": 0, "contact_modes": [],
            "failure_reason": "all_parent_hypotheses_failed_contact_or_collision_gates",
        }
    tree_candidates = tree_candidates[:parent_hypothesis_count]

    cup_targets = []
    for name in child_stage.unit:
        for counterpart in child_stage.conditioned_on:
            values = clusters.get(f"{name}->{counterpart}", [])
            if not values:
                raise RuntimeError(f"Missing mandatory {name}/{counterpart} contacts")
            cup_targets.extend(build_contact_targets(
                values, target_meshes, optimizer_config, source_meshes, mandatory=True,
            ))
    for name, counterpart in itertools.combinations(child_stage.unit, 2):
        cup_targets.extend(build_contact_targets(
            clusters.get(f"{name}->{counterpart}", []), target_meshes,
            optimizer_config, source_meshes, mandatory=False,
        ))
    collisions = {
        name: ConvexCollisionModel.from_geometry(
            asset.geometry, vertex_limit=optimizer_config.collision_vertex_limit,
        ) for name, asset in target_assets.items()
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
    tree_candidates = tree_candidates[:total_child_budget // minimum_modes]
    mode_diagnostics: list[dict] = []
    scenes: list[SceneCandidate] = []
    raw_scenes: list[SceneCandidate] = []
    raw_child_candidates: list[JointPoseCandidate] = []
    admitted_child_candidates: list[JointPoseCandidate] = []
    child_requests = []
    child_contexts = []
    for tree_index, tree_candidate in enumerate(tree_candidates):
        child_count = (total_child_budget // len(tree_candidates)
                       + int(tree_index < total_child_budget % len(tree_candidates)))
        child_config = replace(optimizer_config, hypothesis_count=child_count,
                               max_refinement_candidates=child_count)
        reference_joint = {name: tree_candidate.pose @ relative
                           for name, relative in source_relative.items()}
        fixed_poses = {name: pose.copy() for name, pose in source_poses.items()
                       if name not in child_stage.unit}
        fixed_poses["mug_tree"] = tree_candidate.pose.copy()
        fixed_objects = {
            name: FixedObject(pose, collisions[name])
            for name, pose in fixed_poses.items()
        }
        fixed_objects[PLANE] = FixedObject(None, None)
        child_requests.append(SolveRequest(
            cup_targets, reference_joint,
            {name: collisions[name] for name in child_stage.unit}, fixed_objects,
            child_config, geometries, mode_diagnostics,
        ))
        child_contexts.append((tree_candidate, fixed_poses, child_config))
    child_results = yield child_requests
    for (tree_candidate, fixed_poses, child_config), child_candidates in zip(child_contexts, child_results):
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
                            **{name: pose.copy() for name, pose in child_candidate.poses.items()},
                        },
                        geometries={
                            **{name: asset.geometry for name, asset in target_assets.items()},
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
                    **{name: pose.copy() for name, pose in child_candidate.poses.items()},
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
    if optimizer_config.backend == "warp":
        from .gpu_matching import diverse_order, tensor
        names = tuple(source_poses)
        if scenes:
            indices = diverse_order(
                tensor([[scene.hypothesis.poses[name] for name in names] for scene in scenes]),
                tensor([scene.parent_candidate.objective_cost + scene.child_candidate.objective_cost for scene in scenes]),
                optimizer_config, optimizer_config.hypothesis_count,
            ).cpu().tolist()
            deduplicated = [replace(scenes[index], candidate_id=i) for i, index in enumerate(indices)]
        else:
            deduplicated = []
    else:
        deduplicated: list[SceneCandidate] = []
        rotation_limit = math.radians(optimizer_config.dedup_rotation_deg)
        for scene in scenes:
            if all(
                not all(
                    (distance := pose_distance(
                        existing.hypothesis.poses[name], scene.hypothesis.poses[name],
                    ))[0] < optimizer_config.dedup_translation
                    and distance[1] < rotation_limit
                    for name in scene.hypothesis.poses
                )
                for existing in deduplicated
            ):
                deduplicated.append(replace(scene, candidate_id=len(deduplicated)))
            if len(deduplicated) >= optimizer_config.hypothesis_count:
                break
    diagnostics = {
        "tree": _optimizer_stage_diagnostics(
            raw_tree_candidates, tree_candidates
        ),
        "cup": _optimizer_stage_diagnostics(
            raw_child_candidates, admitted_child_candidates
        ),
        "contact_regions": _contact_region_diagnostics(cup_targets),
        "scene_unique_count": len(deduplicated),
        "contact_modes": mode_diagnostics,
    }
    return deduplicated, raw_scenes, diagnostics


def _solve_cpu_request(request):
    if len(request.reference_poses) == 1:
        name = next(iter(request.reference_poses))
        values = optimize_pose_hypotheses(
            request.targets, request.reference_poses[name],
            child_collision=request.collisions[name], fixed_objects=request.fixed_objects,
            config=request.config, mode_diagnostics=request.mode_diagnostics,
        )
        return [JointPoseCandidate(**vars(value), poses={name: value.pose}) for value in values]
    return optimize_joint_pose_hypotheses(
        request.targets, request.reference_poses, request.collisions, request.fixed_objects,
        request.config, mode_diagnostics=request.mode_diagnostics,
    )


def _build_scene_candidates(*args, **kwargs):
    """Serial CPU baseline using the same stage dependency interface."""
    job = _build_scene_candidates_iter(*args, **kwargs)
    requests = next(job)
    while True:
        try:
            requests = job.send([_solve_cpu_request(r) for r in requests])
        except StopIteration as done:
            return done.value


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
                following[i] = jobs[i].send(results[offset:offset + count])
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
        "correspondence_mode_count": len(
            {item.contact_mode_id for item in raw}
        ),
        "admitted_correspondence_mode_count": len(
            {item.contact_mode_id for item in admitted}
        ),
        "contact_relation_mode_counts": dict(Counter(item.contact_relation_mode for item in raw)),
        "strategy_counts": dict(Counter(item.strategy for item in raw)),
        "admitted_strategy_counts": dict(
            Counter(item.strategy for item in admitted)
        ),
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
    sampler: QD_Sampling,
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


def _physics_validate_grouped(sampler, scene_groups, *, duration, quality_threshold, batch_size):
    from collections import defaultdict
    groups = defaultdict(list)
    names = tuple(sampler.scene_graph.object_names)
    output = [[None] * len(scenes) for scenes in scene_groups]
    for group, scenes in enumerate(scene_groups):
        for index, scene in enumerate(scenes):
            signature = sampler.evaluator.geometry_signature(scene.hypothesis, names)
            groups[signature].append((group, index, scene))
    for rows in groups.values():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            validated = _physics_validate(sampler, [row[2] for row in chunk],
                                          duration=duration, quality_threshold=quality_threshold)
            for (group, index, _), scene in zip(chunk, validated):
                output[group][index] = scene
    return output


def _experiment_summary(
    name: str,
    scenes: Sequence[SceneCandidate],
    runtime: float,
    physics_validation_runtime: float,
    sample_metadata: Mapping[str, FPSASample],
    requested_hypothesis_count: int,
    optimizer_diagnostics: Mapping[str, Any],
) -> dict:
    valid = [scene for scene in scenes if scene.physics and scene.physics.passed]
    physics_scenes = [scene for scene in scenes if scene.physics]
    optimization_runtime = sum(
        scene.parent_candidate.optimization_runtime
        + scene.child_candidate.optimization_runtime
        for scene in scenes
    )
    return {
        "name": name,
        "geometry_samples": {
            key: {
                "sample_id": value.sample_id,
                "sample_name": value.sample_name,
                "obj_path": str(value.obj_path),
                "coacd_path": str(value.coacd_path),
            }
            for key, value in sample_metadata.items()
        },
        "candidate_count": len(scenes),
        "requested_hypothesis_count": requested_hypothesis_count,
        "collision_filtered_unique_count": len(scenes),
        "physics_pass_count": len(valid),
        "physics_pass_rate": len(valid) / len(scenes) if scenes else 0.0,
        "physics_best_quality": float(
            max((scene.physics.quality for scene in physics_scenes), default=0.0)
        ),
        "physics_required_contacts_pass_count": sum(
            all(scene.physics.terminal_required_contacts.values())
            for scene in physics_scenes
        ),
        "physics_forbidden_clear_count": sum(
            not scene.physics.forbidden_contact_detected
            for scene in physics_scenes
        ),
        "success_at_k": bool(valid),
        "unique_valid_poses": len(valid),
        "optimization_runtime_sum": optimization_runtime,
        "physics_validation_runtime": physics_validation_runtime,
        "end_to_end_runtime": runtime,
        "optimization_stage_runtime": runtime - physics_validation_runtime,
        "physics_valid_hypotheses_per_second": len(valid) / max(runtime, 1e-9),
        "contact_gap_mean": _summary_stats([
            value for scene in scenes for value in scene.child_candidate.gap_errors])["mean"],
        "contact_normal_error_mean_deg": _summary_stats([
            value for scene in scenes for value in scene.child_candidate.normal_errors_deg])["mean"],
        "contact_relocation_mean": _summary_stats([
            value for scene in scenes for value in scene.child_candidate.relocation_distances])["mean"],
        "maximum_physics_penetration": float(
            max((scene.physics.max_penetration for scene in scenes if scene.physics), default=0.0)
        ),
        "optimizer_diagnostics": dict(optimizer_diagnostics),
    }


def _write_diagnostic(
    output: Path,
    composite_id: int,
    trace: ContactRolloutTrace,
    clusters: Mapping[str, Sequence[ContactCluster]],
    optimizer_config: OptimizerConfig = OptimizerConfig(),
) -> None:
    support = {
        name: detect_planar_support(
            values,
            distance_tolerance=optimizer_config.planar_coplanarity_tolerance,
            normal_tolerance_deg=optimizer_config.planar_normal_tolerance_deg,
        )
        for name, values in clusters.items()
    }
    payload = {
        "planar_support": {
            name: None if value is None else value.to_dict()
            for name, value in support.items()
        },
        "composite_id": composite_id,
        "seed_semantics": (
            f"{composite_id} is interpreted as composite_id, not a candidate "
            "record_id"
        ),
        "sampled_steps": trace.sampled_steps,
        "total_steps": trace.total_steps,
        "dt": trace.dt,
        "stable_window": trace.stable_window,
        "max_penetration": float(trace.max_penetrations[0]),
        "final_poses": {
            name: pose.tolist() for name, pose in trace.final_poses[0].items()
        },
        "contacts": [sample.to_dict() for sample in trace.samples],
        "clusters": {
            name: [cluster.to_dict() for cluster in values]
            for name, values in clusters.items()
        },
    }
    (output / "source_contact_diagnostic.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def run_experiment(
    config: Mapping[str, Any], *, repository: str | Path
) -> Path:
    repository = Path(repository).resolve()
    archive_config = config.get("initial_archive", {})
    archive_dir = _repository_path(
        repository,
        archive_config.get("directory", "outputs/initial_archive/ExtractCupOnRack"),
    )
    composite_id = int(archive_config.get("composite_id", 1477))
    source_hypothesis = _load_composite(
        archive_dir,
        composite_id,
        require_validated=bool(archive_config.get("require_validated", True)),
    )

    initial_config_path = _repository_path(
        repository,
        config.get(
            "physics_config", "sim_newton_world/PhysicsDR/Config_InitialArchive.yaml"
        ),
    )
    from sim_newton_world.src.config import load_config

    physics_config = load_config(initial_config_path)
    physics_config["visualization"]["enabled"] = False
    sampler = QD_Sampling(physics_config, repository=repository)
    output = _repository_path(
        repository,
        config.get("output", "outputs/contact_pose_transfer/ExtractCupOnRack"),
    )
    output.mkdir(parents=True, exist_ok=True)
    visualization_config = PoseTransferVisualizationConfig.from_mapping(
        config.get("visualization", {})
    )
    visualization_report: dict[str, Any] = {
        "enabled": visualization_config.enabled,
        "artifacts": {},
        "errors": {},
    }
    rollout_renderer: PhysicsRolloutVideoRenderer | None = None
    gpu_engine = None

    try:
        contact_config = config.get("contacts", {})
        scene_objects = tuple(sampler.scene_graph.object_names)
        child_stage = next(stage for stage in sampler.scene_graph.stages
                           if "manipulated_cup" in stage.unit)
        constraints = sampler.scene_graph.contact_constraints((*scene_objects, PLANE))
        contact_pairs = list(constraints.required)
        contact_pairs.extend(itertools.combinations(child_stage.unit, 2))
        diagnostic_start = time.perf_counter()
        trace = trace_contacts(
            sampler.evaluator,
            [source_hypothesis],
            scene_objects,
            duration=float(contact_config.get("diagnostic_duration", 1.0)),
            stable_window=float(contact_config.get("stable_window", 0.2)),
            contact_pairs=(),
        )
        source_meshes = {
            name: TopologyMesh.load(
                name, sampler.assets[name].source_path, sampler.assets[name].scale
            )
            for name in scene_objects
        }
        clusters = _source_clusters(trace, source_meshes, contact_config, contact_pairs)
        _write_diagnostic(
            output, composite_id, trace, clusters,
            _optimizer_config(config.get("optimizer", {})),
        )
        diagnostic_runtime = time.perf_counter() - diagnostic_start
        if visualization_config.enabled and visualization_config.source_contacts:
            _run_visualization(
                "source_contacts",
                visualization_report,
                visualization_config,
                lambda: render_source_contacts(
                    output
                    / "visualization"
                    / "source_contact_clustering_and_anchors.png",
                    trace,
                    clusters,
                    source_meshes,
                    trace.final_poses[0],
                    visualization_config,
                ),
            )

        optimizer_config = _optimizer_config(config.get("optimizer", {}))
        parent_hypothesis_count = int(
            config.get("optimizer", {}).get("parent_hypothesis_count", 2)
        )
        physics_validation = config.get("physics_validation", {})
        validation_duration = float(physics_validation.get("duration", 3.0))
        quality_threshold = float(
            physics_validation.get(
                "quality_threshold", sampler.validation_config.quality_threshold
            )
        )
        catalog = MeshCatalog(sampler.mesh_config)
        base_assets = {name: sampler.assets[name] for name in scene_objects}
        experiments = []

        requested_pairs: list[tuple[str, dict[str, int] | None]] = []
        if bool(config.get("run_identity", True)):
            requested_pairs.append(("source_source_identity", None))
        for pair in config.get("geometry_pairs", ()):
            requested_pairs.append(
                (
                    str(pair.get("name", "deformed_pair")),
                    {
                        "mug_tree": int(pair["mug_tree_sample_id"]),
                        "manipulated_cup": int(pair["manipulated_cup_sample_id"]),
                    },
                )
            )

        prepared_experiments = [
            (name, geometry_pair(catalog, base_assets, sample_ids))
            for name, sample_ids in requested_pairs
        ]
        gpu_engine = None
        batched_results = None
        if optimizer_config.backend == "warp":
            from .gpu_optimizer import BatchedHypothesisEngine
            gpu_engine = BatchedHypothesisEngine(sampler.evaluator, capacity=optimizer_config.gpu_batch_size)
            schedule_start = time.perf_counter()
            batched_results = _build_scene_candidates_batched([
                (trace.final_poses[0], clusters, assets, sources, meshes,
                 optimizer_config, parent_hypothesis_count, child_stage)
                for _, (assets, sources, meshes, _) in prepared_experiments
            ], gpu_engine)
            scheduling_runtime = time.perf_counter() - schedule_start
            (output / "gpu_profile.json").write_text(json.dumps(gpu_engine.report(), indent=2))
        elif optimizer_config.backend != "cpu":
            raise ValueError(f"Unknown optimizer backend: {optimizer_config.backend}")

        # Physics is grouped across FPSA worlds by the evaluator's native geometry
        # compatibility cache, and results are restored to their input experiment.
        batched_validated = None
        batched_physics_runtime = 0.0
        if batched_results is not None:
            physics_start = time.perf_counter()
            batched_validated = _physics_validate_grouped(
                sampler, [result[0] for result in batched_results],
                duration=validation_duration, quality_threshold=quality_threshold,
                batch_size=optimizer_config.gpu_batch_size,
            )
            batched_physics_runtime = time.perf_counter() - physics_start

        for experiment_index, (name, prepared_geometry) in enumerate(prepared_experiments):
            start = time.perf_counter()
            experiment_visualization: dict[str, Any] = {
                "enabled": visualization_config.enabled,
                "artifacts": {},
                "errors": {},
            }
            (
                target_assets,
                experiment_source_meshes,
                target_meshes,
                samples,
            ) = prepared_geometry
            if (
                visualization_config.enabled
                and visualization_config.transferred_anchors
            ):
                _run_visualization(
                    "transferred_contact_anchors",
                    experiment_visualization,
                    visualization_config,
                    lambda: render_transferred_contact_anchors(
                        output
                        / name
                        / "visualization"
                        / "transferred_contact_anchors.png",
                        name,
                        [cluster for key, values in clusters.items()
                         if key.split("->")[0] in child_stage.unit for cluster in values],
                        experiment_source_meshes,
                        target_meshes,
                        trace.final_poses[0],
                        visualization_config,
                    ),
                )
            if batched_results is None:
                scenes, raw_scenes, optimizer_diagnostics = _build_scene_candidates(
                    trace.final_poses[0], clusters, target_assets, experiment_source_meshes,
                    target_meshes, optimizer_config, parent_hypothesis_count, child_stage,
                )
                optimization_elapsed = time.perf_counter() - start
            else:
                scenes, raw_scenes, optimizer_diagnostics = batched_results[experiment_index]
                # Shared stage time is apportioned across experiments; total is exact.
                optimization_elapsed = scheduling_runtime / len(prepared_experiments)
            if (
                visualization_config.enabled
                and visualization_config.optimization_hypotheses
            ):
                _run_visualization(
                    "optimization_hypotheses",
                    experiment_visualization,
                    visualization_config,
                    lambda: render_hypothesis_grid(
                        output
                        / name
                        / "visualization"
                        / "optimization_hypotheses.png",
                        name,
                        raw_scenes,
                        target_meshes,
                        visualization_config,
                        include_physics=False,
                    ),
                )
            physics_start = time.perf_counter()
            if batched_validated is None:
                scenes = _physics_validate(sampler, scenes, duration=validation_duration,
                                           quality_threshold=quality_threshold)
                physics_runtime = time.perf_counter() - physics_start
            else:
                scenes = batched_validated[experiment_index]
                physics_runtime = batched_physics_runtime / len(prepared_experiments)
            runtime = optimization_elapsed + physics_runtime
            if visualization_config.enabled and visualization_config.physics_validation:
                _run_visualization(
                    "physics_validation_summary",
                    experiment_visualization,
                    visualization_config,
                    lambda: render_hypothesis_grid(
                        output
                        / name
                        / "visualization"
                        / "physics_validation_summary.png",
                        name,
                        scenes,
                        target_meshes,
                        visualization_config,
                        include_physics=True,
                    ),
                )
            if visualization_config.enabled and visualization_config.physics_rollout:
                if rollout_renderer is None:
                    created = _run_visualization(
                        "physics_rollout_renderer",
                        visualization_report,
                        visualization_config,
                        lambda: PhysicsRolloutVideoRenderer(
                            sampler.evaluator, visualization_config
                        ),
                        record_result=False,
                    )
                    if isinstance(created, PhysicsRolloutVideoRenderer):
                        rollout_renderer = created
                if rollout_renderer is not None:
                    _run_visualization(
                        "physics_rollout",
                        experiment_visualization,
                        visualization_config,
                        lambda: rollout_renderer.render(
                            output
                            / name
                            / "visualization"
                            / "physics_rollout.mp4",
                            name,
                            scenes,
                            simulated_objects=scene_objects,
                            duration=validation_duration,
                        ),
                    )
            summary = _experiment_summary(
                name,
                scenes,
                runtime,
                physics_runtime,
                samples,
                optimizer_config.hypothesis_count,
                optimizer_diagnostics,
            )
            summary["visualization"] = experiment_visualization
            if name == "source_source_identity":
                exact = [
                    scene
                    for scene in scenes
                    if all(np.allclose(scene.hypothesis.poses[obj], trace.final_poses[0][obj],
                                       rtol=0, atol=1e-6) for obj in scene_objects)
                ]
                summary["identity_reference_present"] = bool(exact)
                summary["identity_reference_physics_passed"] = bool(
                    exact and exact[0].physics and exact[0].physics.passed
                )
                # An optimizer candidate id is not an identity reference. Validate
                # the actual source pose as an independent control, outside the
                # generated-hypothesis budget and throughput metrics.
                control_start = time.perf_counter()
                control = sampler.evaluator.evaluate(
                    [WorldHypothesis(poses=trace.final_poses[0], geometries={
                        obj: asset.geometry for obj, asset in target_assets.items()})],
                    simulated_objects=scene_objects, objective_objects=scene_objects,
                    required_contact_pairs=constraints.required,
                    forbidden_contact_pairs=constraints.forbidden, duration=validation_duration,
                )
                control_result = ValidationResult.from_evaluation(control, 0, quality_threshold)
                summary["identity_control"] = control_result.to_dict()
                summary["identity_control_runtime"] = time.perf_counter() - control_start
                summary["identity_passed"] = bool(control_result.passed and summary["success_at_k"])
            experiment_dir = output / name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            (experiment_dir / "candidates.json").write_text(
                json.dumps([scene.to_dict() for scene in scenes], indent=2),
                encoding="utf-8",
            )
            (experiment_dir / "raw_optimizer_candidates.json").write_text(
                json.dumps(
                    [scene.to_dict() for scene in raw_scenes], indent=2
                ),
                encoding="utf-8",
            )
            (experiment_dir / "metrics.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            experiments.append(summary)

        report = {
            "composite_id": composite_id,
            "active_subgraph": [PLANE, *scene_objects],
            "diagnostic_runtime": diagnostic_runtime,
            "optimizer_backend": optimizer_config.backend,
            "gpu_profile": gpu_engine.report() if gpu_engine else None,
            "multiple_cup_tree_contacts": len(
                clusters["manipulated_cup->mug_tree"]
            )
            >= 2,
            "cup_tree_cluster_count": len(
                clusters["manipulated_cup->mug_tree"]
            ),
            "visualization": visualization_report,
            "experiments": experiments,
        }
        (output / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return output
    finally:
        try:
            if rollout_renderer is not None:
                rollout_renderer.close()
        finally:
            if gpu_engine is not None:
                gpu_engine.close()
            sampler.evaluator.close()
