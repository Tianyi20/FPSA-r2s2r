"""End-to-end Cup-on-Rack contact-aware pose-transfer experiment."""

from __future__ import annotations

from dataclasses import asdict
import itertools
import json
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim_newton_world.PhysicsDR import QD_Sampling
from sim_newton_world.PhysicsDR.core import MeshCatalog, PLANE, WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import ValidationResult

from .contact_trace import ContactRolloutTrace, trace_contacts
from .contacts import (
    ContactCluster,
    TopologyMesh,
    detect_planar_support,
)
from .fpsa_geometry import FPSASample, geometry_pair
from .config import optimizer_config as _optimizer_config, ContactConfig
from .optimizer import (
    OptimizerConfig,
)
from .engine import PoseTransferEngine, SceneCandidate, _source_clusters, _summary_stats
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
    elif isinstance(result, list) and all(isinstance(item, Path) for item in result):
        value = [str(item) for item in result]
    elif isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], Path):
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
            not scene.physics.forbidden_contact_detected for scene in physics_scenes
        ),
        "success_at_k": bool(valid),
        "unique_valid_poses": len(valid),
        "optimization_runtime_sum": optimization_runtime,
        "physics_validation_runtime": physics_validation_runtime,
        "end_to_end_runtime": runtime,
        "optimization_stage_runtime": runtime - physics_validation_runtime,
        "physics_valid_hypotheses_per_second": len(valid) / max(runtime, 1e-9),
        "contact_gap_mean": _summary_stats(
            [value for scene in scenes for value in scene.child_candidate.gap_errors]
        )["mean"],
        "contact_normal_error_mean_deg": _summary_stats(
            [
                value
                for scene in scenes
                for value in scene.child_candidate.normal_errors_deg
            ]
        )["mean"],
        "contact_relocation_mean": _summary_stats(
            [
                value
                for scene in scenes
                for value in scene.child_candidate.relocation_distances
            ]
        )["mean"],
        "maximum_physics_penetration": float(
            max(
                (scene.physics.max_penetration for scene in scenes if scene.physics),
                default=0.0,
            )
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
            f"{composite_id} is interpreted as composite_id, not a candidate record_id"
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


def run_experiment(config: Mapping[str, Any], *, repository: str | Path) -> Path:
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
            "physics_config",
            "sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml",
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
        child_stage = next(
            stage
            for stage in sampler.scene_graph.stages
            if "manipulated_cup" in stage.unit
        )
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
            output,
            composite_id,
            trace,
            clusters,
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
        resolved_config = {
            **config,
            "output": str(output),
            "contacts": asdict(ContactConfig.from_mapping(config.get("contacts", {}))),
            "optimizer": {
                **asdict(optimizer_config),
                "parent_hypothesis_count": config.get("optimizer", {}).get(
                    "parent_hypothesis_count", 1
                ),
            },
            "physics_config_resolved": physics_config,
        }
        (output / "run_config.json").write_text(
            json.dumps(resolved_config, indent=2, default=str)
        )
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
        gpu_engine = PoseTransferEngine(
            sampler,
            optimizer_config,
            contact_config,
            parent_hypothesis_count=parent_hypothesis_count,
        )
        schedule_start = time.perf_counter()
        batched_results = gpu_engine.generate(
            [
                (
                    trace.final_poses[0],
                    clusters,
                    assets,
                    sources,
                    meshes,
                    optimizer_config,
                    parent_hypothesis_count,
                    child_stage,
                )
                for _, (assets, sources, meshes, _) in prepared_experiments
            ]
        )
        scheduling_runtime = time.perf_counter() - schedule_start
        (output / "gpu_profile.json").write_text(
            json.dumps(gpu_engine.report(), indent=2)
        )

        # Physics is grouped across FPSA worlds by the evaluator's native geometry
        # compatibility cache, and results are restored to their input experiment.
        physics_start = time.perf_counter()
        batched_validated = gpu_engine.validate(
            [result[0] for result in batched_results],
            duration=validation_duration,
            quality_threshold=quality_threshold,
            batch_size=optimizer_config.gpu_batch_size,
        )
        batched_physics_runtime = time.perf_counter() - physics_start

        for experiment_index, (name, prepared_geometry) in enumerate(
            prepared_experiments
        ):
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
                        [
                            cluster
                            for key, values in clusters.items()
                            if key.split("->")[0] in child_stage.unit
                            for cluster in values
                        ],
                        experiment_source_meshes,
                        target_meshes,
                        trace.final_poses[0],
                        visualization_config,
                    ),
                )
            scenes, raw_scenes, optimizer_diagnostics = batched_results[
                experiment_index
            ]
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
                        output / name / "visualization" / "optimization_hypotheses.png",
                        name,
                        raw_scenes,
                        target_meshes,
                        visualization_config,
                        include_physics=False,
                    ),
                )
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
                            output / name / "visualization" / "physics_rollout.mp4",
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
                    if all(
                        np.allclose(
                            scene.hypothesis.poses[obj],
                            trace.final_poses[0][obj],
                            rtol=0,
                            atol=1e-6,
                        )
                        for obj in scene_objects
                    )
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
                    [
                        WorldHypothesis(
                            poses=trace.final_poses[0],
                            geometries={
                                obj: asset.geometry
                                for obj, asset in target_assets.items()
                            },
                        )
                    ],
                    simulated_objects=scene_objects,
                    objective_objects=scene_objects,
                    required_contact_pairs=constraints.required,
                    forbidden_contact_pairs=constraints.forbidden,
                    duration=validation_duration,
                )
                control_result = ValidationResult.from_evaluation(
                    control, 0, quality_threshold
                )
                summary["identity_control"] = control_result.to_dict()
                summary["identity_control_runtime"] = (
                    time.perf_counter() - control_start
                )
                summary["identity_passed"] = bool(
                    control_result.passed and summary["success_at_k"]
                )
            experiment_dir = output / name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            (experiment_dir / "candidates.json").write_text(
                json.dumps([scene.to_dict() for scene in scenes], indent=2),
                encoding="utf-8",
            )
            (experiment_dir / "raw_optimizer_candidates.json").write_text(
                json.dumps([scene.to_dict() for scene in raw_scenes], indent=2),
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
            "multiple_cup_tree_contacts": len(clusters["manipulated_cup->mug_tree"])
            >= 2,
            "cup_tree_cluster_count": len(clusters["manipulated_cup->mug_tree"]),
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
