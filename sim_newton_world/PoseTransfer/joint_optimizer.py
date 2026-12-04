"""Simultaneous 6*N pose optimization of a complete Scene Graph Joint Node."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares

from .optimizer import (
    ContactTarget,
    ConvexCollisionModel,
    FixedObject,
    OptimizerConfig,
    PoseCandidate,
    _bounded_combinations,
    _contact_measurements,
    _contact_residuals,
    _global_region_scales,
    _is_contact_feasible,
    _localized_targets,
    _multi_contact_seeds,
    _scaled_global_targets,
    _select_relocations,
    _single_contact_seeds,
    apply_local_delta,
    approximate_penetration,
    contact_target_modes,
    optimize_pose_hypotheses,
    pose_distance,
)


@dataclass(frozen=True)
class JointPoseCandidate(PoseCandidate):
    """The inherited pose is a compatibility view of the first member only.

    Consumers of joint candidates must use poses, including for deduplication.
    Aggregate pose deltas report the maximum across members.
    """

    poses: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict:
        result = super().to_dict()
        result.pop("pose")
        result["poses"] = {name: pose.tolist() for name, pose in self.poses.items()}
        result["optimization_dof"] = 6 * len(self.poses)
        return result


def joint_collision_penetrations(poses, collisions, fixed_objects) -> np.ndarray:
    """Every moving/fixed pair and every unordered moving/moving pair, once."""
    depths = [
        approximate_penetration(pose, collisions[name], fixed.pose, fixed.collision)
        for name, pose in poses.items()
        for fixed in fixed_objects.values()
    ]
    depths.extend(
        approximate_penetration(poses[a], collisions[a], poses[b], collisions[b])
        for a, b in itertools.combinations(poses, 2)
    )
    return np.asarray(depths, dtype=float)


def _selections(targets, poses, fixed_poses, config):
    world = {**fixed_poses, **poses}
    return [
        _select_relocations([target], poses[target.cluster.child], world, config)[0]
        for target in targets
    ]


def _measurements(targets, selections, poses, fixed_poses, *, global_region=False):
    columns = [[], [], [], []]
    world = {**fixed_poses, **poses}
    for target, selection in zip(targets, selections):
        values = _contact_measurements(
            [target],
            [selection],
            poses[target.cluster.child],
            world,
            global_region=global_region,
        )
        for column, value in zip(columns, values):
            column.extend(value)
    return tuple(tuple(column) for column in columns)


def joint_contact_residuals(targets, selections, poses, fixed_poses, config):
    """Both endpoints of an intra-node constraint use their current variables."""
    world = {**fixed_poses, **poses}
    return [
        residual
        for target, selection in zip(targets, selections)
        for residual in _contact_residuals(
            poses[target.cluster.child],
            world,
            [target],
            [selection],
            config,
        )
    ]


def _joint_seeds(targets, reference_poses, collisions, fixed_objects, config, limit):
    """Rigid fits initialize each member; only the subsequent joint solve refines.

    Retain object-specific mandatory correspondences and sample a bounded set of
    their combinations. Intra-node correspondences are initialized in world space.
    """
    fixed_poses = {name: value.pose for name, value in fixed_objects.items()}
    names = tuple(reference_poses)
    pools = []
    for name in names:
        anchors = [t for t in targets if t.cluster.child == name and t.mandatory]
        seeds = (
            _single_contact_seeds(
                anchors[0], reference_poses[name], fixed_poses, config
            )
            if len(anchors) == 1
            else _multi_contact_seeds(anchors, fixed_poses, config)
        )

        def rank(seed):
            depth = approximate_penetration(
                seed.pose, collisions[name], fixed_poses, fixed_objects
            )
            return (
                sum(
                    max(0, gap / config.contact_gap_tolerance - 1)
                    for gap in seed.initial_gaps
                )
                + sum(
                    max(0, angle / config.contact_normal_tolerance_deg - 1)
                    for angle in seed.initial_normals_deg
                )
                + max(
                    0, depth / (config.collision_allowance + config.collision_scale) - 1
                ),
                seed.score,
            )

        seeds.sort(key=rank)
        # Keep distinct poses so multiple near-identical correspondences do not
        # consume the entire bounded Cartesian product.
        distinct = []
        for seed in seeds:
            if any(
                all(
                    d < bound
                    for d, bound in zip(
                        pose_distance(seed.pose, previous.pose),
                        (
                            config.dedup_translation,
                            math.radians(config.dedup_rotation_deg),
                        ),
                    )
                )
                for previous in distinct
            ):
                continue
            distinct.append(seed)
            if len(distinct) >= max(2, limit * 2):
                break
        # Source-relative pose is also useful when discrete fits are imperfect.
        pools.append(
            [
                (
                    seed.pose,
                    dict(zip((t.cluster.cluster_id for t in anchors), seed.selections)),
                )
                for seed in distinct
            ]
            + [(reference_poses[name].copy(), {})]
        )
    combos = _bounded_combinations(
        [np.arange(len(pool)) for pool in pools], max(limit * 8, 1)
    )
    # Always include the best independent rigid fits.
    combos = list(dict.fromkeys([tuple(0 for _ in names), *map(tuple, combos)]))
    global_targets = [
        replace(t, child=t.child_global, parent=t.parent_global) for t in targets
    ]
    candidates = []
    for combo in combos:
        poses = {name: pools[i][int(combo[i])][0] for i, name in enumerate(names)}
        selected = _selections(global_targets, poses, fixed_poses, config)
        anchored = {
            key: value
            for i, index in enumerate(combo)
            for key, value in pools[i][int(index)][1].items()
        }
        selected = tuple(
            anchored.get(t.cluster.cluster_id, value)
            for t, value in zip(targets, selected)
        )
        gaps, normals, _, _ = _measurements(
            targets,
            selected,
            poses,
            fixed_poses,
            global_region=True,
        )
        depth = float(
            np.max(
                joint_collision_penetrations(poses, collisions, fixed_objects),
                initial=0,
            )
        )
        score = (
            sum(max(0, g / config.contact_gap_tolerance - 1) for g in gaps)
            + sum(max(0, n / config.contact_normal_tolerance_deg - 1) for n in normals)
            + max(0, depth / (config.collision_allowance + config.collision_scale) - 1)
        )
        candidates.append((score, poses, selected))
    candidates.sort(key=lambda item: item[0])
    return candidates[:limit]


def _refine_joint_seed(
    targets, seed_poses, selections, reference_poses, collisions, fixed_objects, config
):
    start = time.perf_counter()
    names = tuple(reference_poses)
    fixed_poses = {name: obj.pose for name, obj in fixed_objects.items()}
    initial = _measurements(
        targets, selections, seed_poses, fixed_poses, global_region=True
    )
    local_targets = _localized_targets(targets, selections, config)
    selected = [(0, 0)] * len(local_targets)
    lower = np.tile(
        [-config.translation_bound] * 3
        + [-math.radians(config.rotation_bound_deg)] * 3,
        len(names),
    )
    delta = np.zeros(6 * len(names))

    def decode(value):
        return {
            name: apply_local_delta(seed_poses[name], value[6 * i : 6 * i + 6])
            for i, name in enumerate(names)
        }

    def solve(selection, value):
        def residual(value):
            poses = decode(value)
            values = joint_contact_residuals(
                local_targets, selection, poses, fixed_poses, config
            )
            depths = joint_collision_penetrations(poses, collisions, fixed_objects)
            values.append(
                math.sqrt(config.collision_weight)
                * np.maximum(0, depths - config.collision_allowance)
                / config.collision_scale
            )
            return np.concatenate(values)

        return least_squares(
            residual,
            value,
            bounds=(lower, -lower),
            max_nfev=config.max_nfev,
            method="trf",
        )

    result = None
    solved_selection = None
    for _ in range(config.outer_iterations):
        result = solve(selected, delta)
        delta = result.x
        solved_selection = tuple(selected)
        updated = _selections(local_targets, decode(delta), fixed_poses, config)
        if updated == selected:
            break
        selected = updated
    if result is None or tuple(selected) != solved_selection:
        result = solve(selected, delta)
        delta = result.x
    poses = decode(delta)
    gaps, normals, relocations, contacts = _measurements(
        local_targets, selected, poses, fixed_poses
    )
    depth = float(
        np.max(
            joint_collision_penetrations(poses, collisions, fixed_objects), initial=0
        )
    )
    distances = [pose_distance(reference_poses[name], poses[name]) for name in names]
    return JointPoseCandidate(
        candidate_id=0,
        pose=poses[names[0]],
        poses=poses,
        contact_subset=tuple(t.cluster.cluster_id for t in targets),
        gap_errors=gaps,
        normal_errors_deg=normals,
        relocation_distances=relocations,
        max_penetration=depth,
        pose_translation_delta=max(d[0] for d in distances),
        pose_rotation_delta_deg=math.degrees(max(d[1] for d in distances)),
        objective_cost=float(result.cost),
        optimization_runtime=time.perf_counter() - start,
        success=bool(
            result.success and all(np.isfinite(p).all() for p in poses.values())
        ),
        message=str(result.message),
        selected_contacts=contacts,
        strategy="joint_contact_matching",
        initial_gap_errors=initial[0],
        initial_normal_errors_deg=initial[1],
        contact_feasible=_is_contact_feasible(gaps, normals, depth, config),
    )


def optimize_joint_pose_hypotheses(
    targets: Sequence[ContactTarget],
    reference_poses: Mapping[str, np.ndarray],
    collisions: Mapping[str, ConvexCollisionModel],
    fixed_objects: Mapping[str, FixedObject],
    config: OptimizerConfig = OptimizerConfig(),
    *,
    mode_diagnostics: list[dict] | None = None,
    batch_engine=None,
    geometries: Mapping | None = None,
) -> list[JointPoseCandidate]:
    """Optimize 6*N variables with all mandatory contacts and optional intra modes."""
    if config.backend == "warp":
        if batch_engine is None or geometries is None:
            raise ValueError("Warp optimization requires batch_engine and geometries; no CPU fallback is performed")
        from .gpu_optimizer import SolveRequest
        request = SolveRequest(list(targets), dict(reference_poses), dict(collisions),
                               dict(fixed_objects), config, dict(geometries),
                               mode_diagnostics if mode_diagnostics is not None else [])
        return batch_engine.solve([request])[0]
    names = set(reference_poses)
    if not names or names != set(collisions) or names & set(fixed_objects):
        raise ValueError(
            "Moving poses/collisions must match and be disjoint from fixed objects"
        )
    for target in targets:
        child, parent = target.cluster.child, target.cluster.parent
        if (
            child not in names
            or parent not in names | set(fixed_objects)
            or child == parent
        ):
            raise ValueError(f"Invalid joint contact endpoints: {child}->{parent}")
        if target.mandatory != (parent in fixed_objects):
            raise ValueError(
                "Inter-node contacts must be mandatory; intra-node contacts optional"
            )
    unsupported = names - {t.cluster.child for t in targets if t.mandatory}
    if unsupported:
        raise ValueError(
            f"Missing mandatory Parent Node contacts for: {sorted(unsupported)}"
        )
    if len(names) == 1:
        name = next(iter(reference_poses))
        values = optimize_pose_hypotheses(
            targets,
            reference_poses[name],
            child_collision=collisions[name],
            fixed_objects=fixed_objects,
            config=config,
            mode_diagnostics=mode_diagnostics,
        )
        return [
            JointPoseCandidate(**vars(value), poses={name: value.pose})
            for value in values
        ]
    keys = [
        f"{t.cluster.child}->{t.cluster.parent}:{t.cluster.cluster_id}" for t in targets
    ]
    targets = [
        replace(t, cluster=replace(t.cluster, cluster_id=i))
        for i, t in enumerate(targets)
    ]
    budget = min(config.hypothesis_count, config.max_refinement_candidates)
    modes = contact_target_modes(targets, limit=min(config.max_contact_modes, budget))
    output = []
    scales = _global_region_scales(config)
    for mode_index, mode in enumerate(modes):
        allocated = budget // len(modes) + int(mode_index < budget % len(modes))
        relation = (
            "parent_only"
            if all(t.mandatory for t in mode)
            else "parent_plus_intra_node"
        )
        anchor_keys = tuple(keys[t.cluster.cluster_id] for t in mode)
        values = []
        remaining = allocated
        for level, scale in enumerate(scales):
            level_targets = _scaled_global_targets(mode, scale, config)
            level_budget = math.ceil(remaining / (len(scales) - level))
            if not level_budget:
                break
            for _, poses, selections in _joint_seeds(
                level_targets,
                reference_poses,
                collisions,
                fixed_objects,
                config,
                level_budget,
            ):
                value = _refine_joint_seed(
                    level_targets,
                    poses,
                    selections,
                    reference_poses,
                    collisions,
                    fixed_objects,
                    config,
                )
                values.append(
                    replace(
                        value,
                        candidate_id=len(output) + len(values),
                        contact_relation_mode=relation,
                        anchor_subset=anchor_keys,
                        contact_mode_id=f"subset{mode_index}:scale{scale}:seed{len(values)}",
                        global_region_scale=scale,
                        collision_objects=tuple((*reference_poses, *fixed_objects)),
                    )
                )
                remaining -= 1
        output.extend(values)
        if mode_diagnostics is not None:
            mode_diagnostics.append(
                {
                    "mode": relation,
                    "anchors": list(anchor_keys),
                    "budget": allocated,
                    "generated_count": len(values),
                    "optimization_dof": 6 * len(names),
                    "optimized_objects": list(reference_poses),
                    "contact_gate_pass_count": sum(v.contact_feasible for v in values),
                }
            )
    return output


def filter_and_deduplicate_joint(candidates, config):
    if config.backend == "warp":
        from .gpu_matching import diverse_order, tensor
        admitted = [c for c in candidates if c.success and _is_contact_feasible(
            c.gap_errors, c.normal_errors_deg, c.max_penetration, config)]
        if not admitted:
            return []
        names = tuple(admitted[0].poses)
        if any(set(c.poses) != set(names) for c in admitted):
            raise ValueError("Cannot deduplicate different joint members in one batch")
        poses = tensor([[c.poses[n] for n in names] for c in admitted])
        indices = diverse_order(poses, tensor([c.objective_cost for c in admitted]),
                                config, config.hypothesis_count).cpu().tolist()
        return [admitted[i] for i in indices]
    output = []
    for candidate in sorted(candidates, key=lambda c: c.objective_cost):
        if not candidate.success or not _is_contact_feasible(
            candidate.gap_errors,
            candidate.normal_errors_deg,
            candidate.max_penetration,
            config,
        ):
            continue
        if any(
            set(candidate.poses) == set(other.poses)
            and all(
                (distance := pose_distance(candidate.poses[name], other.poses[name]))[0]
                < config.dedup_translation
                and distance[1] < math.radians(config.dedup_rotation_deg)
                for name in candidate.poses
            )
            for other in output
        ):
            continue
        output.append(candidate)
        if len(output) >= config.hypothesis_count:
            break
    return output
