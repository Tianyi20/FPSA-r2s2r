"""Joint candidate records, GPU admission and contact diagnostics."""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .optimizer import (
    PoseCandidate,
    OptimizerConfig,
    _is_contact_feasible,
    _contact_measurements,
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


def filter_and_deduplicate_joint(candidates, config):
    from .gpu_matching import diverse_order, tensor

    admitted = [
        c
        for c in candidates
        if c.success
        and _is_contact_feasible(
            c.gap_errors, c.normal_errors_deg, c.max_penetration, config
        )
    ]
    if not admitted:
        return []
    names = tuple(admitted[0].poses)
    if any(set(c.poses) != set(names) for c in admitted):
        raise ValueError("Cannot deduplicate different joint members in one batch")
    poses = tensor([[c.poses[n] for n in names] for c in admitted])
    indices = (
        diverse_order(
            poses,
            tensor([c.objective_cost for c in admitted]),
            config,
            config.hypothesis_count,
        )
        .cpu()
        .tolist()
    )
    return [admitted[i] for i in indices]


def optimize_joint_pose_hypotheses(
    targets,
    reference_poses,
    collisions,
    fixed_objects,
    config=OptimizerConfig(),
    *,
    mode_diagnostics=None,
    batch_engine=None,
    geometries=None,
):
    if batch_engine is None or geometries is None:
        raise ValueError("Warp optimization requires batch_engine and geometries")
    from .gpu_optimizer import SolveRequest

    return batch_engine.solve(
        [
            SolveRequest(
                list(targets),
                dict(reference_poses),
                dict(collisions),
                dict(fixed_objects),
                config,
                dict(geometries),
                mode_diagnostics if mode_diagnostics is not None else [],
            )
        ]
    )[0]
