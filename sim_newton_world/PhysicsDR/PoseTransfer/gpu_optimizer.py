"""Batched hypothesis generation and simultaneous analytic SE(3)^N refinement.

CPU code handles topology and request metadata. Descriptor matching, fitting,
ranking, correspondence search, collision and nonlinear steps stay on CUDA.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import OrderedDict, defaultdict
from types import SimpleNamespace
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256

import numpy as np
import torch

from sim_newton_world.PhysicsDR.core import PLANE, WorldHypothesis
from .batch_collision import NewtonBatchCollisionEvaluator
from .gpu_matching import (
    SeedPool,
    diverse_order,
    exp_so3,
    generate_seeds_iter,
    evaluate_matching_jobs,
    skew,
    tensor,
)
from .optimizer import (
    _bounded_combinations,
    _global_region_scales,
    _localized_targets,
    _scaled_global_targets,
    contact_target_modes,
    pose_distance,
)


@dataclass
class SolveRequest:
    targets: list
    reference_poses: dict
    collisions: dict
    fixed_objects: dict
    config: object
    geometries: dict
    mode_diagnostics: list = field(default_factory=list)
    anchor_keys: tuple = field(init=False)

    def __post_init__(self):
        self.anchor_keys = tuple(
            f"{t.cluster.child}->{t.cluster.parent}:{t.cluster.cluster_id}"
            for t in self.targets
        )
        self.targets = [
            replace(t, cluster=replace(t.cluster, cluster_id=i))
            for i, t in enumerate(self.targets)
        ]


def uses_support_shortcut(request):
    """Use the same eligibility check for batch sizing and analytic support."""
    from .contacts import detect_planar_support

    return (
        len(request.reference_poses) == 1
        and set(request.fixed_objects) == {PLANE}
        and detect_planar_support(
            [target.cluster for target in request.targets],
            distance_tolerance=request.config.planar_coplanarity_tolerance,
            normal_tolerance_deg=request.config.planar_normal_tolerance_deg,
        ) is not None
    )


@dataclass
class SeedRecord:
    request: SolveRequest
    targets: list
    poses: dict
    selections: tuple
    mode: int
    scale: float
    anchors: tuple


class GPUProfiler:
    def __init__(self, device):
        self.device = device
        self.seconds = defaultdict(float)
        self.counts = defaultdict(int)

    @contextmanager
    def section(self, name):
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self.seconds[name] += time.perf_counter() - start
            self.counts[name] += 1

    def to_dict(self):
        return {
            k: {"seconds": v, "calls": self.counts[k]} for k, v in self.seconds.items()
        }


def _digest_targets(targets):
    digest = sha256()
    for t in targets:
        digest.update(f"{t.cluster.child}:{t.cluster.parent}".encode())
        for samples in (t.child_global, t.parent_global):
            for value in (
                samples.points,
                samples.normals,
                samples.relocation,
                samples.face_ids,
            ):
                digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def contact_system(
    poses, cp, cn, pp, pn, child_ids, parent_ids, weights, config, moving_count
):
    """World-left rotational increments around each body's origin; analytic J."""
    b, c = cp.shape[:2]
    rows = torch.arange(b, device=poses.device)[:, None]
    child_pose, parent_pose = poses[rows, child_ids], poses[rows, parent_ids]
    cr = (child_pose[..., :3, :3] @ cp[..., None]).squeeze(-1)
    pr = (parent_pose[..., :3, :3] @ pp[..., None]).squeeze(-1)
    cw, pw = cr + child_pose[..., :3, 3], pr + parent_pose[..., :3, 3]
    nc = (child_pose[..., :3, :3] @ cn[..., None]).squeeze(-1)
    np_ = (parent_pose[..., :3, :3] @ pn[..., None]).squeeze(-1)
    gap, normal = cw - pw, nc + np_
    residual = (
        torch.cat((gap / config.gap_scale, normal / config.normal_scale), -1)
        * weights[..., None]
    )
    jac = torch.zeros((b, c, 6, moving_count, 6), device=poses.device)
    identity = torch.eye(3, device=poses.device).expand(b, c, 3, 3)
    for i in range(moving_count):
        cm = (child_ids == i).float()[..., None, None]
        pm = (parent_ids == i).float()[..., None, None]
        jac[:, :, :3, i, :3] = (cm * identity - pm * identity) / config.gap_scale
        jac[:, :, :3, i, 3:] = (-cm * skew(cr) + pm * skew(pr)) / config.gap_scale
        jac[:, :, 3:, i, 3:] = (-cm * skew(nc) - pm * skew(np_)) / config.normal_scale
    jac *= weights[..., None, None, None]
    gaps = torch.linalg.vector_norm(gap, dim=-1)
    angles = torch.rad2deg(torch.acos(-(nc * np_).sum(-1).clamp(-1, 1)))
    return residual.flatten(1), jac.reshape(b, c * 6, moving_count * 6), gaps, angles


def collision_system(poses, session, moving_count, config):
    depths, points, normals = session.evaluate(poses[:, :-1])
    # Snapshot outputs because the same native buffers are overwritten at trial poses.
    depths, points, normals = depths.clone(), points.clone(), normals.clone()
    b, p = depths.shape
    jac = torch.zeros((b, p, moving_count, 6), device=poses.device)
    for k, (a, d) in enumerate(session.pairs):
        for name, sign in ((a, 1), (d, -1)):
            if name in session.names[:moving_count]:
                i = session.names.index(name)
                jac[:, k, i, :3] = sign * normals[:, k]
                arm = points[:, k] - poses[:, i, :3, 3]
                jac[:, k, i, 3:] = sign * torch.linalg.cross(arm, normals[:, k])
    scale = math.sqrt(config.collision_weight) / config.collision_scale
    residual = (depths - config.collision_allowance).clamp_min(0) * scale
    jac *= ((depths > config.collision_allowance) * scale)[..., None, None]
    return residual, jac.flatten(2), depths


class BatchedHypothesisEngine:
    def __init__(self, evaluator, *, capacity=128, cache_entries=4):
        self.evaluator = evaluator
        self.device = str(evaluator.device)
        if not evaluator.device.is_cuda:
            raise RuntimeError("PoseTransfer requires a CUDA device")
        self.capacity = capacity
        self.cache_entries = cache_entries
        self.sessions = OrderedDict()
        self.seed_cache = OrderedDict()
        self.scaled_cache = OrderedDict()
        self.local_cache = OrderedDict()
        self.profiler = GPUProfiler(self.device)
        self.seed_cache_hits = 0
        self.metric_comparisons = []
        self.retired_collision_calls = 0
        self.retired_collision_seconds = 0.0
        self.shared_mode_pools = 0
        self.batch_records = []

    def world_poses(self, request, moving):
        b = len(moving)
        fixed = [v.pose for n, v in request.fixed_objects.items() if n != PLANE]
        fixed.append(np.eye(4))
        return torch.cat(
            (moving, tensor(fixed, self.device)[None].expand(b, -1, -1, -1)), 1
        )

    def _seed_pool_iter(self, targets, reference, fixed, config):
        # Reuse only when ALL endpoints share a common parent rigid transform.
        parent_names = {t.cluster.parent for t in targets}
        frame = fixed[next(iter(parent_names))] if len(parent_names) == 1 else np.eye(4)
        frame = np.eye(4) if frame is None else frame
        inverse = np.linalg.inv(frame)
        parents = {
            n: inverse @ (np.eye(4) if p is None else p) for n, p in fixed.items()
        }
        if len(parent_names) == 1:
            parents[next(iter(parent_names))] = np.eye(4)
        relative_ref = np.round(inverse @ reference, 7)
        relative_ref[relative_ref == 0] = 0.0
        key = (
            _digest_targets(targets),
            config,
            tuple((n, np.round(parents[n], 9).tobytes()) for n in sorted(parent_names)),
            np.round(relative_ref, 9).tobytes() if len(targets) == 1 else None,
        )
        if key in self.seed_cache:
            self.seed_cache_hits += 1
            pool = self.seed_cache[key]
            self.seed_cache.move_to_end(key)
        else:
            with self.profiler.section("descriptor_matching_and_fitting"):
                pool = yield from generate_seeds_iter(
                    targets, relative_ref, parents, config, self.device
                )
            self.seed_cache[key] = pool
            while len(self.seed_cache) > 32:
                self.seed_cache.popitem(last=False)
        return replace(pool, poses=tensor(frame, self.device)[None] @ pool.poses)

    def seed_pool(self, *args):
        return self._drive_generators([self._seed_pool_iter(*args)])[0]

    def scaled(self, targets, scale, config):
        output = []
        for t in targets:
            key = (id(t), scale, config)
            if key not in self.scaled_cache:
                self.scaled_cache[key] = (
                    t,
                    _scaled_global_targets([t], scale, config)[0],
                )
            self.scaled_cache.move_to_end(key)
            output.append(self.scaled_cache[key][1])
            while len(self.scaled_cache) > 512:
                self.scaled_cache.popitem(last=False)
        return output

    def _generate_iter(self, request):
        config = request.config
        names = tuple(request.reference_poses)
        if (
            not names
            or set(names) != set(request.collisions)
            or set(names) & set(request.fixed_objects)
        ):
            raise ValueError(
                "Moving poses/collisions must match and be disjoint from fixed objects"
            )
        for t in request.targets:
            if t.cluster.child not in names or t.cluster.parent not in set(names) | set(
                request.fixed_objects
            ):
                raise ValueError("Invalid joint contact endpoint")
            if t.cluster.child == t.cluster.parent or t.mandatory != (
                t.cluster.parent in request.fixed_objects
            ):
                raise ValueError("Invalid mandatory/intra-node contact classification")
        if set(names) - {t.cluster.child for t in request.targets if t.mandatory}:
            raise ValueError("Every moving object requires a mandatory parent contact")
        budget = min(config.hypothesis_count, config.max_refinement_candidates)
        modes = contact_target_modes(
            request.targets, limit=min(config.max_contact_modes, budget)
        )
        scales = _global_region_scales(config)
        self.shared_mode_pools += max(0, len(modes) - 1) * len(scales) * len(names)
        session = self.request_layout(request)
        reference = tensor([request.reference_poses[n] for n in names], self.device)
        fixed = {n: v.pose for n, v in request.fixed_objects.items()}
        records = []
        # Mandatory pools are shared across optional modes at each region scale.
        pools_by_scale = {}
        for scale in scales:
            pools = []
            for i, name in enumerate(names):
                anchors = self.scaled(
                    [
                        t
                        for t in request.targets
                        if t.mandatory and t.cluster.child == name
                    ],
                    scale,
                    config,
                )
                pool = yield from self._seed_pool_iter(
                    anchors, request.reference_poses[name], fixed, config
                )
                moving = reference[None].repeat(len(pool.poses), 1, 1, 1)
                moving[:, i] = pool.poses
                depths = yield (request, self.world_poses(request, moving))
                mask = [
                    k
                    for k, pair in enumerate(session.pairs)
                    if name in pair and any(n in fixed for n in pair)
                ]
                depth = (
                    depths[:, mask].amax(-1)
                    if mask
                    else torch.zeros(len(moving), device=self.device)
                )
                score = (
                    (pool.gaps / config.contact_gap_tolerance - 1).clamp_min(0).sum(-1)
                )
                score += (
                    (pool.angles / config.contact_normal_tolerance_deg - 1)
                    .clamp_min(0)
                    .sum(-1)
                )
                score += (
                    depth / (config.collision_allowance + config.collision_scale) - 1
                ).clamp_min(0)
                # Lexicographic ranking: feasibility first, then descriptor quality.
                secondary = torch.argsort(pool.scores, stable=True)
                ranks = torch.argsort(score[secondary], stable=True)
                rank_score = torch.empty_like(score)
                rank_score[secondary[ranks]] = torch.arange(
                    len(score), device=self.device, dtype=score.dtype
                )
                keep = diverse_order(pool.poses, rank_score, config, max(2, budget * 2))
                pool = SeedPool(
                    pool.poses[keep],
                    pool.selections[keep],
                    pool.scores[keep],
                    pool.gaps[keep],
                    pool.angles[keep],
                )
                pools.append((anchors, pool))
            pools_by_scale[scale] = pools
        for mode_id, mode in enumerate(modes):
            allocated = budget // len(modes) + int(mode_id < budget % len(modes))
            remaining = allocated
            generated = 0
            for level, scale in enumerate(scales):
                limit = math.ceil(remaining / (len(scales) - level))
                if limit == 0:
                    continue
                targets = self.scaled(mode, scale, config)
                # Keep broad per-object pools across scales/modes so a bounded
                # joint product does not collapse to near-identical best fits.
                pools = pools_by_scale[scale]
                choices = [range(len(pool.poses) + 1) for _, pool in pools]
                combos = _bounded_combinations(choices, max(limit * 8, 1))
                combos = list(dict.fromkeys([tuple(0 for _ in names), *combos]))
                indices = tensor(combos, self.device, torch.long)
                moving = torch.stack(
                    [
                        torch.cat((pool.poses, reference[i : i + 1]))[indices[:, i]]
                        for i, (_, pool) in enumerate(pools)
                    ],
                    1,
                )
                world = self.world_poses(request, moving)
                selections = []
                # A known correspondence is gathered directly. Search only missing
                # optional/reference correspondences, never discarded anchor matches.
                for target in targets:
                    i = names.index(target.cluster.child)
                    anchors, pool = pools[i]
                    anchor_index = next(
                        (
                            j
                            for j, a in enumerate(anchors)
                            if a.cluster is target.cluster
                        ),
                        None,
                    )
                    found = anchor_index is not None
                    if found:
                        sel = torch.cat(
                            (
                                pool.selections[:, anchor_index],
                                torch.zeros(
                                    (1, 2), device=self.device, dtype=torch.long
                                ),
                            )
                        )[indices[:, i]]
                        missing = indices[:, i] == len(pool.poses)
                        # Only the appended reference pose lacks a correspondence.
                        missing_ids = missing.nonzero().flatten()
                        if len(missing_ids):
                            sel[missing_ids] = self.search(
                                target, world[missing_ids], session.names, config=config
                            )
                    else:
                        sel = self.search(target, world, session.names, config=config)
                    selections.append(sel)
                selection = torch.stack(selections, 1)
                cp, cn, pp, pn, child, parent, weights = self.pack_global(
                    targets, selection, session.names
                )
                _, _, gaps, angles = contact_system(
                    world, cp, cn, pp, pn, child, parent, weights, config, len(names)
                )
                depths = (yield (request, world)).amax(-1)
                score = (gaps / config.contact_gap_tolerance - 1).clamp_min(0).sum(-1)
                score += (
                    (angles / config.contact_normal_tolerance_deg - 1)
                    .clamp_min(0)
                    .sum(-1)
                )
                score += (
                    depths / (config.collision_allowance + config.collision_scale) - 1
                ).clamp_min(0)
                reference_ids = tensor(
                    [len(pool.poses) for _, pool in pools], self.device, torch.long
                )
                is_reference = (indices == reference_ids[None]).all(-1)
                score = torch.where(
                    is_reference & (score == 0), -torch.ones_like(score), score
                )
                keep = diverse_order(moving, score, config, limit)
                poses_cpu, selected_cpu = (
                    moving[keep].cpu().numpy(),
                    selection[keep].cpu().numpy(),
                )
                keys = tuple(request.anchor_keys[t.cluster.cluster_id] for t in mode)
                for ps, ss in zip(poses_cpu, selected_cpu):
                    records.append(
                        SeedRecord(
                            request,
                            targets,
                            dict(zip(names, ps)),
                            tuple(map(tuple, ss)),
                            mode_id,
                            scale,
                            keys,
                        )
                    )
                remaining -= len(poses_cpu)
                generated += len(poses_cpu)
            request.mode_diagnostics.append(
                {
                    "mode": (
                        "parent_only"
                        if all(t.mandatory for t in mode)
                        else "parent_plus_intra_node"
                    ),
                    "anchors": list(keys),
                    "budget": allocated,
                    "generated_count": generated,
                    "optimization_dof": 6 * len(names),
                    "optimized_objects": list(names),
                    "backend": "warp",
                }
            )
        return records

    def search(self, target, world, names, *, global_region=True, config=None):
        config = config or self._current_config
        child = names.index(target.cluster.child)
        parent = (*names, PLANE).index(target.cluster.parent)
        cs = target.child_global if global_region else target.child
        ps = target.parent_global if global_region else target.parent
        cp, cn, pp, pn = [
            tensor(v, self.device)
            for v in (cs.points, cs.normals, ps.points, ps.normals)
        ]
        output = []
        for start in range(0, len(world), 16):
            w = world[start : start + 16]
            cw = cp @ w[:, child, :3, :3].transpose(-1, -2) + w[:, child, None, :3, 3]
            pw = pp @ w[:, parent, :3, :3].transpose(-1, -2) + w[:, parent, None, :3, 3]
            nc = cn @ w[:, child, :3, :3].transpose(-1, -2)
            np_ = pn @ w[:, parent, :3, :3].transpose(-1, -2)
            score = torch.cdist(cw, pw).square() / config.gap_scale**2
            normal = 1 + nc @ np_.transpose(-1, -2)
            score += (
                config.matching_normal_weight
                * 2
                * normal.clamp_min(0)
                / config.normal_scale**2
            )
            relocation = (
                tensor(cs.relocation**2, self.device)[:, None]
                + tensor(ps.relocation**2, self.device)[None]
            )
            score += config.relocation_weight * relocation / config.relocation_scale**2
            flat = score.flatten(1).argmin(-1)
            output.append(
                torch.stack((flat // len(ps.points), flat % len(ps.points)), -1)
            )
        return torch.cat(output)

    def pack_global(self, targets, selections, names):
        b = len(selections)
        arrays = []
        for side, attr, index in (
            ("child", "points", 0),
            ("child", "normals", 0),
            ("parent", "points", 1),
            ("parent", "normals", 1),
        ):
            arrays.append(
                torch.stack(
                    [
                        tensor(
                            getattr(getattr(t, side + "_global"), attr), self.device
                        )[selections[:, k, index]]
                        for k, t in enumerate(targets)
                    ],
                    1,
                )
            )
        child = tensor(
            [names.index(t.cluster.child) for t in targets], self.device, torch.long
        )[None].expand(b, -1)
        parent = tensor(
            [(*names, PLANE).index(t.cluster.parent) for t in targets],
            self.device,
            torch.long,
        )[None].expand(b, -1)
        weights = tensor(
            [math.sqrt(max(t.cluster.importance, 1e-6)) for t in targets], self.device
        )[None].expand(b, -1)
        return *arrays, child, parent, weights

    def _planar_support_iter(self, request):
        """Analytic ground support shortcut, with native GPU collision validation."""
        from .joint_optimizer import JointPoseCandidate
        from .optimizer import SelectedContact

        if not uses_support_shortcut(request):
            return None
        config = request.config
        name = next(iter(request.reference_poses))
        reference = request.reference_poses[name]
        pose = tensor(reference, self.device).clone()
        vertices = tensor(request.collisions[name].vertices, self.device)
        world_vertices = vertices @ pose[:3, :3].T + pose[:3, 3]
        pose[2, 3] -= world_vertices[:, 2].min()
        points = torch.cat(
            [tensor(t.child_global.points, self.device) for t in request.targets]
        )
        normals = torch.cat(
            [tensor(t.child_global.normals, self.device) for t in request.targets]
        )
        points = points @ pose[:3, :3].T + pose[:3, 3]
        normals = normals @ pose[:3, :3].T
        angles = torch.rad2deg(torch.acos((-normals[:, 2]).clamp(-1, 1)))
        index = int((points[:, 2].abs() / config.gap_scale + angles / 45).argmin())
        gap, angle = float(points[index, 2].abs()), float(angles[index])
        depth = float(
            (yield (request, self.world_poses(request, pose[None, None]))).amax()
        )
        if (
            gap > config.contact_gap_tolerance
            or angle > config.contact_normal_tolerance_deg
            or depth > config.collision_allowance + config.collision_scale
        ):
            return None
        point, normal, pose_cpu = (
            points[index].cpu().numpy(),
            normals[index].cpu().numpy(),
            pose.cpu().numpy(),
        )
        parent_point = point.copy()
        parent_point[2] = 0
        target_index, local_index = 0, index
        while local_index >= len(request.targets[target_index].child_global.points):
            local_index -= len(request.targets[target_index].child_global.points)
            target_index += 1
        target = request.targets[target_index]
        relocation = float(target.child_global.relocation[local_index])
        delta = pose_distance(reference, pose_cpu)
        return JointPoseCandidate(
            candidate_id=0,
            pose=pose_cpu,
            poses={name: pose_cpu},
            contact_subset=tuple(t.cluster.cluster_id for t in request.targets),
            gap_errors=(gap,),
            normal_errors_deg=(angle,),
            relocation_distances=(relocation,),
            max_penetration=depth,
            pose_translation_delta=delta[0],
            pose_rotation_delta_deg=math.degrees(delta[1]),
            objective_cost=(gap / config.gap_scale) ** 2,
            optimization_runtime=0.0,
            success=True,
            message="GPU planar support; no iterative refinement",
            strategy="gpu_planar_support_alignment",
            initial_gap_errors=(gap,),
            initial_normal_errors_deg=(angle,),
            contact_feasible=True,
            selected_contacts=(
                SelectedContact(
                    target.cluster.cluster_id,
                    point,
                    parent_point,
                    normal,
                    np.array([0.0, 0.0, 1.0]),
                    relocation,
                    0.0,
                    PLANE,
                    name,
                ),
            ),
        )

    @staticmethod
    def request_layout(request):
        names = tuple(request.reference_poses) + tuple(
            n for n in request.fixed_objects if n != PLANE
        )
        pairs = tuple(
            (a, b)
            for a, b in itertools.combinations((*names, PLANE), 2)
            if a in request.reference_poses or b in request.reference_poses
        )
        return SimpleNamespace(names=names, pairs=pairs)

    def mixed_session(self, requests):
        layout = self.request_layout(requests[0])
        signatures = tuple(
            tuple(r.geometries[n].signature for n in layout.names) for r in requests
        )
        # Ordered rows are part of the key: the session maps these rows to Newton slots.
        key = ("mixed", layout.names, layout.pairs, signatures)
        if key not in self.sessions:
            while len(self.sessions) >= self.cache_entries:
                _, retired = self.sessions.popitem(last=False)
                torch.cuda.synchronize(self.device)
                self.retired_collision_calls += retired.calls
                self.retired_collision_seconds += (
                    sum(a.elapsed_time(b) for a, b in retired.timings) / 1000
                )
            worlds = [
                WorldHypothesis(
                    poses={
                        **{n: v.pose for n, v in r.fixed_objects.items() if n != PLANE},
                        **r.reference_poses,
                    },
                    geometries=r.geometries,
                )
                for r in requests
            ]
            with self.profiler.section("collision_model_build"):
                self.sessions[key] = NewtonBatchCollisionEvaluator(
                    self.evaluator,
                    worlds[0],
                    layout.names,
                    capacity=len(worlds),
                    pairs=layout.pairs,
                    hypotheses=worlds,
                )
        self.sessions.move_to_end(key)
        return self.sessions[key]

    def _collision_rows(self, requests, poses):
        return self.mixed_session(requests).evaluate(poses)[0].clone()

    def _drive_generators(self, jobs):
        ready, completed = {}, {}
        for index, job in enumerate(jobs):
            try:
                ready[index] = next(job)
            except StopIteration as done:
                completed[index] = done.value
        while ready:
            matching = {
                i: task for i, task in ready.items() if isinstance(task[0], str)
            }
            if matching:
                results = evaluate_matching_jobs(list(matching.values()))
                for i, result in zip(matching, results):
                    try:
                        ready[i] = jobs[i].send(result)
                    except StopIteration as done:
                        completed[i] = done.value
                        del ready[i]
                continue
            positions = {i: 0 for i in ready}
            pieces = {i: [] for i in ready}
            # Round robin rows prevents a large geometry from monopolizing a batch.
            while any(positions[i] < len(ready[i][1]) for i in ready):
                rows = []
                while len(rows) < self.capacity:
                    before = len(rows)
                    for i, (_, poses) in ready.items():
                        if positions[i] < len(poses) and len(rows) < self.capacity:
                            rows.append((i, positions[i]))
                            positions[i] += 1
                    if before == len(rows):
                        break
                requests = [ready[i][0] for i, _ in rows]
                poses = torch.stack([ready[i][1][j, :-1] for i, j in rows])
                depths = self._collision_rows(requests, poses)
                for row, (i, _) in enumerate(rows):
                    pieces[i].append(depths[row])
                self.batch_records.append(
                    dict(
                        phase="generation_collision",
                        valid_worlds=len(rows),
                        capacity=len(rows),
                        padding=0,
                        geometry_count=len(
                            {
                                tuple(
                                    r.geometries[n].signature
                                    for n in self.request_layout(r).names
                                )
                                for r in requests
                            }
                        ),
                    )
                )
            following = {}
            for i in ready:
                try:
                    following[i] = jobs[i].send(torch.stack(pieces[i]))
                except StopIteration as done:
                    completed[i] = done.value
            ready = following
        return [completed[i] for i in range(len(jobs))]

    def planar_support(self, request):
        return self._drive_generators([self._planar_support_iter(request)])[0]

    def generate(self, request):
        return self._drive_generators([self._generate_iter(request)])[0]

    def solve(self, requests, *, max_complex_requests=None):
        groups = defaultdict(list)
        output = {id(r): [] for r in requests}
        for request in requests:
            layout = self.request_layout(request)
            groups[
                (
                    layout.names,
                    layout.pairs,
                    len(request.reference_poses),
                    request.config,
                )
            ].append(request)
        for group in groups.values():
            pending = []
            with self.profiler.section("planar_support"):
                planars = self._drive_generators(
                    [self._planar_support_iter(request) for request in group]
                )
            for request, planar in zip(group, planars):
                if planar is not None:
                    output[id(request)].append(planar)
                else:
                    pending.append(request)
            # Failed analytic shortcuts must also obey the complex generation cap.
            complex_limit = max_complex_requests or max(1, len(pending))
            for offset in range(0, len(pending), complex_limit):
                with self.profiler.section("seed_generation_total"):
                    generated = self._drive_generators(
                        [self._generate_iter(r) for r in pending[offset : offset + complex_limit]]
                    )
                records = [
                    record
                    for column in itertools.zip_longest(*generated)
                    for record in column
                    if record is not None
                ]
                for start in range(0, len(records), self.capacity):
                    batch = records[start : start + self.capacity]
                    with self.profiler.section("joint_refinement_total"):
                        candidates = self.refine(batch)
                    self.batch_records.append(
                        dict(
                            phase="refinement",
                            valid_worlds=len(batch),
                            capacity=len(batch),
                            padding=0,
                            geometry_count=len(
                                {
                                    tuple(
                                        r.request.geometries[n].signature
                                        for n in self.request_layout(r.request).names
                                    )
                                    for r in batch
                                }
                            ),
                        )
                    )
                    for record, candidate in zip(batch, candidates):
                        values = output[id(record.request)]
                        values.append(replace(candidate, candidate_id=len(values)))
        for request in requests:
            for mode in request.mode_diagnostics:
                if mode.get("backend") == "warp":
                    mode["contact_gate_pass_count"] = sum(
                        c.contact_feasible and c.anchor_subset == tuple(mode["anchors"])
                        for c in output[id(request)]
                    )
        return [output[id(r)] for r in requests]

    def clear_cache(self):
        """Release reusable GPU sessions/tensors, retaining cumulative statistics."""
        if self.sessions:
            torch.cuda.synchronize(self.device)
            self.retired_collision_calls += sum(s.calls for s in self.sessions.values())
            self.retired_collision_seconds += sum(
                a.elapsed_time(b) for s in self.sessions.values() for a, b in s.timings
            ) / 1000
        self.sessions.clear()
        self.seed_cache.clear()
        self.scaled_cache.clear()
        self.local_cache.clear()

    def close(self):
        self.clear_cache()

    def report(self):
        torch.cuda.synchronize(self.device)
        return {
            "backend": "warp",
            "timings": self.profiler.to_dict(),
            "mandatory_seed_cache_hits": self.seed_cache_hits,
            "mandatory_pools_reused_across_modes": self.shared_mode_pools,
            "collision_calls": self.retired_collision_calls
            + sum(s.calls for s in self.sessions.values()),
            "collision_cuda_seconds": self.retired_collision_seconds
            + sum(
                a.elapsed_time(b) for s in self.sessions.values() for a, b in s.timings
            )
            / 1000,
            "collision_metric_comparison": self.metric_comparisons,
            "batches": self.batch_records,
        }

    def refine(self, records):
        from .joint_optimizer import JointPoseCandidate, _measurements
        from .optimizer import approximate_penetration

        started = time.perf_counter()
        request, config = records[0].request, records[0].request.config
        session = self.mixed_session([record.request for record in records])
        names = tuple(request.reference_poses)
        n, b = len(names), len(records)
        worlds = torch.cat(
            [
                self.world_poses(
                    r.request, tensor([[r.poses[name] for name in names]], self.device)
                )
                for r in records
            ]
        )
        seed_world = worlds.clone()
        local_targets = []
        initial = []
        for r in records:
            fixed = {name: obj.pose for name, obj in r.request.fixed_objects.items()}
            initial.append(
                _measurements(
                    r.targets, r.selections, r.poses, fixed, global_region=True
                )
            )
            targets = []
            for t, selection in zip(r.targets, r.selections):
                key = (id(t), selection, config)
                if key not in self.local_cache:
                    self.local_cache[key] = (
                        t,
                        _localized_targets([t], [selection], config)[0],
                    )
                self.local_cache.move_to_end(key)
                targets.append(self.local_cache[key][1])
                while len(self.local_cache) > 2048:
                    self.local_cache.popitem(last=False)
            local_targets.append(targets)
        c = max(map(len, local_targets))
        sc = max(len(t.child.points) for ts in local_targets for t in ts)
        sp = max(len(t.parent.points) for ts in local_targets for t in ts)
        arrays = [np.zeros((b, c, size, 3), np.float32) for size in (sc, sc, sp, sp)]
        relocation = [np.full((b, c, size), np.inf, np.float32) for size in (sc, sp)]
        child, parent = np.zeros((b, c), np.int64), np.zeros((b, c), np.int64)
        weights = np.zeros((b, c), np.float32)
        for row, ts in enumerate(local_targets):
            for k, t in enumerate(ts):
                child[row, k] = names.index(t.cluster.child)
                parent[row, k] = (*session.names, PLANE).index(t.cluster.parent)
                weights[row, k] = math.sqrt(max(t.cluster.importance, 1e-6))
                for a, v in zip(
                    arrays,
                    (
                        t.child.points,
                        t.child.normals,
                        t.parent.points,
                        t.parent.normals,
                    ),
                ):
                    a[row, k, : len(v)] = v
                relocation[0][row, k, : len(t.child.points)] = t.child.relocation**2
                relocation[1][row, k, : len(t.parent.points)] = t.parent.relocation**2
        cp_all, cn_all, pp_all, pn_all = [tensor(a, self.device) for a in arrays]
        cr_all, pr_all = [tensor(a, self.device) for a in relocation]
        child, parent = (
            tensor(child, self.device, torch.long),
            tensor(parent, self.device, torch.long),
        )
        weights = tensor(weights, self.device)
        selection = torch.zeros((b, c, 2), device=self.device, dtype=torch.long)
        row = torch.arange(b, device=self.device)[:, None]
        col = torch.arange(c, device=self.device)[None]

        def selected():
            ci, pi = selection[..., 0], selection[..., 1]
            return (
                cp_all[row, col, ci],
                cn_all[row, col, ci],
                pp_all[row, col, pi],
                pn_all[row, col, pi],
            )

        def system(w):
            r, j, gaps, angles = contact_system(
                w, *selected(), child, parent, weights, config, n
            )
            rc, jc, depths = collision_system(w, session, n, config)
            return torch.cat((r, rc), -1), torch.cat((j, jc), 1), gaps, angles, depths

        def feasible(gaps, angles, depths):
            # Final admission gates are deliberately wider than solver convergence.
            # Freezing at the admission threshold leaves avoidable gap/normal error
            # and can reduce rollout stability despite passing the contact gate.
            return (
                (
                    (
                        gaps
                        <= min(
                            config.contact_gap_tolerance,
                            config.refinement_gap_tolerance,
                        )
                    )
                    & (
                        angles
                        <= min(
                            config.contact_normal_tolerance_deg,
                            config.refinement_normal_tolerance_deg,
                        )
                    )
                )
                | (weights == 0)
            ).all(-1) & (depths.amax(-1) <= config.collision_allowance)

        r, j, gaps, angles, depths = system(worlds)
        frozen = (
            (
                (gaps <= config.contact_gap_tolerance)
                & (angles <= config.contact_normal_tolerance_deg)
            )
            | (weights == 0)
        ).all(-1)
        frozen &= depths.amax(-1) <= config.collision_allowance + config.collision_scale
        skipped = frozen.clone()
        damping = torch.full((b,), 1e-3, device=self.device)
        eye = torch.eye(6 * n, device=self.device)[None]
        iterations = torch.zeros(b, device=self.device, dtype=torch.int32)
        for outer in range(config.outer_iterations):
            for iteration in range(config.max_nfev):
                active = ~frozen & torch.isfinite(r).all(-1)
                if iteration % 10 == 0 and not bool(active.any()):
                    break
                cost = r.square().sum(-1)
                jt = j.transpose(-1, -2)
                h = jt @ j
                scale = h.diagonal(dim1=-2, dim2=-1).clamp_min(1.0)
                h = h + eye * (damping[:, None] * scale)[:, None, :]
                delta, info = torch.linalg.solve_ex(h, -(jt @ r[..., None]))
                delta = delta.squeeze(-1).reshape(b, n, 6)
                good = active & (info == 0) & torch.isfinite(delta).flatten(1).all(-1)
                delta = torch.where(good[:, None, None], delta, 0)
                # Trust region limits one step; cumulative bounds remain seed-local.
                delta[..., :3].clamp_(-0.005, 0.005)
                delta[..., 3:].clamp_(-0.1, 0.1)
                trial = worlds.clone()
                translation = worlds[:, :n, :3, 3] + delta[..., :3]
                local = (
                    seed_world[:, :n, :3, :3].transpose(-1, -2)
                    @ (translation - seed_world[:, :n, :3, 3])[..., None]
                ).squeeze(-1)
                local.clamp_(-config.translation_bound, config.translation_bound)
                trial[:, :n, :3, 3] = seed_world[:, :n, :3, 3] + (
                    seed_world[:, :n, :3, :3] @ local[..., None]
                ).squeeze(-1)
                rotation = exp_so3(delta[..., 3:]) @ worlds[:, :n, :3, :3]
                relative = seed_world[:, :n, :3, :3].transpose(-1, -2) @ rotation
                cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(
                    -1 + 1e-6, 1
                )
                theta = torch.acos(cosine)
                vee = torch.stack(
                    (
                        relative[..., 2, 1] - relative[..., 1, 2],
                        relative[..., 0, 2] - relative[..., 2, 0],
                        relative[..., 1, 0] - relative[..., 0, 1],
                    ),
                    -1,
                )
                rv = (
                    vee * (0.5 / torch.sinc(theta / math.pi).clamp_min(1e-6))[..., None]
                )
                rv.clamp_(
                    -math.radians(config.rotation_bound_deg),
                    math.radians(config.rotation_bound_deg),
                )
                trial[:, :n, :3, :3] = seed_world[:, :n, :3, :3] @ exp_so3(rv)
                trial = torch.where(active[:, None, None, None], trial, worlds)
                tr, tj, tg, ta, td = system(trial)
                accept = (
                    good & torch.isfinite(tr).all(-1) & (tr.square().sum(-1) < cost)
                )
                worlds = torch.where(accept[:, None, None, None], trial, worlds)
                r = torch.where(accept[:, None], tr, r)
                j = torch.where(accept[:, None, None], tj, j)
                gaps = torch.where(accept[:, None], tg, gaps)
                angles = torch.where(accept[:, None], ta, angles)
                depths = torch.where(accept[:, None], td, depths)
                damping = torch.where(accept, damping * 0.5, damping * 4).clamp(
                    1e-7, 1e10
                )
                iterations += active
                frozen |= feasible(gaps, angles, depths)
            if outer + 1 == config.outer_iterations or bool(frozen.all()):
                break
            # Only unresolved seeds search their local patches; established matches
            # survive unchanged for all already feasible candidates.
            updated = selection.clone()
            for start in range(0, b, 8):
                stop = min(start + 8, b)
                w = worlds[start:stop]
                rows = torch.arange(stop - start, device=self.device)[:, None]
                cs, ps = w[rows, child[start:stop]], w[rows, parent[start:stop]]
                cw = (
                    torch.einsum("bcij,bcsj->bcsi", cs[..., :3, :3], cp_all[start:stop])
                    + cs[..., None, :3, 3]
                )
                pw = (
                    torch.einsum("bcij,bcsj->bcsi", ps[..., :3, :3], pp_all[start:stop])
                    + ps[..., None, :3, 3]
                )
                nc = torch.einsum(
                    "bcij,bcsj->bcsi", cs[..., :3, :3], cn_all[start:stop]
                )
                np_ = torch.einsum(
                    "bcij,bcsj->bcsi", ps[..., :3, :3], pn_all[start:stop]
                )
                score = torch.cdist(cw, pw).square() / config.gap_scale**2
                score += (
                    config.matching_normal_weight
                    * 2
                    * (1 + nc @ np_.transpose(-1, -2)).clamp_min(0)
                    / config.normal_scale**2
                )
                score += (
                    config.relocation_weight
                    * (cr_all[start:stop, ..., None] + pr_all[start:stop, :, None])
                    / config.relocation_scale**2
                )
                flat = score.flatten(2).argmin(-1)
                updated[start:stop] = torch.stack((flat // sp, flat % sp), -1)
            changed = (updated != selection).flatten(1).any(-1) & ~frozen
            if not bool(changed.any()):
                break
            selection = torch.where(changed[:, None, None], updated, selection)
            r, j, gaps, angles, depths = system(worlds)
            damping.fill_(1e-3)
            frozen |= feasible(gaps, angles, depths)
        poses_cpu = worlds[:, :n].cpu().numpy().astype(np.float64)
        selections_cpu = selection.cpu().numpy()
        costs = (0.5 * r.square().sum(-1)).cpu().numpy()
        pair_depths_cpu = depths.cpu().numpy()
        depths_cpu = pair_depths_cpu.max(axis=-1)
        skipped_cpu, iterations_cpu = skipped.cpu().numpy(), iterations.cpu().numpy()
        output = []
        for i, record in enumerate(records):
            poses = dict(zip(names, poses_cpu[i]))
            fixed = {
                name: obj.pose for name, obj in record.request.fixed_objects.items()
            }
            measurements = _measurements(
                local_targets[i],
                selections_cpu[i, : len(local_targets[i])],
                poses,
                fixed,
            )
            gaps_cpu, angles_cpu, relocations, contacts = measurements
            distances = [
                pose_distance(record.request.reference_poses[name], poses[name])
                for name in names
            ]
            is_feasible = (
                max(gaps_cpu, default=0) <= config.contact_gap_tolerance
                and max(angles_cpu, default=0) <= config.contact_normal_tolerance_deg
                and depths_cpu[i] <= config.collision_allowance + config.collision_scale
            )
            output.append(
                JointPoseCandidate(
                    candidate_id=i,
                    pose=poses[names[0]],
                    poses=poses,
                    contact_subset=tuple(t.cluster.cluster_id for t in record.targets),
                    gap_errors=gaps_cpu,
                    normal_errors_deg=angles_cpu,
                    relocation_distances=relocations,
                    max_penetration=float(depths_cpu[i]),
                    pose_translation_delta=max(d[0] for d in distances),
                    pose_rotation_delta_deg=math.degrees(max(d[1] for d in distances)),
                    objective_cost=float(costs[i]),
                    optimization_runtime=(time.perf_counter() - started) / b,
                    success=bool(
                        np.isfinite(costs[i])
                        and all(np.isfinite(p).all() for p in poses.values())
                    ),
                    message=(
                        "GPU feasible seed retained"
                        if skipped_cpu[i]
                        else f"GPU analytic joint refinement: {iterations_cpu[i]} iterations"
                    ),
                    selected_contacts=contacts,
                    strategy="gpu_joint_contact_matching",
                    initial_gap_errors=initial[i][0],
                    initial_normal_errors_deg=initial[i][1],
                    contact_feasible=bool(is_feasible),
                    contact_relation_mode=(
                        "parent_only"
                        if all(t.mandatory for t in record.targets)
                        else "parent_plus_intra_node"
                    ),
                    anchor_subset=record.anchors,
                    contact_mode_id=f"subset{record.mode}:scale{record.scale}:seed{i}",
                    global_region_scale=record.scale,
                    collision_objects=tuple((*names, *record.request.fixed_objects)),
                )
            )
        # Bounded, explicit metric audit; never put CPU penetration in the solver.
        audit_count = min(
            config.collision_metric_samples,
            max(0, 16 - len(self.metric_comparisons)),
            b,
        )
        if audit_count:
            with self.profiler.section("collision_metric_audit_cpu"):
                for i in range(audit_count):
                    record = records[i]
                    ps = output[i].poses
                    old = []
                    for a, d in session.pairs:
                        if a in ps:
                            pa, ca = ps[a], record.request.collisions[a]
                        else:
                            pa, ca = (
                                record.request.fixed_objects[a].pose,
                                record.request.fixed_objects[a].collision,
                            )
                        if d in ps:
                            pd, cd = ps[d], record.request.collisions[d]
                        elif d == PLANE:
                            pd, cd = None, None
                        else:
                            pd, cd = (
                                record.request.fixed_objects[d].pose,
                                record.request.fixed_objects[d].collision,
                            )
                        old.append(approximate_penetration(pa, ca, pd, cd))
                    self.metric_comparisons.append(
                        {
                            "cpu_vertex_depth": max(old, default=0),
                            "newton_native_depth": float(depths_cpu[i]),
                            "pairs": [
                                {
                                    "objects": list(pair),
                                    "cpu_vertex_depth": float(old[k]),
                                    "newton_native_depth": float(pair_depths_cpu[i, k]),
                                }
                                for k, pair in enumerate(session.pairs)
                            ],
                        }
                    )
        return output
