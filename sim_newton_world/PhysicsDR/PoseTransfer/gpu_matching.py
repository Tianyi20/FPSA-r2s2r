"""GPU descriptor matching, rigid fitting, pose diversity and correspondence search."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from .optimizer import _bounded_combinations, _diverse_indices


@wp.kernel(enable_backward=False)
def _match_batched(
    a: wp.array3d(dtype=float),
    b: wp.array3d(dtype=float),
    scores: wp.array3d(dtype=float),
):
    r, i, j = wp.tid()
    distance = float(0.0)
    normals = float(0.0)
    for k in range(a.shape[2]):
        d = wp.abs(a[r, i, k] - b[r, j, k])
        if k % 4 == 0:
            distance = wp.max(distance, d)
        else:
            normals += d * d
    scores[r, i, j] = (
        100.0 * wp.max(distance - 1.0, 0.0) + wp.sqrt(normals) + 0.01 * distance
    )


@wp.kernel(enable_backward=False)
def _fit(
    source: wp.array2d(dtype=wp.vec3),
    dest: wp.array2d(dtype=wp.vec3),
    source_n: wp.array2d(dtype=wp.vec3),
    dest_n: wp.array2d(dtype=wp.vec3),
    poses: wp.array3d(dtype=float),
):
    b = wp.tid()
    center_a = wp.vec3(0.0)
    center_b = wp.vec3(0.0)
    count = source.shape[1]
    for k in range(count):
        center_a += source[b, k] / float(count)
        center_b += dest[b, k] / float(count)
    h = wp.mat33(0.0)
    for k in range(count):
        a = source[b, k] - center_a
        d = dest[b, k] - center_b
        if wp.length(a) > 1.0e-9:
            a = wp.normalize(a)
        if wp.length(d) > 1.0e-9:
            d = wp.normalize(d)
        h += 25.0 * wp.outer(d, a) + wp.outer(dest_n[b, k], source_n[b, k])
    u, s, v = wp.svd3(h)
    sign = float(1.0)
    if wp.determinant(u * wp.transpose(v)) < 0.0:
        sign = -1.0
    r = u * wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, sign) * wp.transpose(v)
    t = center_b - r * center_a
    for i in range(3):
        for j in range(3):
            poses[b, i, j] = r[i, j]
        poses[b, i, 3] = t[i]
    poses[b, 3, 3] = 1.0


def tensor(value, device="cuda:0", dtype=torch.float32):
    return torch.as_tensor(np.asarray(value), device=device, dtype=dtype)


def skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *v.shape[:-1], 3, 3
    )


def exp_so3(v):
    theta = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    k = skew(v)
    a = torch.sinc(theta / math.pi)[..., None]
    b = (0.5 * torch.sinc(theta / (2 * math.pi)).square())[..., None]
    return torch.eye(3, device=v.device) + a * k + b * (k @ k)


def align_normals(a, b):
    cross = torch.linalg.cross(a, b)
    cosine = (a * b).sum(-1).clamp(-1, 1)
    k = skew(cross)
    r = (
        torch.eye(3, device=a.device)
        + k
        + k @ k / (1 + cosine).clamp_min(1e-7)[..., None, None]
    )
    basis = torch.nn.functional.one_hot(a.abs().argmin(-1), 3).float()
    axis = torch.nn.functional.normalize(torch.linalg.cross(a, basis), dim=-1)
    opposite = exp_so3(math.pi * axis)
    return torch.where((cosine < -0.99999)[..., None, None], opposite, r)


def descriptors(p, n, scale):
    values = []
    for i, j in itertools.combinations(range(p.shape[1]), 2):
        d = p[:, j] - p[:, i]
        length = torch.linalg.vector_norm(d, dim=-1)
        direction = d / length.clamp_min(1e-9)[:, None]
        values.extend(
            (
                length / scale,
                (n[:, i] * n[:, j]).sum(-1),
                (n[:, i] * direction).sum(-1),
                (n[:, j] * direction).sum(-1),
            )
        )
    return torch.stack(values, -1).contiguous()


@dataclass
class SeedPool:
    poses: torch.Tensor
    selections: torch.Tensor
    scores: torch.Tensor
    gaps: torch.Tensor
    angles: torch.Tensor


def measurements(poses, cp, cn, pp, pn):
    cw = torch.einsum("bij,bcj->bci", poses[:, :3, :3], cp) + poses[:, None, :3, 3]
    nw = torch.einsum("bij,bcj->bci", poses[:, :3, :3], cn)
    gaps = torch.linalg.vector_norm(cw - pp, dim=-1)
    angles = torch.rad2deg(torch.acos(-(nw * pn).sum(-1).clamp(-1, 1)))
    return gaps, angles


def generate_seeds_iter(targets, reference, parents, config, device="cuda:0"):
    """Bounded Cartesian sampling is CPU metadata; all matching/fits run on CUDA."""
    if len(targets) == 1:
        t = targets[0]
        ci = _diverse_indices(t.child_global, config.global_samples_per_contact)
        pi = _diverse_indices(t.parent_global, config.global_samples_per_contact)
        pairs = sorted(
            itertools.product(ci, pi),
            key=lambda v: (
                t.child_global.relocation[v[0]] + t.parent_global.relocation[v[1]],
                v,
            ),
        )
        count = min(len(pairs) * config.twist_samples, config.hypothesis_count * 8)
        pair_indices = tensor(pairs, device, torch.long).repeat_interleave(
            config.twist_samples, 0
        )[:count]
        twist = (torch.arange(count, device=device) % config.twist_samples) * (
            2 * math.pi / config.twist_samples
        )
        cp = tensor(t.child_global.points, device)[pair_indices[:, 0]]
        cn = tensor(t.child_global.normals, device)[pair_indices[:, 0]]
        pp = tensor(t.parent_global.points, device)[pair_indices[:, 1]]
        pn = tensor(t.parent_global.normals, device)[pair_indices[:, 1]]
        parent = tensor(parents[t.cluster.parent], device)
        pp = pp @ parent[:3, :3].T + parent[:3, 3]
        pn = pn @ parent[:3, :3].T
        ref = tensor(reference, device)
        r = (
            exp_so3(-twist[:, None] * pn)
            @ align_normals(cn @ ref[:3, :3].T, -pn)
            @ ref[:3, :3]
        )
        poses = torch.eye(4, device=device).repeat(count, 1, 1)
        poses[:, :3, :3] = r
        poses[:, :3, 3] = pp - (r @ cp[..., None]).squeeze(-1)
        scores = (
            tensor(t.child_global.relocation, device)[pair_indices[:, 0]]
            + tensor(t.parent_global.relocation, device)[pair_indices[:, 1]]
        )
        gaps, angles = measurements(
            poses, cp[:, None], cn[:, None], pp[:, None], pn[:, None]
        )
        return SeedPool(poses, pair_indices[:, None], scores, gaps, angles)
    choices = [
        [
            _diverse_indices(
                getattr(t, side + "_global"), config.global_samples_per_contact
            )
            for t in targets
        ]
        for side in ("child", "parent")
    ]
    combos = [
        tensor(
            _bounded_combinations(c, config.multi_combination_limit), device, torch.long
        )
        for c in choices
    ]
    points, normals = [], []
    for side, indices in zip(("child", "parent"), combos):
        ps, ns = [], []
        for k, t in enumerate(targets):
            samples = getattr(t, side + "_global")
            p = tensor(samples.points, device)[indices[:, k]]
            n = tensor(samples.normals, device)[indices[:, k]]
            if side == "parent":
                pose = tensor(parents[t.cluster.parent], device)
                p = p @ pose[:3, :3].T + pose[:3, 3]
                n = -n @ pose[:3, :3].T
            ps.append(p)
            ns.append(n)
        points.append(torch.stack(ps, 1).contiguous())
        normals.append(torch.stack(ns, 1).contiguous())
    scale = max(2 * config.contact_gap_tolerance, 1e-6)
    ds = [descriptors(p, n, scale) for p, n in zip(points, normals)]
    errors = yield ("match", (ds[0], ds[1]))
    limit = min(config.geometric_match_limit, config.hypothesis_count * 8)
    # Stable sort keeps ties reproducible across runs and geometry groups.
    selected = torch.argsort(errors.flatten(), stable=True)[
        : min(limit * 2, errors.numel())
    ]
    ai, bi = selected // len(ds[1]), selected % len(ds[1])
    # Preserve the CPU face-mode uniqueness rule before truncating the seed pool.
    faces = torch.stack(
        [
            torch.stack(
                (
                    tensor(t.child_global.face_ids, device, torch.long)[
                        combos[0][ai, k]
                    ],
                    tensor(t.parent_global.face_ids, device, torch.long)[
                        combos[1][bi, k]
                    ],
                ),
                -1,
            )
            for k, t in enumerate(targets)
        ],
        1,
    ).flatten(1)
    _, inverse = torch.unique(faces, dim=0, return_inverse=True)
    first = torch.full((len(selected),), len(selected), device=device, dtype=torch.long)
    first.scatter_reduce_(
        0, inverse, torch.arange(len(selected), device=device), reduce="amin"
    )
    keep = torch.sort(first).values[:limit]
    keep = keep[keep < len(selected)]
    ai, bi, selected = ai[keep], bi[keep], selected[keep]
    cp, pp = points[0][ai].contiguous(), points[1][bi].contiguous()
    cn, dn = normals[0][ai].contiguous(), normals[1][bi].contiguous()
    poses = yield ("fit", (cp, pp, cn, dn))
    gaps, angles = measurements(poses, cp, cn, pp, -dn)
    scores = (
        errors.flatten()[selected]
        + gaps.sum(-1) / scale
        + torch.deg2rad(angles).sum(-1)
    )
    return SeedPool(
        poses, torch.stack((combos[0][ai], combos[1][bi]), -1), scores, gaps, angles
    )


def diverse_order(poses, scores, config, limit):
    """Greedy ranked SE(3)^N suppression on device, one final index readback."""
    order = torch.argsort(scores, stable=True)
    ordered = poses[order]
    if ordered.ndim == 3:
        ordered = ordered[:, None]
    count = len(ordered)
    # Chunking callers bound this matrix to the seed pool, never all FPSA worlds.
    dt = torch.linalg.vector_norm(
        ordered[:, None, :, :3, 3] - ordered[None, :, :, :3, 3], dim=-1
    )
    trace = torch.einsum("anij,bnij->abn", ordered[..., :3, :3], ordered[..., :3, :3])
    close = (
        (dt < config.dedup_translation)
        & (trace > 1 + 2 * math.cos(math.radians(config.dedup_rotation_deg)))
    ).all(-1)
    selected = torch.zeros(count, device=poses.device, dtype=torch.bool)
    blocked = torch.zeros_like(selected)
    # Fixed-length GPU operations avoid a per-candidate device synchronization.
    for _ in range(min(limit, count)):
        available = ~blocked
        i = available.to(torch.int32).argmax()
        valid = available.any()
        selected[i] |= valid
        blocked |= close[i] & valid
        blocked[i] = True
    return order[selected.nonzero().flatten()]


def evaluate_matching_jobs(jobs):
    """Batch compatible descriptor grids or rigid fits across geometry requests."""
    from collections import defaultdict

    groups = defaultdict(list)
    for index, (kind, arrays) in enumerate(jobs):
        shape = (
            tuple(a.shape for a in arrays) if kind == "match" else arrays[0].shape[1:]
        )
        groups[(kind, shape)].append((index, arrays))
    output = [None] * len(jobs)
    for (kind, _), group in groups.items():
        device = group[0][1][0].device
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            if kind == "match":
                a, b = [
                    torch.stack([arrays[k] for _, arrays in group]) for k in range(2)
                ]
                scores = torch.empty(
                    (len(group), a.shape[1], b.shape[1]), device=device
                )
                wp.launch(
                    _match_batched,
                    scores.shape,
                    [wp.from_torch(a), wp.from_torch(b), wp.from_torch(scores)],
                    device=str(device),
                )
                for row, (index, _) in enumerate(group):
                    output[index] = scores[row]
            else:
                arrays = [
                    torch.cat([values[k] for _, values in group]) for k in range(4)
                ]
                poses = torch.zeros((len(arrays[0]), 4, 4), device=device)
                wp.launch(
                    _fit,
                    len(poses),
                    [
                        *[wp.from_torch(a, dtype=wp.vec3) for a in arrays],
                        wp.from_torch(poses),
                    ],
                    device=str(device),
                )
                offset = 0
                for index, values in group:
                    output[index] = poses[offset : offset + len(values[0])]
                    offset += len(values[0])
    return output


def generate_seeds(*args, **kwargs):
    job = generate_seeds_iter(*args, **kwargs)
    try:
        pending = next(job)
        while True:
            pending = job.send(evaluate_matching_jobs([pending])[0])
    except StopIteration as done:
        return done.value
