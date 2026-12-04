"""Collision-only, GPU resident adapter over PhysicsDR's Newton/MuJoCo models.

No integration, forward dynamics, or CPU contact-buffer readback occurs in evaluate.
The returned tensors alias reusable buffers and must be cloned if retained.
"""

from __future__ import annotations

import itertools
import time

import mujoco_warp as mjw
import torch
import warp as wp

from sim_newton_world.PhysicsDR.core import PLANE


@wp.kernel(enable_backward=False)
def _write_poses(
    poses: wp.array3d(dtype=wp.float32),
    starts: wp.array2d(dtype=wp.int32),
    joint_q: wp.array(dtype=wp.float32),
):
    w, o = wp.tid()
    r = wp.mat33(
        poses[w, o, 0],
        poses[w, o, 1],
        poses[w, o, 2],
        poses[w, o, 4],
        poses[w, o, 5],
        poses[w, o, 6],
        poses[w, o, 8],
        poses[w, o, 9],
        poses[w, o, 10],
    )
    q = wp.quat_from_matrix(r)
    s = starts[w, o]
    for k in range(3):
        joint_q[s + k] = poses[w, o, k * 4 + 3]
    for k in range(4):
        joint_q[s + 3 + k] = q[k]


@wp.kernel(enable_backward=False)
def _depths(
    count: wp.array(dtype=wp.int32),
    distances: wp.array(dtype=wp.float32),
    worlds: wp.array(dtype=wp.int32),
    geoms: wp.array(dtype=wp.vec2i),
    objects: wp.array2d(dtype=wp.int32),
    pairs: wp.array2d(dtype=wp.int32),
    depths: wp.array2d(dtype=wp.float32),
):
    c = wp.tid()
    if c < count[0]:
        w = worlds[c]
        g = geoms[c]
        if w >= 0 and w < objects.shape[0] and g[0] >= 0 and g[1] >= 0:
            a = objects[w, g[0]]
            b = objects[w, g[1]]
            if a >= 0 and b >= 0:
                p = pairs[a, b]
                if p >= 0:
                    d = wp.max(0.0, -distances[c])
                    if not wp.isfinite(distances[c]):
                        d = 3.402823e38
                    wp.atomic_max(depths, w, p, d)


@wp.kernel(enable_backward=False)
def _deepest_ids(
    count: wp.array(dtype=wp.int32),
    distances: wp.array(dtype=wp.float32),
    worlds: wp.array(dtype=wp.int32),
    geoms: wp.array(dtype=wp.vec2i),
    objects: wp.array2d(dtype=wp.int32),
    pairs: wp.array2d(dtype=wp.int32),
    depths: wp.array2d(dtype=wp.float32),
    ids: wp.array2d(dtype=wp.int32),
):
    c = wp.tid()
    if c < count[0]:
        w = worlds[c]
        g = geoms[c]
        if w >= 0 and w < objects.shape[0] and g[0] >= 0 and g[1] >= 0:
            a = objects[w, g[0]]
            b = objects[w, g[1]]
            if a >= 0 and b >= 0:
                p = pairs[a, b]
                if p >= 0 and -distances[c] == depths[w, p] and depths[w, p] > 0.0:
                    wp.atomic_min(ids, w, p, c)


@wp.kernel(enable_backward=False)
def _contact_geometry(
    ids: wp.array2d(dtype=wp.int32),
    positions: wp.array(dtype=wp.vec3),
    frames: wp.array(dtype=wp.mat33),
    geoms: wp.array(dtype=wp.vec2i),
    objects: wp.array2d(dtype=wp.int32),
    pair_first: wp.array(dtype=wp.int32),
    points: wp.array2d(dtype=wp.vec3),
    normals: wp.array2d(dtype=wp.vec3),
):
    w, p = wp.tid()
    c = ids[w, p]
    if c < positions.shape[0]:
        points[w, p] = positions[c]
        sign = float(1.0)
        if objects[w, geoms[c][0]] != pair_first[p]:
            sign = -1.0
        normals[w, p] = sign * wp.vec3(
            frames[c][0, 0], frames[c][0, 1], frames[c][0, 2]
        )


class NewtonBatchCollisionEvaluator:
    """A fixed-capacity geometry-compatible batch, reusable for arbitrary poses.

    All mesh bodies remain dynamic in the model so MuJoCo does not omit fixed/
    fixed collision pairs. Optimization decides which variables can move.
    """

    def __init__(self, evaluator, hypothesis, names, *, capacity=128, pairs=None, hypotheses=None):
        if not evaluator.device.is_cuda:
            raise ValueError("GPU hypothesis generation requires a CUDA device")
        self.names = tuple(names)
        self.capacity = capacity
        self.device = evaluator.device
        self.calls = 0
        self.timings = []
        start = time.perf_counter()
        worlds = [hypothesis] * capacity if hypotheses is None else list(hypotheses)
        if len(worlds) != capacity:
            raise ValueError("Each collision slot needs its own geometry assignment")
        prepared = evaluator.prepare_batch(worlds, self.names)
        self.input_to_slot = torch.as_tensor(prepared.input_to_slot, device=str(self.device), dtype=torch.long)
        self.slot_to_input = torch.as_tensor(prepared.slot_to_input, device=str(self.device), dtype=torch.long)
        self.heterogeneous = hypotheses is not None
        self.batch = prepared.batch
        self.pairs = tuple(pairs or itertools.combinations((*self.names, PLANE), 2))
        mapping, lookup, _ = evaluator._contact_ids(self.batch, self.pairs, ())
        object_names = tuple(self.batch.shape_ids[0])
        self.starts = wp.array(
            self.batch.free_joint_q_starts, dtype=wp.int32, device=self.device
        )
        self.objects = wp.array(mapping, dtype=wp.int32, device=self.device)
        self.lookup = wp.array(lookup, dtype=wp.int32, device=self.device)
        self.first = wp.array(
            [object_names.index(a) for a, _ in self.pairs],
            dtype=wp.int32,
            device=self.device,
        )
        shape = (capacity, len(self.pairs))
        self.depths = wp.zeros(shape, dtype=float, device=self.device)
        self.ids = wp.empty(shape, dtype=wp.int32, device=self.device)
        self.points = wp.zeros(shape, dtype=wp.vec3, device=self.device)
        self.normals = wp.zeros(shape, dtype=wp.vec3, device=self.device)
        self.poses = torch.eye(4, device=str(self.device)).repeat(
            capacity, len(names), 1, 1
        )
        self.pose_wp = wp.from_torch(self.poses.reshape(capacity, len(names), 16))
        self.graph = None
        self.stream = wp.Stream(self.device)
        self.stream.wait_stream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device.ordinal))
        )
        with wp.ScopedStream(self.stream):
            self._run()
            with wp.ScopedCapture(device=self.device) as capture:
                self._run()
            self.graph = capture.graph
        wp.synchronize_device(self.device)
        self.build_seconds = time.perf_counter() - start

    def _run(self):
        batch = self.batch
        solver = batch.solver
        data = solver.mjw_data
        wp.launch(
            _write_poses,
            (self.capacity, len(self.names)),
            [self.pose_wp, self.starts, batch.state_in.joint_q],
            device=self.device,
        )
        solver._update_mjc_data(data, batch.model, batch.state_in)
        mjw.kinematics(solver.mjw_model, data)
        mjw.collision(solver.mjw_model, data)
        self.depths.zero_()
        self.ids.fill_(2147483647)
        self.points.zero_()
        self.normals.zero_()
        args = [
            data.nacon,
            data.contact.dist,
            data.contact.worldid,
            data.contact.geom,
            self.objects,
            self.lookup,
            self.depths,
        ]
        wp.launch(_depths, data.contact.dist.shape[0], args, device=self.device)
        wp.launch(
            _deepest_ids,
            data.contact.dist.shape[0],
            [*args, self.ids],
            device=self.device,
        )
        wp.launch(
            _contact_geometry,
            self.depths.shape,
            [
                self.ids,
                data.contact.pos,
                data.contact.frame,
                data.contact.geom,
                self.objects,
                self.first,
                self.points,
                self.normals,
            ],
            device=self.device,
        )

    @property
    def native_contacts(self):
        """Live native GPU buffers; only entries below count[0] are valid.

        Frames contain the first-to-second geometry normal in their first row.
        Signed distance is negative for penetration. These aliases are overwritten
        by evaluate(), so consumers retaining history must copy on device.
        """
        data = self.batch.solver.mjw_data
        return {
            "count": data.nacon,
            "position": data.contact.pos,
            "frame": data.contact.frame,
            "signed_distance": data.contact.dist,
            "world_id": data.contact.worldid,
            "geometry_ids": data.contact.geom,
        }

    def evaluate(self, poses):
        """Return per-pair depths, positions, normals (first object -> second).

        Input is a CUDA tensor (B, objects, 4, 4), B <= capacity. Overflow is
        fail-closed on device: no truncated contact set can pass filtering.
        """
        if poses.device.type != "cuda" or poses.shape[1:] != self.poses.shape[1:]:
            raise ValueError("Expected CUDA poses of shape (B, objects, 4, 4)")
        count = len(poses)
        if not 0 < count <= self.capacity:
            raise ValueError("Collision batch exceeds capacity or is empty")
        if self.heterogeneous:
            if count != self.capacity:
                raise ValueError("Mixed collision batches require explicit geometry for every slot")
            self.poses.copy_(poses[self.slot_to_input])
        else:
            self.poses[:count].copy_(poses)
        if count < self.capacity:
            self.poses[count:].copy_(
                poses[:1].expand(self.capacity - count, -1, -1, -1)
            )
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        begin.record()
        torch_stream = wp.stream_from_torch(torch.cuda.current_stream(poses.device))
        self.stream.wait_stream(torch_stream)
        with wp.ScopedStream(self.stream):
            wp.capture_launch(self.graph)
        torch_stream.wait_stream(self.stream)
        data = self.batch.solver.mjw_data
        depths = wp.to_torch(self.depths)[:count]
        overflow = wp.to_torch(data.nacon)[0] > data.contact.dist.shape[0]
        depths.masked_fill_(overflow, float("inf"))
        end.record()
        self.timings.append((begin, end))
        self.calls += 1
        if self.heterogeneous:
            return (depths[self.input_to_slot], wp.to_torch(self.points)[self.input_to_slot],
                    wp.to_torch(self.normals)[self.input_to_slot])
        return depths, wp.to_torch(self.points)[:count], wp.to_torch(self.normals)[:count]
