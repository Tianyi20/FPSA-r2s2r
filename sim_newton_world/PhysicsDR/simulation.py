"""Batched Newton/MuJoCo evaluation and independent physics validation."""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .core import (
    PLANE,
    MotionObjectiveConfig,
    ObjectAsset,
    ShapeConfig,
    SolverConfig,
    ValidationConfig,
    WorldHypothesis,
    wp_transform,
)


@wp.kernel(enable_backward=False)
def accumulate_normalized_motion(
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_ids: wp.array2d(dtype=wp.int32),
    linear_scales: wp.array(dtype=wp.float32),
    angular_scales: wp.array(dtype=wp.float32),
    previous_linear: wp.array2d(dtype=wp.float32),
    previous_angular: wp.array2d(dtype=wp.float32),
    linear_integrals: wp.array2d(dtype=wp.float32),
    angular_integrals: wp.array2d(dtype=wp.float32),
    dt: float,
):
    world_id, object_id = wp.tid()
    velocity = body_qd[body_ids[world_id, object_id]]
    linear = wp.length(wp.spatial_top(velocity)) / linear_scales[object_id]
    angular = wp.length(wp.spatial_bottom(velocity)) / angular_scales[object_id]
    linear_integrals[world_id, object_id] += (
        0.5 * dt * (previous_linear[world_id, object_id] + linear)
    )
    angular_integrals[world_id, object_id] += (
        0.5 * dt * (previous_angular[world_id, object_id] + angular)
    )
    previous_linear[world_id, object_id] = linear
    previous_angular[world_id, object_id] = angular


@wp.kernel(enable_backward=False)
def accumulate_initial_penetration(
    contact_count: wp.array(dtype=wp.int32),
    contact_distances: wp.array(dtype=wp.float32),
    contact_world_ids: wp.array(dtype=wp.int32),
    contact_geoms: wp.array(dtype=wp.vec2i),
    dynamic_geoms: wp.array2d(dtype=wp.int32),
    max_penetrations: wp.array(dtype=wp.float32),
):
    contact_id = wp.tid()
    if contact_id < contact_count[0]:
        world_id = contact_world_ids[contact_id]
        geoms = contact_geoms[contact_id]
        if (
            world_id >= 0
            and world_id < dynamic_geoms.shape[0]
            and geoms[0] >= 0
            and geoms[0] < dynamic_geoms.shape[1]
            and geoms[1] >= 0
            and geoms[1] < dynamic_geoms.shape[1]
            and (
                dynamic_geoms[world_id, geoms[0]] != 0
                or dynamic_geoms[world_id, geoms[1]] != 0
            )
        ):
            distance = contact_distances[contact_id]
            penetration = wp.max(0.0, -distance)
            if not wp.isfinite(distance):
                penetration = 3.402823e38
            wp.atomic_max(max_penetrations, world_id, penetration)


@wp.kernel(enable_backward=False)
def compute_pose_drift(
    body_q: wp.array(dtype=wp.transform),
    body_ids: wp.array2d(dtype=wp.int32),
    initial_positions: wp.array2d(dtype=wp.vec3),
    initial_rotations: wp.array2d(dtype=wp.quat),
    position_scale: float,
    rotation_scale: float,
    rotation_weight: float,
    position_drifts: wp.array2d(dtype=wp.float32),
    rotation_drifts: wp.array2d(dtype=wp.float32),
    drift_terms: wp.array2d(dtype=wp.float32),
    drift_costs: wp.array(dtype=wp.float32),
):
    world_id, object_id = wp.tid()
    final_pose = body_q[body_ids[world_id, object_id]]
    final_position = wp.transform_get_translation(final_pose)
    final_rotation = wp.normalize(wp.transform_get_rotation(final_pose))
    initial_rotation = wp.normalize(initial_rotations[world_id, object_id])

    position_drift = wp.length(final_position - initial_positions[world_id, object_id])
    if wp.dot(final_rotation, initial_rotation) < 0.0:
        initial_rotation = -initial_rotation
    # This chordal form is equivalent to the quaternion geodesic angle but is
    # much more accurate than acos(dot(q1, q2)) for small rotations in float32.
    rotation_drift = 4.0 * wp.atan2(
        wp.length(final_rotation - initial_rotation),
        wp.length(final_rotation + initial_rotation),
    )
    position_term = position_drift / position_scale
    rotation_term = rotation_drift / rotation_scale
    drift_term = (
        position_term * position_term + rotation_weight * rotation_term * rotation_term
    )

    position_drifts[world_id, object_id] = position_drift
    rotation_drifts[world_id, object_id] = rotation_drift
    drift_terms[world_id, object_id] = drift_term
    wp.atomic_add(drift_costs, world_id, drift_term)


@dataclass(frozen=True)
class BatchEvaluation:
    qualities: np.ndarray
    motion_costs: np.ndarray
    drift_costs: np.ndarray
    max_penetrations: np.ndarray
    linear_terms: np.ndarray
    angular_terms: np.ndarray
    position_drifts: np.ndarray
    rotation_drifts_deg: np.ndarray
    drift_terms: np.ndarray
    settled_poses: tuple[dict[str, np.ndarray], ...]


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    non_finite_state: bool
    max_penetration: float
    max_linear_speed: float
    max_angular_speed: float
    max_position_drift: float
    max_rotation_drift_deg: float
    contact_persistence: Mapping[str, float]
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "non_finite_state": self.non_finite_state,
            "max_penetration": self.max_penetration,
            "max_linear_speed": self.max_linear_speed,
            "max_angular_speed": self.max_angular_speed,
            "max_position_drift": self.max_position_drift,
            "max_rotation_drift_deg": self.max_rotation_drift_deg,
            "contact_persistence": dict(self.contact_persistence),
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass
class _SimulationBatch:
    model: newton.Model
    solver: newton.solvers.SolverMuJoCo
    state_in: newton.State
    state_out: newton.State
    control: newton.Control
    body_ids: np.ndarray
    shape_ids: tuple[dict[str, tuple[int, ...]], ...]


class NewtonBatchEvaluator:
    """Evaluate batched hypotheses for QD and perform independent validation."""

    def __init__(
        self,
        assets: Mapping[str, ObjectAsset],
        shape_config: ShapeConfig,
        solver_config: SolverConfig,
        objective_config: MotionObjectiveConfig,
        *,
        device: wp.context.Device,
        viewer=None,
        use_cuda_graph: bool = True,
    ):
        self.assets = assets
        self.shape_config = shape_config
        self.solver_config = solver_config
        self.objective_config = objective_config
        self.device = device
        self.viewer = viewer
        self.use_cuda_graph = bool(use_cuda_graph)
        if self.use_cuda_graph and solver_config.sim_substeps % 2:
            raise ValueError("CUDA Graph requires an even simulation.sim_substeps")
        self._cuda_graph_enabled = self.use_cuda_graph and bool(
            getattr(device, "is_cuda", False)
        )
        self.sim_time = 0.0
        self._viewer_camera_initialized = False

    def evaluate(
        self,
        hypotheses: Sequence[WorldHypothesis],
        simulated_objects: Sequence[str],
        objective_objects: Sequence[str] | None = None,
        kinematic_objects: Sequence[str] = (),
    ) -> BatchEvaluation:
        """Run one QD batch and compute motion, drift, and penetration quality."""
        if not hypotheses:
            raise ValueError("Cannot evaluate an empty hypothesis batch")
        names = tuple(simulated_objects)
        objective_names = tuple(objective_objects or names)
        missing = set(objective_names) - set(names)
        if missing:
            raise ValueError(f"Objective objects are not simulated: {sorted(missing)}")

        batch = self._build_batch(
            hypotheses, names, kinematic_objects=kinematic_objects
        )
        dynamic_objects = tuple(name for name in names if name not in kinematic_objects)

        objective_indices = np.asarray([names.index(name) for name in objective_names])
        objective_body_ids = batch.body_ids[:, objective_indices]
        world_count, object_count = objective_body_ids.shape
        body_ids_wp = wp.array(objective_body_ids, dtype=wp.int32, device=self.device)
        linear_scales = wp.array(
            [self.objective_config.linear_scale(name) for name in objective_names],
            dtype=wp.float32,
            device=self.device,
        )
        angular_scales = wp.array(
            [self.objective_config.angular_scale(name) for name in objective_names],
            dtype=wp.float32,
            device=self.device,
        )
        previous_linear = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        previous_angular = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        linear_integrals = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        angular_integrals = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        max_penetrations_wp = wp.zeros(
            world_count, dtype=wp.float32, device=self.device
        )
        contact_data = batch.solver.mjw_data
        if contact_data is None:
            raise RuntimeError("MuJoCo Warp contact data is unavailable")
        dynamic_geoms = wp.array(
            self._dynamic_geom_mask(batch, dynamic_objects),
            dtype=wp.int32,
            device=self.device,
        )

        def accumulate_motion() -> None:
            wp.launch(
                accumulate_normalized_motion,
                dim=(world_count, object_count),
                inputs=[
                    batch.state_in.body_qd,
                    body_ids_wp,
                    linear_scales,
                    angular_scales,
                    previous_linear,
                    previous_angular,
                    linear_integrals,
                    angular_integrals,
                    self.solver_config.dt,
                ],
                device=self.device,
            )

        def accumulate_penetration() -> None:
            wp.launch(
                accumulate_initial_penetration,
                dim=contact_data.naconmax,
                inputs=[
                    contact_data.nacon,
                    contact_data.contact.dist,
                    contact_data.contact.worldid,
                    contact_data.contact.geom,
                    dynamic_geoms,
                    max_penetrations_wp,
                ],
                device=self.device,
            )

        steps = max(1, math.ceil(self.solver_config.duration / self.solver_config.dt))
        if steps % self.solver_config.sim_substeps != 0:
            raise ValueError(
                "Simulation steps must be divisible by sim_substeps when tail steps are disabled"
            )
        frames = steps // self.solver_config.sim_substeps
        rollout_start = time.perf_counter()
        initial_graph = self.capture_sim(
            batch,
            accumulate_motion,
            after_first_step=accumulate_penetration,
        )
        motion_graph = (
            self.capture_sim(batch, accumulate_motion) if frames > 1 else initial_graph
        )
        completed_steps = 0
        frame_duration = self.solver_config.sim_substeps * self.solver_config.dt
        for frame in range(frames):
            graph = initial_graph if frame == 0 else motion_graph
            if graph is None:
                self.simulate(
                    batch,
                    accumulate_motion,
                    after_first_step=(accumulate_penetration if frame == 0 else None),
                )
            else:
                wp.capture_launch(graph)
            completed_steps += self.solver_config.sim_substeps
            self.sim_time += frame_duration
            self._render(batch, completed_steps - 1)

        duration = steps * self.solver_config.dt
        wp.synchronize_device(self.device)
        rollout_elapsed = time.perf_counter() - rollout_start
        print(
            f"\n[physics_rollout] worlds={world_count}, "
            f"sim_time={duration:.2f}s, wall_time={rollout_elapsed:.2f}s, "
            f"RT factor: {world_count * duration / rollout_elapsed:.2f}",
            flush=True,
        )
        linear_terms = linear_integrals.numpy().astype(np.float64) / duration
        angular_terms = angular_integrals.numpy().astype(np.float64) / duration
        motion_costs = np.sum(
            linear_terms + self.objective_config.rotation_weight * angular_terms,
            axis=1,
        )

        initial_positions = np.empty((world_count, object_count, 3), dtype=np.float32)
        initial_rotations = np.empty((world_count, object_count, 4), dtype=np.float32)
        for world_id, hypothesis in enumerate(hypotheses):
            for object_id, name in enumerate(objective_names):
                pose = hypothesis.poses[name]
                initial_positions[world_id, object_id] = pose[:3, 3]
                initial_rotations[world_id, object_id] = Rotation.from_matrix(
                    pose[:3, :3]
                ).as_quat()

        position_drifts_wp = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        rotation_drifts_wp = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        drift_terms_wp = wp.zeros(
            (world_count, object_count), dtype=wp.float32, device=self.device
        )
        drift_costs_wp = wp.zeros(world_count, dtype=wp.float32, device=self.device)
        wp.launch(
            compute_pose_drift,
            dim=(world_count, object_count),
            inputs=[
                batch.state_in.body_q,
                body_ids_wp,
                wp.array(initial_positions, dtype=wp.vec3, device=self.device),
                wp.array(initial_rotations, dtype=wp.quat, device=self.device),
                self.objective_config.position_drift_scale,
                math.radians(self.objective_config.rotation_drift_scale_deg),
                self.objective_config.drift_rotation_weight,
                position_drifts_wp,
                rotation_drifts_wp,
                drift_terms_wp,
                drift_costs_wp,
            ],
            device=self.device,
        )
        drift_costs = drift_costs_wp.numpy().astype(np.float64)
        initial_penetrations = max_penetrations_wp.numpy().astype(np.float64)
        total_costs = motion_costs + self.objective_config.drift_weight * drift_costs
        qualities = 1.0 / (1.0 + total_costs)
        penetration_feasible = np.isfinite(initial_penetrations) & (
            initial_penetrations <= self.objective_config.max_penetration
        )
        qualities = np.where(
            penetration_feasible & np.isfinite(qualities), qualities, 0.0
        )
        motion_costs = np.where(np.isfinite(motion_costs), motion_costs, np.inf)
        drift_costs = np.where(np.isfinite(drift_costs), drift_costs, np.inf)
        evaluation = BatchEvaluation(
            qualities=qualities,
            motion_costs=motion_costs,
            drift_costs=drift_costs,
            max_penetrations=initial_penetrations,
            linear_terms=linear_terms,
            angular_terms=angular_terms,
            position_drifts=position_drifts_wp.numpy().astype(np.float64),
            rotation_drifts_deg=np.rad2deg(
                rotation_drifts_wp.numpy().astype(np.float64)
            ),
            drift_terms=drift_terms_wp.numpy().astype(np.float64),
            settled_poses=self._extract_poses(batch, names),
        )
        motion_graph = None
        batch = None
        return evaluation

    @staticmethod
    def _dynamic_geom_mask(
        batch: _SimulationBatch,
        dynamic_objects: Sequence[str],
    ) -> np.ndarray:
        solver = batch.solver
        shape_mapping = solver.mjc_geom_to_newton_shape
        if shape_mapping is None:
            raise RuntimeError("MuJoCo Warp geometry mapping is unavailable")
        geom_to_shape = shape_mapping.numpy()
        dynamic_shape_ids = np.fromiter(
            (
                shape_id
                for world_shapes in batch.shape_ids
                for name in dynamic_objects
                for shape_id in world_shapes[name]
            ),
            dtype=np.int64,
        )
        return np.isin(geom_to_shape, dynamic_shape_ids).astype(np.int32)

    def validate(
        self,
        hypotheses: Sequence[WorldHypothesis],
        simulated_objects: Sequence[str],
        required_edges: Sequence[tuple[str, str]],
        config: ValidationConfig,
    ) -> tuple[tuple[ValidationResult, ...], tuple[dict[str, np.ndarray], ...]]:
        """Replay hypotheses and report physics checks without affecting QD."""
        if not hypotheses:
            return (), ()
        names = tuple(simulated_objects)
        batch = self._build_batch(hypotheses, names)
        initial_poses = self._extract_poses(batch, names)
        world_count = len(hypotheses)
        max_penetration = np.zeros(world_count)
        max_linear_speed = np.zeros(world_count)
        max_angular_speed = np.zeros(world_count)
        non_finite_state = np.zeros(world_count, dtype=bool)
        relation_hits = [dict.fromkeys(required_edges, 0) for _ in hypotheses]
        sample_counts = np.zeros(world_count, dtype=np.int64)

        dt = self.solver_config.dt
        steps = max(1, math.ceil(config.duration / dt))
        tail_start = max(0.0, steps * dt - config.tail_duration)
        body_world = {
            int(body_id): world_id
            for world_id, row in enumerate(batch.body_ids)
            for body_id in row
        }
        shape_lookup = {
            shape_id: (world_id, name)
            for world_id, world_shapes in enumerate(batch.shape_ids)
            for name, object_shape_ids in world_shapes.items()
            for shape_id in object_shape_ids
        }
        for world_id, _, _, distance in self._contact_snapshot(batch, shape_lookup):
            if not np.isfinite(distance):
                non_finite_state[world_id] = True
                continue
            max_penetration[world_id] = max(
                max_penetration[world_id], max(0.0, -distance)
            )

        def sample_validation(elapsed: float) -> None:
            contact_snapshot = self._contact_snapshot(batch, shape_lookup)
            for world_id, _, _, distance in contact_snapshot:
                if not np.isfinite(distance):
                    non_finite_state[world_id] = True
                    continue
                max_penetration[world_id] = max(
                    max_penetration[world_id], max(0.0, -distance)
                )
            if elapsed + 1.0e-12 < tail_start:
                return

            observed_edges = [set() for _ in hypotheses]
            for world_id, left_name, right_name, distance in contact_snapshot:
                if distance > config.contact_distance:
                    continue
                pair = frozenset((left_name, right_name))
                for edge in required_edges:
                    if pair == frozenset(edge):
                        observed_edges[world_id].add(edge)

            for world_id, edges in enumerate(observed_edges):
                for edge in edges:
                    relation_hits[world_id][edge] += 1

            poses = batch.state_in.body_q.numpy()
            velocities = batch.state_in.body_qd.numpy()
            for body_id, world_id in body_world.items():
                if not np.all(np.isfinite(poses[body_id])) or not np.all(
                    np.isfinite(velocities[body_id])
                ):
                    non_finite_state[world_id] = True
                    continue
                max_linear_speed[world_id] = max(
                    max_linear_speed[world_id],
                    float(np.linalg.norm(velocities[body_id, :3])),
                )
                max_angular_speed[world_id] = max(
                    max_angular_speed[world_id],
                    float(np.linalg.norm(velocities[body_id, 3:])),
                )
            sample_counts[:] += 1

        graph = self.capture_sim(batch)
        if steps % self.solver_config.sim_substeps != 0:
            raise ValueError(
                "Simulation steps must be divisible by sim_substeps when tail steps are disabled"
            )
        frames = steps // self.solver_config.sim_substeps
        completed_steps = 0
        frame_duration = self.solver_config.sim_substeps * dt
        for _ in range(frames):
            if graph is None:
                self.simulate(batch)
            else:
                wp.capture_launch(graph)
            completed_steps += self.solver_config.sim_substeps
            self.sim_time += frame_duration
            self._render(batch, completed_steps - 1)
            if completed_steps % config.sample_stride == 0:
                sample_validation(completed_steps * dt)

        settled_poses = self._extract_poses(batch, names)
        results = []
        for world_id in range(world_count):
            position_drift = 0.0
            rotation_drift = 0.0
            for name in names:
                before = initial_poses[world_id][name]
                after = settled_poses[world_id][name]
                if not np.all(np.isfinite(after)):
                    non_finite_state[world_id] = True
                    continue
                position_drift = max(
                    position_drift,
                    float(np.linalg.norm(after[:3, 3] - before[:3, 3])),
                )
                delta = Rotation.from_matrix(before[:3, :3].T @ after[:3, :3])
                rotation_drift = max(
                    rotation_drift, float(np.rad2deg(delta.magnitude()))
                )

            denominator = max(1, int(sample_counts[world_id]))
            persistence = {
                f"{source}->{target}": relation_hits[world_id][(source, target)]
                / denominator
                for source, target in required_edges
            }
            reasons = []
            if non_finite_state[world_id]:
                reasons.append("non_finite_state")
            if max_penetration[world_id] > config.max_penetration:
                reasons.append("penetration")
            if max_linear_speed[world_id] > config.max_linear_speed:
                reasons.append("tail_linear_speed")
            if max_angular_speed[world_id] > config.max_angular_speed:
                reasons.append("tail_angular_speed")
            if position_drift > config.max_position_drift:
                reasons.append("position_drift")
            if rotation_drift > config.max_rotation_drift_deg:
                reasons.append("rotation_drift")
            if any(
                value < config.min_contact_persistence for value in persistence.values()
            ):
                reasons.append("contact_persistence")
            results.append(
                ValidationResult(
                    passed=not reasons,
                    non_finite_state=bool(non_finite_state[world_id]),
                    max_penetration=float(max_penetration[world_id]),
                    max_linear_speed=float(max_linear_speed[world_id]),
                    max_angular_speed=float(max_angular_speed[world_id]),
                    max_position_drift=position_drift,
                    max_rotation_drift_deg=rotation_drift,
                    contact_persistence=persistence,
                    failure_reasons=tuple(reasons),
                )
            )
        return tuple(results), settled_poses

    @staticmethod
    def _contact_snapshot(
        batch: _SimulationBatch,
        shape_lookup: Mapping[int, tuple[int, str]],
    ) -> list[tuple[int, str, str, float]]:
        data = batch.solver.mjw_data
        shape_mapping = batch.solver.mjc_geom_to_newton_shape
        if data is None or shape_mapping is None:
            raise RuntimeError("MuJoCo Warp contact data is unavailable")
        count = int(data.nacon.numpy()[0])
        contacts = data.contact
        distance_values = contacts.dist.numpy()[:count]
        geom_pairs = contacts.geom.numpy()[:count]
        world_ids = contacts.worldid.numpy()[:count]
        geom_to_shape = shape_mapping.numpy()
        snapshot = []
        for contact_id, distance in enumerate(distance_values):
            world_id = int(world_ids[contact_id])
            geom0, geom1 = map(int, geom_pairs[contact_id])
            if (
                world_id < 0
                or world_id >= len(geom_to_shape)
                or geom0 < 0
                or geom1 < 0
                or geom0 >= geom_to_shape.shape[1]
                or geom1 >= geom_to_shape.shape[1]
            ):
                continue
            left = shape_lookup.get(int(geom_to_shape[world_id, geom0]))
            right = shape_lookup.get(int(geom_to_shape[world_id, geom1]))
            if (
                left is None
                or right is None
                or left[0] != world_id
                or right[0] != world_id
            ):
                continue
            snapshot.append((world_id, left[1], right[1], float(distance)))
        return snapshot

    def _build_batch(
        self,
        hypotheses: Sequence[WorldHypothesis],
        names: tuple[str, ...],
        *,
        kinematic_objects: Sequence[str] = (),
    ) -> _SimulationBatch:
        kinematic = set(kinematic_objects)
        unknown_kinematic = kinematic - set(names)
        if unknown_kinematic:
            raise ValueError(
                f"Kinematic objects are not simulated: {sorted(unknown_kinematic)}"
            )
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.gravity = wp.vec3(*self.solver_config.gravity)
        body_ids = np.empty((len(hypotheses), len(names)), dtype=np.int32)
        shape_ids: list[dict[str, tuple[int, ...]]] = []
        for world_id, hypothesis in enumerate(hypotheses):
            builder.begin_world()
            world_shapes = {}
            for object_id, name in enumerate(names):
                asset = self.assets[name]
                canonical_com = np.asarray(asset.mesh.com, dtype=np.float64)
                sampled_com = canonical_com + hypothesis.com_offsets[name]
                canonical_inertia = (
                    np.asarray(asset.mesh.inertia, dtype=np.float64)
                    * self.shape_config.density
                )
                body_id = builder.add_body(
                    xform=wp_transform(hypothesis.poses[name]),
                    mass=float(asset.mesh.mass) * self.shape_config.density,
                    com=wp.vec3(*sampled_com),
                    inertia=wp.mat33(canonical_inertia),
                    lock_inertia=True,
                    is_kinematic=name in kinematic,
                    label=f"world_{world_id}/{name}",
                )
                builder.add_shape_mesh(
                    body_id,
                    mesh=asset.mesh,
                    cfg=self._shape_config(
                        has_shape_collision=False,
                        is_visible=not asset.render_collision_proxies,
                    ),
                    label=f"world_{world_id}/{name}/visual",
                )
                object_shape_ids = tuple(
                    builder.add_shape_convex_hull(
                        body_id,
                        mesh=part,
                        cfg=self._shape_config(
                            is_visible=asset.render_collision_proxies,
                        ),
                        custom_attributes={
                            "mujoco:condim": 6,
                        },
                        label=f"world_{world_id}/{name}/coacd_{part_id:03d}",
                    )
                    for part_id, part in enumerate(asset.convex_parts)
                )
                body_ids[world_id, object_id] = body_id
                world_shapes[name] = object_shape_ids
            ground_id = builder.add_ground_plane(
                height=0.0,
                cfg=newton.ModelBuilder.ShapeConfig(
                    density=0.0,
                    mu=self.shape_config.friction,
                    restitution=self.shape_config.restitution,
                    margin=self.shape_config.margin,
                    gap=self.shape_config.gap,
                    mu_torsional=self.shape_config.mu_torsional,
                    mu_rolling=self.shape_config.mu_rolling,
                    is_visible=True,
                ),
                label=f"world_{world_id}/ground",
            )
            world_shapes[PLANE] = (ground_id,)
            shape_ids.append(world_shapes)
            builder.end_world()

        model = builder.finalize(device=self.device)
        solver = newton.solvers.SolverMuJoCo(
            model,
            solver="newton",
            integrator="implicitfast",
            iterations=self.solver_config.iterations,
            ls_iterations=self.solver_config.line_search_iterations,
            nconmax=self.solver_config.nconmax,
            njmax=self.solver_config.njmax,
            cone="elliptic",
            impratio=self.solver_config.impratio,
            use_mujoco_contacts=True,
        )
        # Overflow is reflected in state validation; avoid repeated console warnings.
        solver.mjw_model.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS
        state_in = model.state()
        state_out = model.state()
        control = model.control()
        if self.viewer is not None:
            self.viewer.set_model(model)
            if hasattr(self.viewer, "renderer"):
                self.viewer.set_world_offsets(wp.vec3(0.5, 0.5, 0.0))
            if not self._viewer_camera_initialized and hasattr(
                self.viewer, "set_camera"
            ):
                self.viewer.set_camera(wp.vec3(0.65, -0.65, 0.45), -20.0, 135.0)
                self._viewer_camera_initialized = True
        return _SimulationBatch(
            model=model,
            solver=solver,
            state_in=state_in,
            state_out=state_out,
            control=control,
            body_ids=body_ids,
            shape_ids=tuple(shape_ids),
        )

    def _shape_config(
        self,
        *,
        has_shape_collision: bool = True,
        is_visible: bool = True,
    ) -> newton.ModelBuilder.ShapeConfig:
        return newton.ModelBuilder.ShapeConfig(
            density=0.0,
            ke = self.shape_config.ke,
            kd = self.shape_config.kd,
            mu=self.shape_config.friction,
            restitution=self.shape_config.restitution,
            margin=self.shape_config.margin,
            gap=self.shape_config.gap,
            mu_torsional=self.shape_config.mu_torsional,
            mu_rolling=self.shape_config.mu_rolling,
            has_shape_collision=has_shape_collision,
            has_particle_collision=False,
            collision_group=1 if has_shape_collision else 0,
            is_visible=is_visible,
        )

    def _device_step(self, batch: _SimulationBatch) -> None:
        batch.state_in.clear_forces()
        batch.solver.step(
            batch.state_in,
            batch.state_out,
            batch.control,
            None,
            self.solver_config.dt,
        )
        batch.state_in, batch.state_out = batch.state_out, batch.state_in

    def simulate(
        self,
        batch: _SimulationBatch,
        after_step: Callable[[], None] | None = None,
        after_first_step: Callable[[], None] | None = None,
    ) -> None:
        for step in range(self.solver_config.sim_substeps):
            self._device_step(batch)
            if after_step is not None:
                after_step()
            if step == 0 and after_first_step is not None:
                after_first_step()

    def capture_sim(
        self,
        batch: _SimulationBatch,
        after_step: Callable[[], None] | None = None,
        after_first_step: Callable[[], None] | None = None,
    ) -> wp.Graph | None:
        if not self._cuda_graph_enabled:
            return None

        state_in = batch.state_in
        state_out = batch.state_out
        try:
            with wp.ScopedCapture(device=self.device) as capture:
                self.simulate(batch, after_step, after_first_step)
        except Exception as exc:
            batch.state_in = state_in
            batch.state_out = state_out
            warnings.warn(
                f"CUDA Graph capture failed; using eager simulation: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

        if batch.state_in is not state_in or batch.state_out is not state_out:
            batch.state_in = state_in
            batch.state_out = state_out
            raise RuntimeError("CUDA Graph requires an even simulation.sim_substeps")
        return capture.graph

    def _render(self, batch: _SimulationBatch, step: int) -> None:
        if self.viewer is None or (step + 1) % self.solver_config.sim_substeps:
            return
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(batch.state_in)
        self.viewer.end_frame()

    @staticmethod
    def _extract_poses(
        batch: _SimulationBatch, names: tuple[str, ...]
    ) -> tuple[dict[str, np.ndarray], ...]:
        body_q = batch.state_in.body_q.numpy()
        poses = []
        for row in batch.body_ids:
            world_poses = {}
            for name, body_id in zip(names, row):
                value = body_q[body_id]
                matrix = np.eye(4, dtype=np.float64)
                quaternion = value[3:]
                if np.all(np.isfinite(quaternion)) and np.linalg.norm(quaternion) > 0.0:
                    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
                else:
                    matrix[:3, :3] = np.nan
                matrix[:3, 3] = value[:3]
                world_poses[name] = matrix
            poses.append(world_poses)
        return tuple(poses)
