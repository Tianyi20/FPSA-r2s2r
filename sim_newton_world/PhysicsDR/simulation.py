"""Batched Newton/MuJoCo evaluation and independent physics validation."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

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


@dataclass(frozen=True)
class BatchEvaluation:
    qualities: np.ndarray
    motion_costs: np.ndarray
    linear_terms: np.ndarray
    angular_terms: np.ndarray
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
    pipeline: newton.CollisionPipeline
    contacts: newton.Contacts
    state_in: newton.State
    state_out: newton.State
    control: newton.Control
    body_ids: np.ndarray
    shape_ids: tuple[dict[str, tuple[int, ...]], ...]


class NewtonBatchEvaluator:
    """Evaluate hypotheses without applying feasibility logic to QD quality."""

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
        """Run one QD batch and compute only the motion-based objective."""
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

        graph = self.capture_sim(batch, accumulate_motion)
        steps = max(1, math.ceil(self.solver_config.duration / self.solver_config.dt))
        if steps % self.solver_config.sim_substeps != 0:
            raise ValueError(
                "Simulation steps must be divisible by sim_substeps when tail steps are disabled"
            )
        frames = steps // self.solver_config.sim_substeps
        completed_steps = 0
        frame_duration = self.solver_config.sim_substeps * self.solver_config.dt
        for _ in range(frames):
            if graph is None:
                self.simulate(batch, accumulate_motion)
            else:
                wp.capture_launch(graph)
            completed_steps += self.solver_config.sim_substeps
            self.sim_time += frame_duration
            self._render(batch, completed_steps - 1)

        duration = steps * self.solver_config.dt
        linear_terms = linear_integrals.numpy().astype(np.float64) / duration
        angular_terms = angular_integrals.numpy().astype(np.float64) / duration
        weights = np.asarray(
            [self.objective_config.weight(name) for name in objective_names],
            dtype=np.float64,
        )
        motion_costs = np.sum(
            weights[None, :]
            * (linear_terms + self.objective_config.rotation_weight * angular_terms),
            axis=1,
        )
        qualities = 1.0 / (1.0 + motion_costs)
        qualities = np.where(np.isfinite(qualities), qualities, 0.0)
        motion_costs = np.where(np.isfinite(motion_costs), motion_costs, np.inf)
        return BatchEvaluation(
            qualities=qualities,
            motion_costs=motion_costs,
            linear_terms=linear_terms,
            angular_terms=angular_terms,
            settled_poses=self._extract_poses(batch, names),
        )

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
        distances = wp.empty(
            batch.model.rigid_contact_max, dtype=wp.float32, device=self.device
        )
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
        for world_id, _, _, distance in self._contact_snapshot(
            batch, distances, shape_lookup
        ):
            if not np.isfinite(distance):
                non_finite_state[world_id] = True
                continue
            max_penetration[world_id] = max(
                max_penetration[world_id], max(0.0, -distance)
            )

        def sample_validation(elapsed: float) -> None:
            contact_snapshot = self._contact_snapshot(batch, distances, shape_lookup)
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
        distances: wp.array,
        shape_lookup: Mapping[int, tuple[int, str]],
    ) -> list[tuple[int, str, str, float]]:
        batch.pipeline.collide(batch.state_in, batch.contacts)
        newton.eval_rigid_contact_kinematics(
            batch.model, batch.state_in, batch.contacts, out_distance=distances
        )
        count = int(batch.contacts.rigid_contact_count.numpy()[0])
        distance_values = distances.numpy()[:count]
        shape0 = batch.contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = batch.contacts.rigid_contact_shape1.numpy()[:count]
        snapshot = []
        for contact_id, distance in enumerate(distance_values):
            left = shape_lookup.get(int(shape0[contact_id]))
            right = shape_lookup.get(int(shape1[contact_id]))
            if left is None or right is None or left[0] != right[0]:
                continue
            snapshot.append((left[0], left[1], right[1], float(distance)))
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
                collision_cfg = self._shape_config(
                    is_visible=(
                        asset.collision_representation == "sdf"
                        or asset.render_collision_proxy
                    ),
                )
                if asset.collision_representation == "coacd":
                    builder.add_shape_mesh(
                        body_id,
                        mesh=asset.mesh,
                        cfg=self._shape_config(
                            has_shape_collision=False,
                            is_visible=not asset.render_collision_proxy,
                        ),
                        label=f"world_{world_id}/{name}/visual",
                    )
                    object_shape_ids = tuple(
                        builder.add_shape_convex_hull(
                            body_id,
                            mesh=part,
                            cfg=collision_cfg,
                            label=f"world_{world_id}/{name}/coacd_{part_id:03d}",
                        )
                        for part_id, part in enumerate(asset.collision_meshes)
                    )
                else:
                    object_shape_ids = (
                        builder.add_shape_mesh(
                            body_id,
                            mesh=asset.collision_meshes[0],
                            cfg=collision_cfg,
                            label=f"world_{world_id}/{name}/sdf",
                        ),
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
        model.rigid_contact_max = self.solver_config.rigid_contact_max_per_world * len(
            hypotheses
        )
        sdf_shape_ids = [
            shape_id
            for world_shapes in shape_ids
            for name, object_shape_ids in world_shapes.items()
            if name != PLANE and self.assets[name].collision_representation == "sdf"
            for shape_id in object_shape_ids
        ]
        if sdf_shape_ids:
            resolutions = model._shape_voxel_resolution.numpy()
            for shape_id in sdf_shape_ids:
                resolutions[shape_id] = self.shape_config.contact_voxel_resolution
            model._shape_voxel_resolution = wp.array(
                resolutions, dtype=wp.vec3i, device=self.device
            )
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
            # use mujoco's contact; newton collision pipeline is not needed
            use_mujoco_contacts=True,
        )
        pipeline = newton.CollisionPipeline(
            model,
            rigid_contact_max=model.rigid_contact_max,
            max_triangle_pairs=(
                self.solver_config.collision_max_triangle_pairs_per_world
                * len(hypotheses)
            ),
        )
        contacts = pipeline.contacts()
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
            pipeline=pipeline,
            contacts=contacts,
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
        # batch.pipeline.collide(batch.state_in, batch.contacts)
        batch.state_in.clear_forces()
        batch.solver.step(
            batch.state_in,
            batch.state_out,
            batch.control,
            batch.contacts,
            self.solver_config.dt,
        )
        batch.state_in, batch.state_out = batch.state_out, batch.state_in

    def simulate(
        self,
        batch: _SimulationBatch,
        after_step: Callable[[], None] | None = None,
    ) -> None:
        for _ in range(self.solver_config.sim_substeps):
            self._device_step(batch)
            if after_step is not None:
                after_step()

    def capture_sim(
        self,
        batch: _SimulationBatch,
        after_step: Callable[[], None] | None = None,
    ) -> wp.Graph | None:
        if not self._cuda_graph_enabled:
            return None

        state_in = batch.state_in
        state_out = batch.state_out
        try:
            with wp.ScopedCapture(device=self.device) as capture:
                self.simulate(batch, after_step)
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
            raise RuntimeError(
                "CUDA Graph requires an even simulation.sim_substeps"
            )
        return capture.graph

    def _step(self, batch: _SimulationBatch) -> None:
        self._device_step(batch)
        self.sim_time += self.solver_config.dt

    def _render(self, batch: _SimulationBatch, step: int) -> None:
        if self.viewer is None or (step + 1) % self.solver_config.sim_substeps:
            return
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(batch.state_in)
        self.viewer.log_contacts(batch.contacts, batch.state_in)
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