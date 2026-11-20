"""Batched Newton/MuJoCo evaluation shared by QD and post-hoc validation."""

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
    WorldHypothesis,
    wp_transform,
)


CONTACT_CONFIRMATION_STEPS = 2
MAX_CONTACT_DISTANCE = 0.0


def confirmed_terminal_contacts(
    samples: np.ndarray,
    pair_count: int,
    sampled_steps: int,
) -> np.ndarray:
    """Require consecutive substep samples to reject one-frame contact jitter."""
    confirmation_steps = min(CONTACT_CONFIRMATION_STEPS, sampled_steps)
    contacts = samples[:, :, :pair_count] != 0
    run_lengths = np.zeros((len(samples), pair_count), dtype=np.int32)
    confirmed = np.zeros((len(samples), pair_count), dtype=bool)
    for step in range(samples.shape[1]):
        run_lengths = np.where(contacts[:, step], run_lengths + 1, 0)
        confirmed |= run_lengths >= confirmation_steps
    return confirmed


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
def accumulate_max_penetration(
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
def sample_terminal_contacts(
    contact_count: wp.array(dtype=wp.int32),
    contact_distances: wp.array(dtype=wp.float32),
    contact_world_ids: wp.array(dtype=wp.int32),
    contact_geoms: wp.array(dtype=wp.vec2i),
    geom_object_ids: wp.array2d(dtype=wp.int32),
    required_pair_ids: wp.array2d(dtype=wp.int32),
    forbidden_pair_ids: wp.array2d(dtype=wp.int32),
    terminal_step: wp.array(dtype=wp.int32),
    terminal_sample_steps: int,
    required_stride: int,
    forbidden_stride: int,
    required_samples: wp.array2d(dtype=wp.int32),
    forbidden_samples: wp.array2d(dtype=wp.int32),
):
    contact_id = wp.tid()
    step = terminal_step[0]
    if (
        contact_id < contact_count[0]
        and step >= 0
        and step < terminal_sample_steps
        and wp.isfinite(contact_distances[contact_id])
        and contact_distances[contact_id] <= MAX_CONTACT_DISTANCE
    ):
        world_id = contact_world_ids[contact_id]
        geoms = contact_geoms[contact_id]
        if (
            world_id >= 0
            and world_id < required_samples.shape[0]
            and geoms[0] >= 0
            and geoms[0] < geom_object_ids.shape[1]
            and geoms[1] >= 0
            and geoms[1] < geom_object_ids.shape[1]
        ):
            object_a = geom_object_ids[world_id, geoms[0]]
            object_b = geom_object_ids[world_id, geoms[1]]
            if object_a >= 0 and object_b >= 0 and object_a != object_b:
                required_id = required_pair_ids[object_a, object_b]
                if required_id >= 0:
                    wp.atomic_max(
                        required_samples,
                        world_id,
                        step * required_stride + required_id,
                        1,
                    )
                forbidden_id = forbidden_pair_ids[object_a, object_b]
                if forbidden_id >= 0:
                    wp.atomic_max(
                        forbidden_samples,
                        world_id,
                        step * forbidden_stride + forbidden_id,
                        1,
                    )


@wp.kernel(enable_backward=False)
def advance_terminal_contact_step(terminal_step: wp.array(dtype=wp.int32)):
    terminal_step[0] += 1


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
    terminal_required_contacts: np.ndarray
    forbidden_contact_detected: np.ndarray
    position_drifts: np.ndarray
    rotation_drifts_deg: np.ndarray
    drift_terms: np.ndarray
    settled_poses: tuple[dict[str, np.ndarray], ...]


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    quality: float
    motion_cost: float
    drift_cost: float
    max_penetration: float
    failure_reasons: tuple[str, ...]

    @classmethod
    def from_evaluation(
        cls,
        evaluation: BatchEvaluation,
        index: int,
        quality_threshold: float,
    ) -> "ValidationResult":
        quality = float(evaluation.qualities[index])
        passed = bool(np.isfinite(quality) and quality >= quality_threshold)
        return cls(
            passed=passed,
            quality=quality,
            motion_cost=float(evaluation.motion_costs[index]),
            drift_cost=float(evaluation.drift_costs[index]),
            max_penetration=float(evaluation.max_penetrations[index]),
            failure_reasons=() if passed else ("quality_below_threshold",),
        )

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "quality": self.quality,
            "motion_cost": self.motion_cost,
            "drift_cost": self.drift_cost,
            "max_penetration": self.max_penetration,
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
    """Evaluate batched hypotheses with the shared physical-quality objective."""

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
        required_contact_pairs: Sequence[tuple[str, str]] = (),
        forbidden_contact_pairs: Sequence[tuple[str, str]] = (),
        duration: float | None = None,
    ) -> BatchEvaluation:
        """Compute full-rollout quality with initial-window penetration checks."""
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
        required_pairs = self._validate_contact_pairs(
            required_contact_pairs, batch, kind="Required"
        )
        forbidden_pairs = self._validate_contact_pairs(
            forbidden_contact_pairs, batch, kind="Forbidden"
        )
        overlap = {frozenset(pair) for pair in required_pairs} & {
            frozenset(pair) for pair in forbidden_pairs
        }
        if overlap:
            raise ValueError("Contact pairs cannot be both required and forbidden")
        has_contact_constraints = bool(required_pairs or forbidden_pairs)
        if has_contact_constraints:
            (
                geom_object_ids,
                required_pair_ids,
                forbidden_pair_ids,
            ) = self._contact_ids(batch, required_pairs, forbidden_pairs)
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
                accumulate_max_penetration,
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

        rollout_duration = self.solver_config.duration if duration is None else duration
        if not np.isfinite(rollout_duration) or rollout_duration <= 0.0:
            raise ValueError("Evaluation duration must be finite and positive")
        steps = max(1, math.ceil(rollout_duration / self.solver_config.dt))
        if steps % self.solver_config.sim_substeps != 0:
            raise ValueError(
                "Evaluation steps must be divisible by simulation.sim_substeps"
            )
        frames = steps // self.solver_config.sim_substeps
        frame_duration = self.solver_config.sim_substeps * self.solver_config.dt
        penetration_frames = min(
            frames,
            max(
                1,
                math.ceil(
                    self.objective_config.initial_penetration_window
                    / frame_duration
                ),
            ),
        )
        terminal_contact_frames = min(
            frames,
            max(
                1,
                math.ceil(
                    self.objective_config.terminal_contact_window / frame_duration
                ),
            ),
        )
        first_terminal_frame = frames - terminal_contact_frames
        terminal_sample_steps = (
            terminal_contact_frames * self.solver_config.sim_substeps
        )
        required_stride = max(1, len(required_pairs))
        forbidden_stride = max(1, len(forbidden_pairs))
        required_samples_wp = (
            wp.zeros(
                (world_count, terminal_sample_steps * required_stride),
                dtype=wp.int32,
                device=self.device,
            )
            if has_contact_constraints
            else None
        )
        forbidden_samples_wp = (
            wp.zeros(
                (world_count, terminal_sample_steps * forbidden_stride),
                dtype=wp.int32,
                device=self.device,
            )
            if has_contact_constraints
            else None
        )
        terminal_step_wp = (
            wp.zeros(1, dtype=wp.int32, device=self.device)
            if has_contact_constraints
            else None
        )
        geom_object_ids_wp = (
            wp.array(geom_object_ids, dtype=wp.int32, device=self.device)
            if has_contact_constraints
            else None
        )
        required_pair_ids_wp = (
            wp.array(required_pair_ids, dtype=wp.int32, device=self.device)
            if has_contact_constraints
            else None
        )
        forbidden_pair_ids_wp = (
            wp.array(forbidden_pair_ids, dtype=wp.int32, device=self.device)
            if has_contact_constraints
            else None
        )
        rollout_start = time.perf_counter()

        initial_positions = np.empty((world_count, object_count, 3), dtype=np.float32)
        initial_rotations = np.empty((world_count, object_count, 4), dtype=np.float32)
        for world_id, hypothesis in enumerate(hypotheses):
            for object_id, name in enumerate(objective_names):
                pose = hypothesis.poses[name]
                initial_positions[world_id, object_id] = pose[:3, 3]
                initial_rotations[world_id, object_id] = Rotation.from_matrix(
                    pose[:3, :3]
                ).as_quat()

        def accumulate_terminal_contacts() -> None:
            if not has_contact_constraints:
                return
            assert required_samples_wp is not None
            assert forbidden_samples_wp is not None
            assert terminal_step_wp is not None
            assert geom_object_ids_wp is not None
            assert required_pair_ids_wp is not None
            assert forbidden_pair_ids_wp is not None
            wp.launch(
                sample_terminal_contacts,
                dim=contact_data.naconmax,
                inputs=[
                    contact_data.nacon,
                    contact_data.contact.dist,
                    contact_data.contact.worldid,
                    contact_data.contact.geom,
                    geom_object_ids_wp,
                    required_pair_ids_wp,
                    forbidden_pair_ids_wp,
                    terminal_step_wp,
                    terminal_sample_steps,
                    required_stride,
                    forbidden_stride,
                    required_samples_wp,
                    forbidden_samples_wp,
                ],
                device=self.device,
            )
            wp.launch(
                advance_terminal_contact_step,
                dim=1,
                inputs=[terminal_step_wp],
                device=self.device,
            )

        def accumulate_rollout() -> None:
            accumulate_motion()

        def accumulate_initial_penetration() -> None:
            accumulate_motion()
            accumulate_penetration()

        def accumulate_terminal() -> None:
            accumulate_motion()
            accumulate_terminal_contacts()

        def accumulate_initial_penetration_terminal() -> None:
            accumulate_motion()
            accumulate_penetration()
            accumulate_terminal_contacts()

        rollout_graph = self.capture_sim(batch, accumulate_rollout)
        initial_penetration_graph = self.capture_sim(
            batch, accumulate_initial_penetration
        )
        terminal_graph = (
            self.capture_sim(batch, accumulate_terminal)
            if has_contact_constraints
            else None
        )
        initial_penetration_terminal_graph = (
            self.capture_sim(batch, accumulate_initial_penetration_terminal)
            if has_contact_constraints and first_terminal_frame < penetration_frames
            else None
        )
        if has_contact_constraints:
            assert required_samples_wp is not None
            assert forbidden_samples_wp is not None
            assert terminal_step_wp is not None
            required_samples_wp.zero_()
            forbidden_samples_wp.zero_()
            terminal_step_wp.zero_()
        completed_steps = 0
        for frame in range(frames):
            checking_penetration = frame < penetration_frames
            checking_contacts = (
                has_contact_constraints and frame >= first_terminal_frame
            )
            if checking_penetration and checking_contacts:
                graph = initial_penetration_terminal_graph
                callback = accumulate_initial_penetration_terminal
            elif checking_penetration:
                graph = initial_penetration_graph
                callback = accumulate_initial_penetration
            elif checking_contacts:
                graph = terminal_graph
                callback = accumulate_terminal
            else:
                graph = rollout_graph
                callback = accumulate_rollout
            if graph is None:
                self.simulate(batch, callback)
            else:
                wp.capture_launch(graph)
            completed_steps += self.solver_config.sim_substeps
            self.sim_time += frame_duration
            self._render(batch, completed_steps - 1)

        simulated_duration = steps * self.solver_config.dt
        penetration_duration = penetration_frames * frame_duration
        terminal_contact_duration = terminal_contact_frames * frame_duration
        wp.synchronize_device(self.device)
        rollout_elapsed = time.perf_counter() - rollout_start
        print(
            f"\n[physics_rollout] worlds={world_count}, "
            f"sim_time={simulated_duration:.2f}s, wall_time={rollout_elapsed:.2f}s, "
            f"motion_window={simulated_duration:.3f}s, "
            f"penetration_window={penetration_duration:.3f}s, "
            f"contact_window={terminal_contact_duration:.3f}s, "
            f"RT factor: {world_count * simulated_duration / rollout_elapsed:.2f}",
            flush=True,
        )
        linear_terms = linear_integrals.numpy().astype(np.float64) / simulated_duration
        angular_terms = (
            angular_integrals.numpy().astype(np.float64) / simulated_duration
        )
        motion_costs = np.mean(
            linear_terms + self.objective_config.rotation_weight * angular_terms,
            axis=1,
        )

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
        drift_costs = drift_costs_wp.numpy().astype(np.float64) / object_count
        max_penetrations = max_penetrations_wp.numpy().astype(np.float64)
        if has_contact_constraints:
            assert required_samples_wp is not None
            assert forbidden_samples_wp is not None
            required_samples = required_samples_wp.numpy().reshape(
                world_count, terminal_sample_steps, required_stride
            )[:, :, : len(required_pairs)]
            forbidden_samples = forbidden_samples_wp.numpy().reshape(
                world_count, terminal_sample_steps, forbidden_stride
            )[:, :, : len(forbidden_pairs)]
            terminal_required_contacts = confirmed_terminal_contacts(
                required_samples, len(required_pairs), terminal_sample_steps
            )
            terminal_forbidden_contacts = confirmed_terminal_contacts(
                forbidden_samples, len(forbidden_pairs), terminal_sample_steps
            )
            forbidden_contact_detected = np.any(terminal_forbidden_contacts, axis=1)
        else:
            terminal_required_contacts = np.empty((world_count, 0), dtype=bool)
            forbidden_contact_detected = np.zeros(world_count, dtype=bool)
        total_costs = motion_costs + self.objective_config.drift_weight * drift_costs
        qualities = 1.0 / (1.0 + total_costs)
        qualities = np.where(np.isfinite(qualities), qualities, 0.0)
        penetration_feasible = np.isfinite(max_penetrations) & (
            max_penetrations <= self.objective_config.max_penetration
        )
        required_contact_feasible = np.all(terminal_required_contacts, axis=1)
        feasible = (
            penetration_feasible
            & required_contact_feasible
            & ~forbidden_contact_detected
        )
        raw_qualities = qualities.copy()
        penetration_raw_best = (
            float(np.max(raw_qualities[penetration_feasible]))
            if np.any(penetration_feasible)
            else 0.0
        )
        contacts_raw_best = (
            float(np.max(raw_qualities[required_contact_feasible]))
            if np.any(required_contact_feasible)
            else 0.0
        )
        feasible_raw_best = (
            float(np.max(raw_qualities[feasible])) if np.any(feasible) else 0.0
        )
        print(
            "[objective_feasibility] "
            f"penetration={np.count_nonzero(penetration_feasible)}/{world_count}, "
            f"required_contacts={np.count_nonzero(required_contact_feasible)}/{world_count}, "
            f"forbidden_clear={np.count_nonzero(~forbidden_contact_detected)}/{world_count}, "
            f"combined={np.count_nonzero(feasible)}/{world_count}, "
            f"raw_best={np.max(raw_qualities):.6f}, "
            f"penetration_raw_best={penetration_raw_best:.6f}, "
            f"contacts_raw_best={contacts_raw_best:.6f}, "
            f"feasible_raw_best={feasible_raw_best:.6f}",
            flush=True,
        )
        qualities = np.where(feasible, qualities, 0.0)
        motion_costs = np.where(np.isfinite(motion_costs), motion_costs, np.inf)
        drift_costs = np.where(np.isfinite(drift_costs), drift_costs, np.inf)
        evaluation = BatchEvaluation(
            qualities=qualities,
            motion_costs=motion_costs,
            drift_costs=drift_costs,
            max_penetrations=max_penetrations,
            linear_terms=linear_terms,
            angular_terms=angular_terms,
            terminal_required_contacts=terminal_required_contacts,
            forbidden_contact_detected=forbidden_contact_detected,
            position_drifts=position_drifts_wp.numpy().astype(np.float64),
            rotation_drifts_deg=np.rad2deg(
                rotation_drifts_wp.numpy().astype(np.float64)
            ),
            drift_terms=drift_terms_wp.numpy().astype(np.float64),
            settled_poses=self._extract_poses(batch, names),
        )
        rollout_graph = None
        initial_penetration_graph = None
        terminal_graph = None
        initial_penetration_terminal_graph = None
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

    @staticmethod
    def _validate_contact_pairs(
        pairs: Sequence[tuple[str, str]],
        batch: _SimulationBatch,
        *,
        kind: str,
    ) -> tuple[tuple[str, str], ...]:
        collision_objects = set(batch.shape_ids[0])
        validated = []
        seen = set()
        for pair in pairs:
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(
                    f"{kind} contact pair must contain two distinct objects: {pair}"
                )
            missing = set(pair) - collision_objects
            if missing:
                raise ValueError(
                    f"{kind} contact objects are not simulated: {sorted(missing)}"
                )
            key = frozenset(pair)
            if key not in seen:
                validated.append(tuple(pair))
                seen.add(key)
        return tuple(validated)

    @staticmethod
    def _contact_ids(
        batch: _SimulationBatch,
        required_pairs: tuple[tuple[str, str], ...],
        forbidden_pairs: tuple[tuple[str, str], ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        geom_to_shape = batch.solver.mjc_geom_to_newton_shape
        if geom_to_shape is None:
            raise RuntimeError("MuJoCo Warp geometry mapping is unavailable")
        mapping = geom_to_shape.numpy()
        object_names = tuple(batch.shape_ids[0])
        object_ids = {name: index for index, name in enumerate(object_names)}
        largest_shape_id = max(
            shape_id
            for world_shapes in batch.shape_ids
            for shape_ids in world_shapes.values()
            for shape_id in shape_ids
        )
        shape_object_ids = np.full(largest_shape_id + 1, -1, dtype=np.int32)
        for world_shapes in batch.shape_ids:
            for name, shape_ids in world_shapes.items():
                shape_object_ids[np.asarray(shape_ids, dtype=np.int64)] = object_ids[
                    name
                ]
        geom_object_ids = np.full(mapping.shape, -1, dtype=np.int32)
        collision_geoms = (mapping >= 0) & (mapping < len(shape_object_ids))
        geom_object_ids[collision_geoms] = shape_object_ids[mapping[collision_geoms]]

        lookup_shape = (len(object_names), len(object_names))
        required_pair_ids = np.full(lookup_shape, -1, dtype=np.int32)
        forbidden_pair_ids = np.full(lookup_shape, -1, dtype=np.int32)
        for pair_id, (first, second) in enumerate(required_pairs):
            first_id, second_id = object_ids[first], object_ids[second]
            required_pair_ids[first_id, second_id] = pair_id
            required_pair_ids[second_id, first_id] = pair_id
        for pair_id, (first, second) in enumerate(forbidden_pairs):
            first_id, second_id = object_ids[first], object_ids[second]
            forbidden_pair_ids[first_id, second_id] = pair_id
            forbidden_pair_ids[second_id, first_id] = pair_id
        return geom_object_ids, required_pair_ids, forbidden_pair_ids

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
                canonical_com = asset.com
                sampled_com = canonical_com + hypothesis.com_offsets[name]
                canonical_inertia = asset.inertia * self.shape_config.density
                body_id = builder.add_body(
                    xform=wp_transform(hypothesis.poses[name]),
                    mass=asset.mass * self.shape_config.density,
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
        if self.solver_config.dof_damping:
            damping = solver.mjw_model.dof_damping.numpy()
            damping.fill(self.solver_config.dof_damping)
            solver.mjw_model.dof_damping.assign(damping)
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
            ke=self.shape_config.ke,
            kd=self.shape_config.kd,
            kf=self.shape_config.kf,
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
        *,
        steps: int | None = None,
    ) -> None:
        step_count = self.solver_config.sim_substeps if steps is None else int(steps)
        if step_count < 1:
            raise ValueError("Simulation step count must be positive")
        for _ in range(step_count):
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
