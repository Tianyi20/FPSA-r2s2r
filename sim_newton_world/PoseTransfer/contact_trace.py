"""Diagnostic MuJoCo contact tracing on top of the PhysicsDR evaluator.

The tracer deliberately consumes MuJoCo Warp's native contact buffer.  It does
not infer contacts from distances between visual meshes.  Surface projection is
performed later, after a physical contact has already been observed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import warp as wp

from sim_newton_world.PhysicsDR.core import WorldHypothesis
from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator


@dataclass(frozen=True)
class NativeContactSample:
    """One native contact observation at one physics substep."""

    input_index: int
    step: int
    time: float
    object_a: str
    object_b: str
    position: np.ndarray
    normal_a_to_b: np.ndarray
    distance: float
    normal_force: float | None
    normal_impulse: float | None

    def oriented(self, child: str, parent: str) -> "NativeContactSample":
        if (self.object_a, self.object_b) == (child, parent):
            return self
        if (self.object_a, self.object_b) != (parent, child):
            raise ValueError(
                f"Contact {self.object_a!r}<->{self.object_b!r} does not match "
                f"{child!r}<->{parent!r}"
            )
        return NativeContactSample(
            input_index=self.input_index,
            step=self.step,
            time=self.time,
            object_a=child,
            object_b=parent,
            position=self.position.copy(),
            normal_a_to_b=-self.normal_a_to_b,
            distance=self.distance,
            normal_force=self.normal_force,
            normal_impulse=self.normal_impulse,
        )

    def to_dict(self) -> dict:
        return {
            "input_index": self.input_index,
            "step": self.step,
            "time": self.time,
            "object_a": self.object_a,
            "object_b": self.object_b,
            "position": self.position.tolist(),
            "normal_a_to_b": self.normal_a_to_b.tolist(),
            "distance": self.distance,
            "normal_force": self.normal_force,
            "normal_impulse": self.normal_impulse,
        }


@dataclass(frozen=True)
class ContactRolloutTrace:
    samples: tuple[NativeContactSample, ...]
    final_poses: tuple[dict[str, np.ndarray], ...]
    sampled_steps: int
    total_steps: int
    dt: float
    stable_window: float
    max_penetrations: np.ndarray

    def samples_for(self, input_index: int) -> tuple[NativeContactSample, ...]:
        return tuple(
            sample for sample in self.samples if sample.input_index == input_index
        )


def _geom_object_names(batch) -> np.ndarray:
    """Map each world-local MuJoCo geom id to a logical object name."""
    geom_to_shape_wp = batch.solver.mjc_geom_to_newton_shape
    if geom_to_shape_wp is None:
        raise RuntimeError("MuJoCo Warp geometry mapping is unavailable")
    geom_to_shape = geom_to_shape_wp.numpy()
    if geom_to_shape.ndim != 2:
        raise RuntimeError(
            "Expected a per-world MuJoCo geometry mapping, got shape "
            f"{geom_to_shape.shape}"
        )

    output = np.empty(geom_to_shape.shape, dtype=object)
    output.fill(None)
    for world_id, world_shapes in enumerate(batch.shape_ids):
        shape_to_name = {
            int(shape_id): name
            for name, shape_ids in world_shapes.items()
            for shape_id in shape_ids
        }
        for geom_id, shape_id in enumerate(geom_to_shape[world_id]):
            output[world_id, geom_id] = shape_to_name.get(int(shape_id))
    return output


def trace_contacts(
    evaluator: NewtonBatchEvaluator,
    hypotheses: Sequence[WorldHypothesis],
    simulated_objects: Sequence[str],
    *,
    duration: float,
    stable_window: float,
    contact_pairs: Sequence[tuple[str, str]] = (),
    kinematic_objects: Sequence[str] = (),
) -> ContactRolloutTrace:
    """Roll out hypotheses and record native contacts in the stable window.

    ``contact_pairs`` is an optional undirected allow-list.  Forces are read
    from the first elliptic-cone constraint row, which is MuJoCo's normal
    contact force for the solver configuration used by PhysicsDR.
    """
    if not hypotheses:
        raise ValueError("Cannot trace an empty hypothesis batch")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be finite and positive")
    if not np.isfinite(stable_window) or stable_window <= 0.0:
        raise ValueError("stable_window must be finite and positive")
    if stable_window > duration:
        raise ValueError("stable_window cannot exceed duration")

    names = tuple(simulated_objects)
    prepared = evaluator.prepare_batch(
        hypotheses, names, kinematic_objects=kinematic_objects
    )
    batch = prepared.batch
    contact_data = batch.solver.mjw_data
    if contact_data is None:
        raise RuntimeError("MuJoCo Warp contact data is unavailable")
    geom_names = _geom_object_names(batch)
    allowed_pairs = {frozenset(pair) for pair in contact_pairs}
    if any(len(pair) != 2 for pair in allowed_pairs):
        raise ValueError("Every contact pair must contain two distinct objects")

    dt = evaluator.solver_config.dt
    total_steps = max(1, math.ceil(duration / dt))
    stable_steps = min(total_steps, max(1, math.ceil(stable_window / dt)))
    first_sample_step = total_steps - stable_steps
    samples: list[NativeContactSample] = []
    max_penetrations = np.zeros(len(hypotheses), dtype=np.float64)

    for step in range(total_steps):
        evaluator.simulate(batch, steps=1)
        evaluator.sim_time += dt
        if step < first_sample_step:
            continue

        wp.synchronize_device(evaluator.device)
        contact_count = min(int(contact_data.nacon.numpy()[0]), contact_data.naconmax)
        if contact_count <= 0:
            continue
        world_ids = contact_data.contact.worldid.numpy()[:contact_count]
        geom_ids = contact_data.contact.geom.numpy()[:contact_count]
        distances = contact_data.contact.dist.numpy()[:contact_count]
        positions = contact_data.contact.pos.numpy()[:contact_count]
        frames = contact_data.contact.frame.numpy()[:contact_count]
        efc_addresses = contact_data.contact.efc_address.numpy()[:contact_count, 0]
        efc_forces = contact_data.efc.force.numpy()

        for contact_id in range(contact_count):
            distance = float(distances[contact_id])
            if not np.isfinite(distance) or distance > 0.0:
                continue
            slot = int(world_ids[contact_id])
            if slot < 0 or slot >= len(prepared.hypotheses):
                continue
            geom_a, geom_b = map(int, geom_ids[contact_id])
            if min(geom_a, geom_b) < 0 or max(geom_a, geom_b) >= geom_names.shape[1]:
                continue
            object_a = geom_names[slot, geom_a]
            object_b = geom_names[slot, geom_b]
            if object_a is None or object_b is None or object_a == object_b:
                continue
            pair_key = frozenset((str(object_a), str(object_b)))
            if allowed_pairs and pair_key not in allowed_pairs:
                continue

            input_index = int(prepared.slot_to_input[slot])
            max_penetrations[input_index] = max(
                max_penetrations[input_index], max(0.0, -distance)
            )
            normal = np.asarray(frames[contact_id][0], dtype=np.float64)
            normal_norm = float(np.linalg.norm(normal))
            if not np.isfinite(normal_norm) or normal_norm <= 0.0:
                continue
            normal /= normal_norm
            address = int(efc_addresses[contact_id])
            normal_force = None
            if 0 <= address < efc_forces.shape[1]:
                force_value = float(efc_forces[slot, address])
                if np.isfinite(force_value):
                    normal_force = max(0.0, force_value)
            samples.append(
                NativeContactSample(
                    input_index=input_index,
                    step=step - first_sample_step,
                    time=(step + 1) * dt,
                    object_a=str(object_a),
                    object_b=str(object_b),
                    position=np.asarray(positions[contact_id], dtype=np.float64).copy(),
                    normal_a_to_b=normal.copy(),
                    distance=distance,
                    normal_force=normal_force,
                    normal_impulse=(
                        None if normal_force is None else normal_force * dt
                    ),
                )
            )

    slot_final_poses = evaluator._extract_poses(batch, names)
    final_poses: list[dict[str, np.ndarray] | None] = [None] * len(hypotheses)
    for slot, input_index in enumerate(prepared.slot_to_input):
        final_poses[int(input_index)] = slot_final_poses[slot]
    if any(value is None for value in final_poses):
        raise RuntimeError("Failed to restore traced poses to input order")
    return ContactRolloutTrace(
        samples=tuple(samples),
        final_poses=tuple(value for value in final_poses if value is not None),
        sampled_steps=stable_steps,
        total_steps=total_steps,
        dt=dt,
        stable_window=stable_steps * dt,
        max_penetrations=max_penetrations,
    )
