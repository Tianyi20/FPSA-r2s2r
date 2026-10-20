#!/usr/bin/env python3
"""Newton Franka Panda pick-and-place demo using SolverKamino."""

import os
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.ik as ik


# -----------------------------------------------------------------------------
# Viewer and simulation settings
# -----------------------------------------------------------------------------

wp.config.log_level = wp.LOG_WARNING

fps = 60
frame_dt = 1.0 / fps
sim_substeps = 10
sim_dt = frame_dt / sim_substeps

viewer = newton.viewer.ViewerGL(width=1280, height=720, vsync=True)
viewer.show_loading_splash("Loading Franka Panda demo (Kamino)...")
for _ in range(3):
    viewer.begin_frame(0.0)
    viewer.end_frame()


# -----------------------------------------------------------------------------
# Build the Franka Panda, table, and cube
# -----------------------------------------------------------------------------

finger_closed = 0.0
finger_open = 0.04

franka_home_q = [
    0.0,
    0.02,
    0.0,
    -2.37,
    0.0,
    2.39,
    np.pi / 4,
    finger_open,
    finger_open,
]

builder = newton.ModelBuilder()
builder.default_shape_cfg.gap = 0.0
newton.solvers.SolverKamino.register_custom_attributes(builder)

table_height = 0.1
table_pos = wp.vec3(0.0, -0.5, 0.5 * table_height)
table_top_center = table_pos + wp.vec3(0.0, 0.0, 0.5 * table_height)

builder.add_shape_box(
    body=-1,
    hx=0.4,
    hy=0.4,
    hz=0.5 * table_height,
    xform=wp.transform(table_pos),
)

robot_base_pos = table_top_center + wp.vec3(-0.5, 0.0, 0.0)
panda_dir = Path(__file__).resolve().parent / "data/franka_panda"
os.environ["GZ_SIM_RESOURCE_PATH"] = str(panda_dir) + os.pathsep + os.environ.get(
    "GZ_SIM_RESOURCE_PATH", ""
)
urdf_path = panda_dir / "panda.urdf"

builder.add_urdf(
    str(urdf_path),
    xform=wp.transform(robot_base_pos, wp.quat_identity()),
    floating=False,
    collapse_fixed_joints=True,
    enable_self_collisions=False,
    parse_visuals_as_colliders=False,
    joint_damping_mode="passive",
)

# Seven arm joints and two finger joints.
builder.joint_q[:9] = franka_home_q
builder.joint_effort_limit[:9] = [87, 87, 87, 87, 12, 12, 12, 100, 100]
builder.joint_armature[:9] = [0.195] * 4 + [0.074] * 3 + [0.1] * 2
builder.joint_target_q[:9] = franka_home_q
builder.joint_target_ke[:9] = [900, 900, 700, 700, 400, 400, 400, 100, 100]
builder.joint_target_kd[:9] = [90, 90, 70, 70, 40, 40, 40, 10, 10]

cube_size = 0.05
cube_pos = table_top_center + wp.vec3(0.0, 0.15, 0.5 * cube_size)
cube_body = builder.add_body(xform=wp.transform(cube_pos, wp.quat_identity()))

cube_shape = newton.ModelBuilder.ShapeConfig(margin=1.0e-3, density=400.0)
builder.add_shape_box(
    body=cube_body,
    hx=0.5 * cube_size,
    hy=0.5 * cube_size,
    hz=0.5 * cube_size,
    cfg=cube_shape,
    color=(0.85, 0.2, 0.15),
    label="cube",
)

# Kamino requires Panda's zero-mass fixed links to be collapsed into link 7.
# Preserve panda_grasptarget as the TCP: 0.107 m to the hand + 0.105 m to the target.
ee_index = builder.body_label.index("panda/panda_link7")
ee_offset_position = wp.vec3(0.0, 0.0, 0.212)
ee_offset_rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), -0.25 * wp.pi)
model = builder.finalize()


# -----------------------------------------------------------------------------
# Physics objects and Kamino solver
# -----------------------------------------------------------------------------

state_0 = model.state()
state_1 = model.state()
control = model.control()
gravity_force = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)

collision_pipeline = newton.CollisionPipeline(model)
contacts = collision_pipeline.contacts()

solver_config = newton.solvers.SolverKamino.Config.from_model(
    model,
    dynamics_solver="padmm",
)
solver_config.padmm.max_iterations = 40
solver_config.padmm.primal_tolerance = 1.0e-4
solver_config.padmm.dual_tolerance = 1.0e-4
solver_config.padmm.compl_tolerance = 1.0e-4
solver = newton.solvers.SolverKamino(model, config=solver_config)

newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
wp.copy(control.joint_target_q, model.joint_q)


# -----------------------------------------------------------------------------
# Inverse kinematics
# -----------------------------------------------------------------------------

body_q = state_0.body_q.numpy()
ee_link_transform = wp.transform(*body_q[ee_index])
ee_tcp_transform = ee_link_transform * wp.transform(ee_offset_position, ee_offset_rotation)
home_pos = np.asarray(wp.transform_get_translation(ee_tcp_transform), dtype=np.float32)
cube_pos = body_q[cube_body, :3].astype(np.float32)
fixed_rot = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)

target_position = wp.array([home_pos], dtype=wp.vec3, device=model.device)
target_rotation = wp.array([fixed_rot[:4]], dtype=wp.vec4, device=model.device)

position_objective = ik.IKObjectivePosition(
    link_index=ee_index,
    link_offset=ee_offset_position,
    target_positions=target_position,
)

rotation_objective = ik.IKObjectiveRotation(
    link_index=ee_index,
    link_offset_rotation=ee_offset_rotation,
    target_rotations=target_rotation,
)

joint_limit_objective = ik.IKObjectiveJointLimit(
    joint_limit_lower=model.joint_limit_lower,
    joint_limit_upper=model.joint_limit_upper,
)

joint_q_ik = wp.clone(model.joint_q.reshape((1, -1)))
ik_solver = ik.IKSolver(
    model=model,
    n_problems=1,
    objectives=[position_objective, rotation_objective, joint_limit_objective],
    lambda_initial=0.1,
    jacobian_mode=ik.IKJacobianType.ANALYTIC,
)

joint_target = control.joint_target_q.reshape((1, -1))
gripper_target = wp.zeros((1, 2), dtype=wp.float32, device=model.device)


# -----------------------------------------------------------------------------
# Pick-and-place targets
# -----------------------------------------------------------------------------

approach_offset = np.array([0.0, 0.0, 3.0 * cube_size], dtype=np.float32)
lift_offset = np.array([0.0, 0.0, 4.0 * cube_size], dtype=np.float32)
table_top_np = np.asarray(table_top_center, dtype=np.float32)
drop_pos = table_top_np + np.array([0.0, -0.15, 0.5 * cube_size], dtype=np.float32)

sequence = [
    {"name": "approach", "pos": cube_pos + approach_offset, "grip": finger_open, "frames": 60},
    {"name": "descend", "pos": cube_pos, "grip": finger_open, "frames": 120},
    {"name": "close", "pos": cube_pos, "grip": (finger_open, finger_closed), "frames": 60},
    {"name": "lift", "pos": cube_pos + lift_offset, "grip": finger_closed, "frames": 60},
    {"name": "move", "pos": drop_pos + approach_offset, "grip": finger_closed, "frames": 60},
    {"name": "place", "pos": drop_pos, "grip": finger_closed, "frames": 60},
    {"name": "hold", "pos": drop_pos, "grip": finger_closed, "frames": 30},
    {"name": "open", "pos": drop_pos, "grip": (finger_closed, finger_open), "frames": 45},
    {"name": "retract", "pos": drop_pos + approach_offset, "grip": finger_open, "frames": 60},
]


# -----------------------------------------------------------------------------
# Native ViewerGL simulation loop
# -----------------------------------------------------------------------------

viewer.picking_enabled = False
viewer.set_model(model)
viewer.set_camera(wp.vec3(0.5, 0.0, 0.5), -15.0, -140.0)
viewer.hide_loading_splash()

sim_time = 0.0
phase_index = 0
phase_frame = 0
sequence_complete = False
phase_start_pos = home_pos.copy()

print("Solver: Kamino PADMM")
print(f"Phase: {sequence[phase_index]['name']}")

try:
    while viewer.is_running():
        frame_start = time.perf_counter()

        if viewer.should_step():
            phase = sequence[phase_index]
            frames = phase["frames"]
            alpha = (phase_frame + 1) / frames

            grip = phase["grip"]
            if isinstance(grip, tuple):
                grip_value = grip[0] + (grip[1] - grip[0]) * alpha
            else:
                grip_value = grip

            phase_target_pos = np.asarray(phase["pos"], dtype=np.float32)
            interpolated_pos = (1.0 - alpha) * phase_start_pos + alpha * phase_target_pos
            target_position.assign(interpolated_pos.reshape(1, 3))
            position_objective.set_target_positions(target_position)
            ik_solver.step(joint_q_ik, joint_q_ik, iterations=24)

            wp.copy(dest=joint_target[:, :7], src=joint_q_ik[:, :7])
            gripper_target.assign(np.array([[grip_value, grip_value]], dtype=np.float32))
            wp.copy(dest=joint_target[:, 7:9], src=gripper_target)

            for _ in range(sim_substeps):
                state_0.clear_forces()
                newton.eval_inverse_dynamics_passive(model, state_0, gravity_force=gravity_force)
                wp.copy(control.joint_f[:9], gravity_force[:9])
                collision_pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, sim_dt)
                state_0, state_1 = state_1, state_0

            sim_time += frame_dt

            if not sequence_complete:
                phase_frame += 1
                if phase_frame >= frames:
                    if phase_index + 1 < len(sequence):
                        body_q = state_0.body_q.numpy()
                        ee_link_transform = wp.transform(*body_q[ee_index])
                        ee_tcp_transform = ee_link_transform * wp.transform(
                            ee_offset_position, ee_offset_rotation
                        )
                        phase_start_pos = np.asarray(
                            wp.transform_get_translation(ee_tcp_transform), dtype=np.float32
                        )
                        phase_index += 1
                        phase_frame = 0
                        print(f"Phase: {sequence[phase_index]['name']}")
                    else:
                        sequence_complete = True
                        phase_frame = frames - 1
                        print("Pick-and-place complete; holding the final pose.")

        viewer.begin_frame(sim_time)
        viewer.log_state(state_0)
        viewer.log_contacts(contacts, state_0)
        viewer.end_frame()

        remaining = frame_dt - (time.perf_counter() - frame_start)
        if remaining > 0.0:
            time.sleep(remaining)
finally:
    viewer.close()
