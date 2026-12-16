"""Newton/MuJoCo reproduction of :mod:`sim_world.Sim_Assembly`.

The parent tool and child fixture collide through Newton sparse mesh SDFs.  The
scripted expert keeps the original nine states and their original durations.
For data collection, the parent can be randomized in-hand and rigidly tracked
from the gripper after the nominal physical grasp completes.
"""

from __future__ import annotations

import enum
import math
import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import newton

from .Base_Simulation import (
    PANDA_ARM_DOF_COUNT,
    PANDA_GRIPPER_DOF_COUNT,
    PANDA_OPEN_POSITION,
    BaseSimulation,
)
from .VisualDR import DistractorDR, FPSAObjectDR, PoseDR
from .src.mesh_utils import (
    load_grasp_pose,
    load_newton_mesh,
    load_newton_mesh_with_sdf,
    matrix_to_transform,
)


class AssemblyTask(enum.IntEnum):
    HOME = 0
    MOVE_PREGRASP = 1
    OPEN_GRIPPER = 2
    MOVE_GRASP = 3
    CLOSE_GRIPPER = 4
    LIFT_PARENT = 5
    MOVE_PREASSEMBLY = 6
    ASSEMBLE = 7
    HOLD_ASSEMBLED = 8


TASK_NAMES = tuple(task.name.lower() for task in AssemblyTask)
TASK_DURATIONS = (0.00, 4.0, 0.25, 2.0, 0.75, 2.0, 4.0, 3.0, 0.5)

ASSEMBLY_JOINT_POSITIONS = (
    -0.09762531509002051,
    -0.11921289903971187,
    -0.0004173343487966217,
    -2.1853378428408976,
    -0.0002942036915626864,
    2.064449508160775,
    0.687251996585265,
    PANDA_OPEN_POSITION,
    PANDA_OPEN_POSITION,
)

ASSEMBLY_BACKGROUND_ALBEDO = (1.0, 1.0, 1.0)


@wp.kernel(enable_backward=False)
def enforce_parent_attachment_kernel(
    attachment_enabled: wp.array[wp.int32],
    ee_to_parent: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    parent_joint_q_starts: wp.array[wp.int32],
    parent_joint_qd_starts: wp.array[wp.int32],
    parent_body_index: int,
    ee_index: int,
    ee_local_transform: wp.transform,
    num_bodies_per_world: int,
):
    """Keep an attached parent at its sampled pose in the EE frame."""
    tid = wp.tid()
    if attachment_enabled[tid] == 0:
        return

    body_start = tid * num_bodies_per_world
    ee_body_id = body_start + ee_index
    parent_body_id = body_start + parent_body_index
    ee_tf = body_q[ee_body_id] * ee_local_transform
    parent_tf = ee_tf * ee_to_parent[tid]
    parent_pos = wp.transform_get_translation(parent_tf)
    parent_rot = wp.transform_get_rotation(parent_tf)
    body_q[parent_body_id] = parent_tf
    body_qd[parent_body_id] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    q_start = parent_joint_q_starts[tid]
    joint_q[q_start + 0] = parent_pos[0]
    joint_q[q_start + 1] = parent_pos[1]
    joint_q[q_start + 2] = parent_pos[2]
    joint_q[q_start + 3] = parent_rot[0]
    joint_q[q_start + 4] = parent_rot[1]
    joint_q[q_start + 5] = parent_rot[2]
    joint_q[q_start + 6] = parent_rot[3]
    qd_start = parent_joint_qd_starts[tid]
    for i in range(6):
        joint_qd[qd_start + i] = 0.0


@wp.kernel(enable_backward=False)
def filter_attached_parent_gripper_contacts_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    gripper_body_mask: wp.array[wp.int32],
    attachment_enabled: wp.array[wp.int32],
    parent_body_index: int,
    num_bodies_per_world: int,
):
    """Suppress only parent/gripper contacts after rigid attachment."""
    contact_id = wp.tid()
    if contact_id >= rigid_contact_count[0]:
        return

    shape0 = rigid_contact_shape0[contact_id]
    shape1 = rigid_contact_shape1[contact_id]
    if shape0 < 0 or shape1 < 0:
        return
    body0 = shape_body[shape0]
    body1 = shape_body[shape1]
    if body0 < 0 or body1 < 0:
        return

    local0 = body0 % num_bodies_per_world
    local1 = body1 % num_bodies_per_world
    world_id = -1
    gripper_body = -1
    if local0 == parent_body_index:
        world_id = body0 / num_bodies_per_world
        gripper_body = local1
    elif local1 == parent_body_index:
        world_id = body1 / num_bodies_per_world
        gripper_body = local0

    if (
        world_id >= 0
        and attachment_enabled[world_id] != 0
        and gripper_body_mask[gripper_body] != 0
    ):
        # Newton/MuJoCo ignores negative shape ids. Collision detection rewrites
        # the contact buffers on the next substep.
        rigid_contact_shape0[contact_id] = -shape0 - 2
        rigid_contact_shape1[contact_id] = -shape1 - 2


@wp.kernel(enable_backward=False)
def set_assembly_target_pose_kernel(
    task_schedule: wp.array[wp.int32],
    task_time_soft_limits: wp.array[wp.float32],
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_dt: float,
    task_init_body_q: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    parent_body_index: int,
    child_body_index: int,
    grasp_local_positions: wp.array[wp.vec3],
    grasp_rotations: wp.array[wp.vec4],
    child_to_parent_target: wp.transform,
    assembly_axis_local: wp.vec3,
    assembly_symmetry_order: int,
    assembly_symmetry_angle_step: float,
    safe_approach: float,
    lift_distance: float,
    safe_assembly_approach: float,
    home_positions: wp.array[wp.vec3],
    home_rotations: wp.array[wp.vec4],
    ee_index: int,
    ee_local_transform: wp.transform,
    num_bodies_per_world: int,
    attachment_enabled: wp.array[wp.int32],
    attached_gripper_width: wp.array[wp.float32],
    ee_pos_target: wp.array[wp.vec3],
    ee_pos_target_interpolated: wp.array[wp.vec3],
    ee_rot_target: wp.array[wp.vec4],
    ee_rot_target_interpolated: wp.array[wp.vec4],
    gripper_target: wp.array2d[wp.float32],
    assembly_symmetry_index: wp.array[wp.int32],
):
    tid = wp.tid()
    idx = task_idx[tid]
    task = task_schedule[idx]
    duration = task_time_soft_limits[idx]
    task_time_elapsed[tid] += task_dt
    t = wp.min(1.0, task_time_elapsed[tid] / duration)

    body_start = tid * num_bodies_per_world
    ee_body_id = body_start + ee_index
    parent_body_id = body_start + parent_body_index
    child_body_id = body_start + child_body_index
    ee_prev = task_init_body_q[ee_body_id] * ee_local_transform
    ee_current = body_q[ee_body_id] * ee_local_transform
    ee_pos_prev = wp.transform_get_translation(ee_prev)
    ee_rot_prev = wp.transform_get_rotation(ee_prev)
    parent_tf = body_q[parent_body_id]
    grasp_pos = wp.transform_point(parent_tf, grasp_local_positions[tid])
    grasp_rot_vec = grasp_rotations[tid]
    grasp_rot = wp.quaternion(grasp_rot_vec[:3], grasp_rot_vec[3])

    home_pos = home_positions[tid]
    home_rot_vec = home_rotations[tid]
    target_pos = home_pos
    target_rot = wp.quaternion(home_rot_vec[:3], home_rot_vec[3])
    interpolated_pos = ee_pos_prev * (1.0 - t) + target_pos * t
    interpolated_rot = wp.quat_slerp(ee_rot_prev, target_rot, t)
    opening = PANDA_OPEN_POSITION

    if task == AssemblyTask.HOME.value:
        target_pos = home_pos
        target_rot = wp.quaternion(home_rot_vec[:3], home_rot_vec[3])
        interpolated_pos = ee_pos_prev * (1.0 - t) + target_pos * t
        interpolated_rot = wp.quat_slerp(ee_rot_prev, target_rot, t)
    elif task == AssemblyTask.MOVE_PREGRASP.value:
        target_pos = grasp_pos + wp.vec3(0.0, 0.0, safe_approach)
        target_rot = grasp_rot
        interpolated_pos = ee_pos_prev * (1.0 - t) + target_pos * t
        interpolated_rot = wp.quat_slerp(ee_rot_prev, target_rot, t)
    elif task == AssemblyTask.OPEN_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
        interpolated_pos = target_pos
        interpolated_rot = target_rot
    elif task == AssemblyTask.MOVE_GRASP.value:
        target_pos = grasp_pos
        target_rot = grasp_rot
        interpolated_pos = ee_pos_prev * (1.0 - t) + target_pos * t
        interpolated_rot = wp.quat_slerp(ee_rot_prev, target_rot, t)
    elif task == AssemblyTask.CLOSE_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
        interpolated_pos = target_pos
        interpolated_rot = target_rot
        opening = 0.0
    elif task == AssemblyTask.LIFT_PARENT.value:
        target_pos = ee_pos_prev + wp.vec3(0.0, 0.0, lift_distance)
        target_rot = ee_rot_prev
        interpolated_pos = ee_pos_prev * (1.0 - t) + target_pos * t
        interpolated_rot = wp.quat_slerp(ee_rot_prev, target_rot, t)
        opening = 0.0
    elif (
        task == AssemblyTask.MOVE_PREASSEMBLY.value
        or task == AssemblyTask.ASSEMBLE.value
    ):
        parent_prev = task_init_body_q[parent_body_id]
        parent_prev_pos = wp.transform_get_translation(parent_prev)
        parent_prev_rot = wp.transform_get_rotation(parent_prev)
        child_tf = body_q[child_body_id]
        base_parent = child_tf * child_to_parent_target
        final_parent_pos = wp.transform_get_translation(base_parent)
        base_parent_rot = wp.transform_get_rotation(base_parent)

        # A square has four equivalent rotations about its insertion axis.
        # Select the equivalent target requiring the least rotation from the
        # post-grasp parent orientation, then keep that branch for both motion
        # stages so the target cannot jump by 90 degrees mid-trajectory.
        symmetry_index = assembly_symmetry_index[tid]
        if symmetry_index < 0:
            best_score = -1.0
            best_index = 0
            for k in range(8):
                if k < assembly_symmetry_order:
                    candidate = base_parent_rot * wp.quat_from_axis_angle(
                        assembly_axis_local,
                        assembly_symmetry_angle_step * float(k),
                    )
                    score = wp.abs(
                        candidate[0] * parent_prev_rot[0]
                        + candidate[1] * parent_prev_rot[1]
                        + candidate[2] * parent_prev_rot[2]
                        + candidate[3] * parent_prev_rot[3]
                    )
                    if score > best_score:
                        best_score = score
                        best_index = k
            symmetry_index = best_index
            assembly_symmetry_index[tid] = best_index
        final_parent_rot = base_parent_rot * wp.quat_from_axis_angle(
            assembly_axis_local,
            assembly_symmetry_angle_step * float(symmetry_index),
        )
        final_parent = wp.transform(final_parent_pos, final_parent_rot)
        if task == AssemblyTask.MOVE_PREASSEMBLY.value:
            approach_axis = wp.quat_rotate(
                wp.transform_get_rotation(child_tf), assembly_axis_local
            )
            final_parent_pos = final_parent_pos + safe_assembly_approach * approach_axis
            final_parent = wp.transform(final_parent_pos, final_parent_rot)

        desired_parent = wp.transform(
            parent_prev_pos * (1.0 - t) + final_parent_pos * t,
            wp.quat_slerp(parent_prev_rot, final_parent_rot, t),
        )
        # Re-measure parent->EE every frame. Before attachment this compensates
        # ordinary physical slip; afterwards the enforced transform is exact.
        live_parent_to_ee = wp.transform_inverse(parent_tf) * ee_current
        final_ee = final_parent * live_parent_to_ee
        desired_ee = desired_parent * live_parent_to_ee
        target_pos = wp.transform_get_translation(final_ee)
        target_rot = wp.transform_get_rotation(final_ee)
        interpolated_pos = wp.transform_get_translation(desired_ee)
        interpolated_rot = wp.transform_get_rotation(desired_ee)
        opening = 0.0
    elif task == AssemblyTask.HOLD_ASSEMBLED.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
        interpolated_pos = target_pos
        interpolated_rot = target_rot
        opening = 0.0

    ee_pos_target[tid] = target_pos
    ee_rot_target[tid] = target_rot[:4]
    ee_pos_target_interpolated[tid] = interpolated_pos
    ee_rot_target_interpolated[tid] = interpolated_rot[:4]
    if attachment_enabled[tid] != 0:
        opening = attached_gripper_width[tid]
    gripper_target[tid, 0] = opening
    gripper_target[tid, 1] = opening


@wp.kernel(enable_backward=False)
def advance_assembly_task_kernel(
    task_time_soft_limits: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    parent_joint_q_starts: wp.array[wp.int32],
    parent_joint_qd_starts: wp.array[wp.int32],
    coords_per_world: int,
    num_bodies_per_world: int,
    fix_parent_to_gripper: int,
    parent_body_index: int,
    ee_index: int,
    ee_local_transform: wp.transform,
    object_in_hand_delta_positions: wp.array[wp.vec3],
    object_in_hand_delta_rotations: wp.array[wp.vec4],
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_init_body_q: wp.array[wp.transform],
    task_done: wp.array[wp.int32],
    attachment_enabled: wp.array[wp.int32],
    ee_to_parent: wp.array[wp.transform],
    attached_gripper_width: wp.array[wp.float32],
):
    """Advance on elapsed time exactly like the source AssemblySim."""
    tid = wp.tid()
    idx = task_idx[tid]
    if task_time_elapsed[tid] >= task_time_soft_limits[idx]:
        if idx < wp.len(task_time_soft_limits) - 1:
            body_start = tid * num_bodies_per_world
            if idx == AssemblyTask.CLOSE_GRIPPER.value and fix_parent_to_gripper != 0:
                ee_body_id = body_start + ee_index
                parent_body_id = body_start + parent_body_index
                ee_tf = body_q[ee_body_id] * ee_local_transform
                nominal_rel = wp.transform_inverse(ee_tf) * body_q[parent_body_id]
                nominal_pos = wp.transform_get_translation(nominal_rel)
                nominal_rot = wp.transform_get_rotation(nominal_rel)
                delta_rot_vec = object_in_hand_delta_rotations[tid]
                delta_rot = wp.quaternion(delta_rot_vec[:3], delta_rot_vec[3])
                randomized_rel = wp.transform(
                    nominal_pos + object_in_hand_delta_positions[tid],
                    nominal_rot * delta_rot,
                )
                joint_start = tid * coords_per_world
                attached_gripper_width[tid] = 0.5 * (
                    joint_q[joint_start + PANDA_ARM_DOF_COUNT]
                    + joint_q[joint_start + PANDA_ARM_DOF_COUNT + 1]
                )
                ee_to_parent[tid] = randomized_rel
                attachment_enabled[tid] = 1
                parent_tf = ee_tf * randomized_rel
                parent_pos = wp.transform_get_translation(parent_tf)
                parent_rot = wp.transform_get_rotation(parent_tf)
                body_q[parent_body_id] = parent_tf
                body_qd[parent_body_id] = wp.spatial_vector(
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                )
                q_start = parent_joint_q_starts[tid]
                joint_q[q_start + 0] = parent_pos[0]
                joint_q[q_start + 1] = parent_pos[1]
                joint_q[q_start + 2] = parent_pos[2]
                joint_q[q_start + 3] = parent_rot[0]
                joint_q[q_start + 4] = parent_rot[1]
                joint_q[q_start + 5] = parent_rot[2]
                joint_q[q_start + 6] = parent_rot[3]
                qd_start = parent_joint_qd_starts[tid]
                for i in range(6):
                    joint_qd[qd_start + i] = 0.0

            task_idx[tid] = idx + 1
            task_time_elapsed[tid] = 0.0
            for i in range(num_bodies_per_world):
                body_id = body_start + i
                task_init_body_q[body_id] = body_q[body_id]
        else:
            task_done[tid] = 1


class AssemblySim(BaseSimulation):
    """Batched CUDA assembly task using MuJoCo and hard mesh-SDF contacts."""

    def __init__(self, viewer=None, joint_positions=None, **kwargs):
        if joint_positions is None:
            joint_positions = ASSEMBLY_JOINT_POSITIONS
        super().__init__(
            viewer=viewer,
            joint_positions=joint_positions,
            **kwargs,
        )
        for seeds in self.world_randomization_seeds:
            seeds.update(
                object_pose=seeds["camera_intrinsic"] + 101,
                fpsa_object=seeds["camera_intrinsic"] + 211,
                distractor=seeds["camera_intrinsic"] + 307,
                outscene_pose=seeds["camera_intrinsic"] + 401,
                plane_height=seeds["camera_intrinsic"] + 503,
                child_pose=seeds["camera_intrinsic"] + 613,
                object_in_hand=seeds["camera_intrinsic"] + 719,
            )
        self.objposeDRs = [
            PoseDR(seed=seeds["object_pose"])
            for seeds in self.world_randomization_seeds
        ]
        self.fpsaObjectDRs = [
            FPSAObjectDR(seed=seeds["fpsa_object"])
            for seeds in self.world_randomization_seeds
        ]
        self.distractorDRs = [
            DistractorDR(seed=seeds["distractor"])
            for seeds in self.world_randomization_seeds
        ]
        self.outsceneDRs = [
            PoseDR(seed=seeds["outscene_pose"])
            for seeds in self.world_randomization_seeds
        ]
        self.collplaneDRs = [
            PoseDR(seed=seeds["plane_height"])
            for seeds in self.world_randomization_seeds
        ]
        self.secondaryPoseDRs = [
            PoseDR(seed=seeds["child_pose"])
            for seeds in self.world_randomization_seeds
        ]
        self.objectInHandPoseDRs = [
            PoseDR(seed=seeds["object_in_hand"])
            for seeds in self.world_randomization_seeds
        ]
        self.objposeDR = self.objposeDRs[0]
        self.fpsaObjectDR = self.fpsaObjectDRs[0]
        self.distractorDR = self.distractorDRs[0]
        self.outsceneDR = self.outsceneDRs[0]
        self.collplaneDR = self.collplaneDRs[0]
        self.objectInHandPoseDR = self.objectInHandPoseDRs[0]
        self.safe_approach = 0.05
        self.safe_grasp_offset = 0.05
        self.states = list(TASK_NAMES)
        self.state_durations = list(TASK_DURATIONS)
        self.state_idx = 0
        self.state = TASK_NAMES[0]

    @staticmethod
    def _fixed_normal_grasp_quaternion(object_quat, local_grasp_quat):
        raw = Rotation.from_quat(object_quat) * Rotation.from_quat(local_grasp_quat)
        tangent = raw.as_matrix()[:, 0]
        normal = np.asarray([0.0, 0.0, -1.0], dtype=float)
        tangent = tangent - np.dot(tangent, normal) * normal
        if np.linalg.norm(tangent) < 1.0e-8:
            tangent = np.asarray([1.0, 0.0, 0.0])
        tangent /= np.linalg.norm(tangent)
        if tangent[0] < 0.0:
            tangent = -tangent
        y_axis = np.cross(normal, tangent)
        y_axis /= np.linalg.norm(y_axis)
        x_axis = np.cross(y_axis, normal)
        return Rotation.from_matrix(np.column_stack([x_axis, y_axis, normal])).as_quat().astype(np.float32)

    def _apply_robot_textures_to_builder(self, scene, robot_builder, shape_start, texture_cfg):
        """Attach sampled image textures to the copied visual meshes.

        Panda's MJCF visual OBJ files do not contain UV coordinates.  A stable
        planar projection is synthesized for ViewerGL; SensorCamera can also
        fall back to its cubic projection.  Collision sources are never copied
        or modified.
        """
        specular = texture_cfg.get("specular")
        roughness = None if specular is None else float(np.clip(1.0 - specular, 0.02, 1.0))
        mesh_cache = {}
        for local_shape_id in range(robot_builder.shape_count):
            if not (robot_builder.shape_flags[local_shape_id] & newton.ShapeFlags.VISIBLE):
                continue
            source = robot_builder.shape_source[local_shape_id]
            if not isinstance(source, newton.Mesh):
                continue
            link_id = int(robot_builder.shape_body[local_shape_id])
            link_cfg = texture_cfg["link_textures"].get(link_id)
            if link_cfg is None:
                continue
            cache_key = (id(source), id(link_cfg["image"]))
            textured = mesh_cache.get(cache_key)
            if textured is None:
                geometry = self._robot_visual_geometry_cache.get(id(source))
                if geometry is None:
                    vertices = np.asarray(source.vertices, dtype=np.float32)
                    uvs = source.uvs
                    if uvs is None:
                        span = np.ptp(vertices, axis=0)
                        axes = np.argsort(span)[-2:]
                        projected = vertices[:, axes]
                        lower = projected.min(axis=0)
                        denom = np.maximum(projected.max(axis=0) - lower, 1.0e-6)
                        uvs = (projected - lower) / denom
                    geometry = (
                        vertices,
                        np.asarray(source.indices, dtype=np.int32),
                        None if source.normals is None else np.asarray(source.normals, dtype=np.float32),
                        np.asarray(uvs, dtype=np.float32),
                    )
                    self._robot_visual_geometry_cache[id(source)] = geometry
                vertices, indices, normals, uvs = geometry
                textured = newton.Mesh(
                    vertices=vertices,
                    indices=indices,
                    normals=normals,
                    uvs=uvs,
                    compute_inertia=False,
                    is_solid=source.is_solid,
                    color=(1.0, 1.0, 1.0),
                    roughness=roughness,
                    metallic=source.metallic,
                    texture=link_cfg["image"],
                )
                mesh_cache[cache_key] = textured
            global_shape_id = shape_start + local_shape_id
            scene.shape_source[global_shape_id] = textured
            scene.shape_color[global_shape_id] = (1.0, 1.0, 1.0)

    def _add_randomized_skybox(self, scene, world_id, patterns, texture_size):
        """Reproduce the four textured walls and one dark wall from PyBullet."""
        center_x, center_y, base_z = map(float, self.offset)
        specs = (
            ((0.01, 1.2, 1.2), (center_x + 1.2, center_y, base_z + 0.5), True),
            ((0.01, 1.2, 1.2), (center_x - 1.2, center_y, base_z + 0.5), True),
            ((1.2, 0.01, 1.2), (center_x, center_y + 1.2, base_z + 0.5), True),
            ((1.2, 0.01, 1.2), (center_x, center_y - 1.2, base_z + 0.5), False),
            ((1.2, 1.2, 0.01), (center_x, center_y, base_z - 0.5), True),
        )
        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
            collision_group=0,
            is_visible=True,
        )
        for wall_id, (half_extents, position, randomize_texture) in enumerate(specs):
            mesh_template = self._skybox_mesh_templates.get(half_extents)
            if mesh_template is None:
                mesh_template = newton.Mesh.create_box(*half_extents, compute_inertia=False)
                self._skybox_mesh_templates[half_extents] = mesh_template
            mesh = mesh_template
            color = (0.0, 0.0, 0.0)
            if randomize_texture:
                # Material/texture are mesh properties, so textured walls still
                # need a lightweight copy.  Box construction and UV generation
                # are shared by all worlds.
                mesh = mesh_template.copy()
                texture_cfg = self.skyboxTextureDRs[world_id].sample_procedural_texture(
                    patterns=patterns,
                    texture_size=texture_size,
                )
                mesh.texture = texture_cfg["image"]
                mesh.roughness = 0.95
                color = (1.0, 1.0, 1.0)
            scene.add_shape_mesh(
                -1,
                mesh=mesh,
                xform=wp.transform(wp.vec3(*position), wp.quat_identity()),
                cfg=visual_cfg,
                color=color,
                label=f"skybox_wall_{wall_id}",
            )


    def _build_scene(
        self,
        env_mesh_path=None,
        manipulated_obj_path=None,
        initial_grasp_path=None,
        secondary_obj_path=None,
        if_FPSA=False,
        fpsa_aug_root=None,
        fpsa_include_base=True,
        fpsa_asset_pool_size=32,
        obj_pose_base=(0.55, 0.0, 0.10),
        obj_euler_base=(0.0, 0.0, 0.0),
        secondary_pose_base=(0.70, -0.05, 0.05),
        secondary_euler_base=(0.0, 0.0, 0.0),
        randomize_lighting=True,
        randomize_outlscene=True,
        outlscene_xyz_jit=0.02,
        outlscene_eul_jit=0.01,
        randomize_plane_height=True,
        plane_height_jit=0.008,
        sdf_max_resolution=128,
        sdf_narrow_band_range=(-0.01, 0.01),
        sdf_margin=0.0,
        sdf_texture_format="uint16",
        sdf_cache_dir="~/.cache/fpsa_newton/sdf",
        object_contact_voxel_resolution=(3, 3, 2),
        secondary_contact_voxel_resolution=(3, 3, 3),
        rigid_contact_max_per_world=128,
        secondary_color=(0.90, 0.03, 0.03),
        randomize_objpose=True,
        obj_x_jit=0.15,
        obj_y_jit=0.20,
        obj_z_jit=None,
        obj_z_eul_jit=np.pi,
        randomize_secondary_pose=False,
        secondary_x_jit=0.05,
        secondary_y_jit=0.10,
        secondary_z_jit=0.05,
        secondary_z_eul_jit=0.0,
        randomize_campose=True,
        cam_xyz_jit=0.004,
        cam_eul_jit=0.002,
        randomize_fisheye_cam=True,
        fisheye_eyz_jit=0.005,
        fisheye_eul_jit=0.002,
        randomize_camera_intrinsic=True,
        agentview_focal_scale_range=(0.80, 1.25),
        agentview_principal_jit_px=8.0,
        eye_focal_scale_range=(0.82, 1.22),
        eye_principal_jit_px=8.0,
        randomize_image_noise=True,
        randomize_robot_texture=True,
        robot_texture_patterns=("checkers", "gradient", "noise", "plain"),
        robot_texture_size=128,
        robot_texture_per_link=True,
        robot_texture_specular_range=(0.02, 0.25),
        robot_original_texture_prob=0.10,
        randomize_skybox = True,
        skybox_texture_patterns=("checkers", "gradient", "noise", "plain"),
        skybox_texture_size=256,
        randomize_object_color=True,
        object_color_mode="bounded",
        object_color_strength=0.35,
        object_recolor_palette=None,
        object_recolor_target_color=None,
        object_specular_range=(0.02, 0.8),
        randomize_distractors=True,
        distractor_root="/mnt/storage/GoogleScannedObjects",
        distractor_asset_pool_size=32,
        distractor_num_range=(1, 5),
        distractor_target_size_range=(0.06, 0.16),
        distractor_workspace=((0.25, 0.78), (-0.42, 0.42)),
        distractor_clearance=0.035,
        distractor_path_clearance=0.04,
        distractor_robot_base_exclusion=0.18,
        **_unused,
    ):
        init_start = time.perf_counter()
        self.rigid_contact_max_per_world = int(rigid_contact_max_per_world)
        if self.rigid_contact_max_per_world < 1:
            raise ValueError("rigid_contact_max_per_world must be positive")
        self.object_contact_voxel_resolution = tuple(map(int, object_contact_voxel_resolution))
        if len(self.object_contact_voxel_resolution) != 3 or min(self.object_contact_voxel_resolution) < 1:
            raise ValueError("object_contact_voxel_resolution must contain three positive integers")
        self.secondary_contact_voxel_resolution = tuple(
            map(int, secondary_contact_voxel_resolution)
        )
        if (
            len(self.secondary_contact_voxel_resolution) != 3
            or min(self.secondary_contact_voxel_resolution) < 1
        ):
            raise ValueError(
                "secondary_contact_voxel_resolution must contain three positive integers"
            )
        if (
            manipulated_obj_path is None
            or secondary_obj_path is None
            or initial_grasp_path is None
        ):
            raise ValueError(
                "manipulated_obj_path, secondary_obj_path, and initial_grasp_path are required"
            )
        for world_id in range(self.world_count):
            if randomize_lighting:
                self.lightingDRs[world_id].sample_lighting_randomization()
            else:
                self.lightingDRs[world_id].reset_to_default()
            if randomize_image_noise:
                # Each view owns a distinct RNG (agent_image vs eye_image) and
                # samples its own fixed per-episode camera response.  The wrist
                # camera uses a slightly wider sensor-noise distribution.
                self.agentviewImgDRs[world_id].sample_image_noise_randomization(
                    brightness_range=(-16.0, 16.0),
                    contrast_range=(0.85, 1.18),
                    gamma_range=(0.85, 1.20),
                    saturation_range=(0.75, 1.30),
                    rgb_gain_range=(0.85, 1.15),
                    gaussian_std_range=(0.0, 3.0),
                    salt_pepper_prob_range=(0.0, 0.0015),
                    blur_prob_range=(0.0, 0.12),
                )
                self.eyeImgDRs[world_id].sample_image_noise_randomization(
                    brightness_range=(-20.0, 20.0),
                    contrast_range=(0.82, 1.22),
                    gamma_range=(0.82, 1.25),
                    saturation_range=(0.70, 1.35),
                    rgb_gain_range=(0.82, 1.18),
                    gaussian_std_range=(0.0, 3.5),
                    salt_pepper_prob_range=(0.0, 0.002),
                    blur_prob_range=(0.0, 0.16),
                )
            else:
                self.agentviewImgDRs[world_id].reset()
                self.eyeImgDRs[world_id].reset()
            if randomize_camera_intrinsic:
                self.agentview_intrinsics[world_id] = self.camIntrinsicDRs[world_id].sample_intrinsic_randomization(
                    self.agentview_base_intrinsic,
                    agentview_focal_scale_range,
                    agentview_principal_jit_px,
                    self.agentview_width,
                    self.agentview_height,
                )
                self.eye_Ks[world_id] = self.camIntrinsicDRs[world_id].sample_intrinsic_randomization(
                    self.eye_base_K,
                    eye_focal_scale_range,
                    eye_principal_jit_px,
                    640,
                    480,
                )
            if randomize_campose:
                self.extrinsic_cams[world_id] = self.camposeDRs[world_id].sample_SE3_randomization(
                    self.agentview_base_extrinsic_cam[:3, 3],
                    Rotation.from_matrix(self.agentview_base_extrinsic_cam[:3, :3]).as_quat(),
                    cam_xyz_jit, cam_xyz_jit, cam_xyz_jit,
                    cam_eul_jit, cam_eul_jit, cam_eul_jit,
                    get_matrix=True,
                )
            if randomize_fisheye_cam:
                self.T_eye_parent_cams[world_id] = self.fisheyeCamDRs[world_id].sample_SE3_randomization(
                    self.T_eye_base_parent_cam[:3, 3],
                    Rotation.from_matrix(self.T_eye_base_parent_cam[:3, :3]).as_quat(),
                    fisheye_eyz_jit, fisheye_eyz_jit, fisheye_eyz_jit,
                    fisheye_eul_jit, fisheye_eul_jit, fisheye_eul_jit,
                    get_matrix=True,
                )
        self.agentview_intrinsic = self.agentview_intrinsics[0]
        self.eye_K = self.eye_Ks[0]
        self.extrinsic_cam = self.extrinsic_cams[0]
        self.T_eye_parent_cam = self.T_eye_parent_cams[0]

        # The authored background is visual-only and keeps its authored
        # texture.  Its reconstruction/calibration pose error and the separate
        # collision-plane height error are sampled independently per world.
        env_mesh = (
            load_newton_mesh(
                env_mesh_path,
                compute_inertia=False,
                is_solid=False,
                color=ASSEMBLY_BACKGROUND_ALBEDO,
                load_texture=True,
            )
            if env_mesh_path
            else None
        )
        secondary_mesh = load_newton_mesh_with_sdf(
            secondary_obj_path,
            device=self.device,
            max_resolution=sdf_max_resolution,
            narrow_band_range=sdf_narrow_band_range,
            margin=sdf_margin,
            texture_format=sdf_texture_format,
            cache_dir=sdf_cache_dir,
            load_texture=True,
        )
        env_base_pos = np.asarray((0.0, 0.0, -0.005), dtype=np.float32)
        env_base_quat = np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
        self.env_mesh_positions = []
        self.env_mesh_orientations = []
        self.ground_heights = []
        for world_id in range(self.world_count):
            if randomize_outlscene:
                env_pos, env_quat = self.outsceneDRs[world_id].sample_SE3_randomization(
                    env_base_pos,
                    env_base_quat,
                    outlscene_xyz_jit,
                    outlscene_xyz_jit,
                    outlscene_xyz_jit,
                    None,
                    None,
                    outlscene_eul_jit,
                )
            else:
                env_pos, env_quat = env_base_pos.copy(), env_base_quat.copy()
            if randomize_plane_height:
                ground_pos = self.collplaneDRs[world_id].sample_pos_randomization(
                    (0.0, 0.0, float(env_pos[2])),
                    z_jitter_range=plane_height_jit,
                )
                ground_z = float(ground_pos[2])
            else:
                ground_z = float(env_pos[2])
            self.env_mesh_positions.append(np.asarray(env_pos, dtype=np.float32))
            self.env_mesh_orientations.append(np.asarray(env_quat, dtype=np.float32))
            self.ground_heights.append(ground_z)

        # Parse the Panda MJCF and its meshes once. Re-parsing it per world was the
        # dominant 1k-world initialization cost (about one second per world).
        robot_builder = self.build_franka(robot_base_pos=self.offset)
        self._robot_visual_geometry_cache = {}
        self._skybox_mesh_templates = {}
        # Keep the gripper collision distance tight for tabletop grasp contact.
        # Contact uses the object's precomputed SDF directly.
        for shape_id, body_id in enumerate(robot_builder.shape_body):
            if body_id not in self.robot_gripper_body_indices or not (
                robot_builder.shape_flags[shape_id] & newton.ShapeFlags.COLLIDE_SHAPES
            ):
                continue
            robot_builder.shape_gap[shape_id] = 0.001
        initial_robot_path_xy, nominal_home_tcp = (
            self.get_initial_robot_clearance_path(robot_builder)
        )
        self.world_robot_texture_cfgs = []
        robot_visual_link_ids = [
            robot_builder.shape_body[shape_id]
            for shape_id in range(robot_builder.shape_count)
            if robot_builder.shape_flags[shape_id] & newton.ShapeFlags.VISIBLE
        ]
        for world_id in range(self.world_count):
            texture_cfg = None
            if randomize_robot_texture:
                texture_cfg = self.robotTextureDRs[world_id].sample_robot_textures(
                    robot_visual_link_ids,
                    patterns=robot_texture_patterns,
                    texture_size=robot_texture_size,
                    per_link=robot_texture_per_link,
                    specular_range=robot_texture_specular_range,
                    original_texture_prob=robot_original_texture_prob,
                )
            self.world_robot_texture_cfgs.append(texture_cfg)

        fpsa_sample_pool = None
        if if_FPSA:
            full_fpsa_pool = self.fpsaObjectDRs[0].build_sample_pool(
                base_mesh_path=manipulated_obj_path,
                base_grasp_path=initial_grasp_path,
                fpsa_aug_root=fpsa_aug_root,
                include_base=fpsa_include_base,
            )
            fpsa_pool_size = min(max(1, int(fpsa_asset_pool_size)), len(full_fpsa_pool))
            fpsa_pool_rng = np.random.default_rng(self.seed + 1601)
            fpsa_sample_pool = tuple(
                full_fpsa_pool[index]
                for index in fpsa_pool_rng.choice(
                    len(full_fpsa_pool),
                    size=fpsa_pool_size,
                    replace=False,
                )
            )

        object_mesh_cache = {}
        grasp_cache = {}
        world_assets = []
        self.fpsa_object_samples = []
        for world_id in range(self.world_count):
            if if_FPSA:
                sample = self.fpsaObjectDRs[world_id].sample_asset(
                    pool=fpsa_sample_pool,
                )
            else:
                sample = {
                    "obj_path": str(Path(manipulated_obj_path).expanduser().resolve()),
                    "grasp_path": str(Path(initial_grasp_path).expanduser().resolve()),
                    "source": "base",
                    "sample_id": -1,
                }
            mesh_path = sample["obj_path"]
            if mesh_path not in object_mesh_cache:
                object_mesh_cache[mesh_path] = load_newton_mesh_with_sdf(
                    mesh_path,
                    device=self.device,
                    max_resolution=sdf_max_resolution,
                    narrow_band_range=sdf_narrow_band_range,
                    margin=sdf_margin,
                    texture_format=sdf_texture_format,
                    cache_dir=sdf_cache_dir,
                    load_texture=True,
                )
            object_mesh = object_mesh_cache[mesh_path]
            grasp_path = sample["grasp_path"]
            grasp = grasp_cache.get(grasp_path)
            if grasp is None:
                grasp = load_grasp_pose(grasp_path)
                grasp_cache[grasp_path] = grasp
            object_color = None
            if randomize_object_color:
                object_color = self.objectColorDRs[world_id].sample_color(
                    (0.18, 0.72, 0.24),
                    mode=object_color_mode,
                    strength=object_color_strength,
                    recolor_palette=object_recolor_palette,
                    recolor_target_color=object_recolor_target_color,
                )
                if object_specular_range is not None:
                    spec_lo, spec_hi = map(float, object_specular_range)
                    object_specular = float(self.objectColorDRs[world_id].rng.uniform(spec_lo, spec_hi))
                    # SensorCamera currently shades diffuse albedo only, so a
                    # per-world roughness copy has no effect during headless data
                    # collection but prevents geometry/SDF deduplication.  Keep
                    # it only for ViewerGL, which does consume mesh roughness.
                    if self.viewer is not None:
                        object_mesh = object_mesh.copy()
                        object_mesh.roughness = float(np.clip(1.0 - object_specular, 0.02, 1.0))
                    self.objectColorDRs[world_id].last_cfg["specular"] = object_specular
            world_assets.append((object_mesh, grasp, object_color))
            self.fpsa_object_samples.append(sample if if_FPSA else None)
        self.fpsa_object_sample = self.fpsa_object_samples[0]

        distractor_asset_paths = ()
        distractor_mesh_cache = {}
        distractor_count = 0
        if randomize_distractors and int(distractor_num_range[1]) > 0:
            distractor_min, distractor_max = map(int, distractor_num_range)
            if distractor_min < 0 or distractor_max < distractor_min:
                raise ValueError("distractor_num_range must be a non-negative increasing range")
            distractor_count = int(
                np.random.default_rng(self.seed + 1951).integers(
                    distractor_min, distractor_max + 1
                )
            )
            catalog = DistractorDR.discover_gso_meshes(distractor_root)
            if not catalog:
                raise FileNotFoundError(
                    f"No Google Scanned Objects found below {distractor_root!s}; "
                    "expected */1/meshes/model.obj"
                )
            pool_size = min(max(1, int(distractor_asset_pool_size)), len(catalog))
            pool_rng = np.random.default_rng(self.seed + 1901)
            distractor_asset_paths = tuple(
                catalog[index]
                for index in pool_rng.choice(len(catalog), size=pool_size, replace=False)
            )
        if self.verbose:
            print(
                f"[Newton init] assets prepared in {time.perf_counter() - init_start:.2f}s "
                f"(worlds={self.world_count}, "
                f"FPSA pool={len(fpsa_sample_pool or ())}, "
                f"GSO pool={len(distractor_asset_paths)})"
            )

        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        object_local_indices = []
        secondary_local_indices = []
        initial_positions = []
        initial_orientations = []
        secondary_initial_positions = []
        secondary_initial_orientations = []
        grasp_rotations = []
        grasp_local_positions = []
        ground_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu=0.6,
            mu_torsional=0.005,
            mu_rolling=0.0001,
            is_visible=False,
        )
        for world_id in range(self.world_count):
            world_body_start = scene.body_count
            scene.begin_world() # Newton 会进入一个新的 World 上下文
            robot_shape_start = scene.shape_count
            scene.add_builder(robot_builder)
            self.add_world_cameras(scene, world_id, world_body_start)
            world_gripper_shape_ids = [
                robot_shape_start + shape_id
                for shape_id, body_id in enumerate(robot_builder.shape_body)
                if body_id in self.robot_gripper_body_indices
                and robot_builder.shape_flags[shape_id] & newton.ShapeFlags.COLLIDE_SHAPES
            ]
            texture_cfg = self.world_robot_texture_cfgs[world_id]
            if texture_cfg is not None and texture_cfg["mode"] == "procedural":
                self._apply_robot_textures_to_builder(
                    scene,
                    robot_builder,
                    robot_shape_start,
                    texture_cfg,
                )
            if randomize_skybox:
                self._add_randomized_skybox(
                    scene,
                    world_id,
                    skybox_texture_patterns,
                    skybox_texture_size,
                )
            if env_mesh is not None:
                visual_cfg = newton.ModelBuilder.ShapeConfig(
                    density=0.0,
                    has_shape_collision=False,
                    has_particle_collision=False,
                    collision_group=0,
                    is_visible=True,
                )
                scene.add_shape_mesh(
                    -1,
                    mesh=env_mesh,
                    xform=wp.transform(
                        wp.vec3(*self.env_mesh_positions[world_id]),
                        wp.quat(*self.env_mesh_orientations[world_id]),
                    ),
                    cfg=visual_cfg,
                    color=ASSEMBLY_BACKGROUND_ALBEDO,
                    label="background",
                )
            object_mesh, grasp, object_color = world_assets[world_id]
            base_pos = np.asarray(obj_pose_base, dtype=np.float32)
            base_quat = Rotation.from_euler("xyz", obj_euler_base).as_quat().astype(np.float32)
            if randomize_objpose:
                object_pos, object_quat = self.objposeDRs[world_id].sample_SE3_randomization(
                    base_pos, base_quat,
                    obj_x_jit, obj_y_jit, obj_z_jit,
                    None, None, obj_z_eul_jit,
                )
            else:
                object_pos, object_quat = base_pos, base_quat
            object_body = scene.add_body(
                xform=wp.transform(wp.vec3(*object_pos), wp.quat(*object_quat)),
                label="assembly_parent",
            )
            object_local_indices.append(object_body - world_body_start)
            initial_positions.append(object_pos)
            initial_orientations.append(object_quat)
            grasp_rotations.append(self._fixed_normal_grasp_quaternion(object_quat, grasp["quat"]))
            grasp_local_positions.append(wp.vec3(*map(float, grasp["t"])))
            object_cfg = newton.ModelBuilder.ShapeConfig(
                density=500,
                mu=3.0,
                mu_torsional=0.005,
                mu_rolling=0.0001,
                margin=0.0,
                gap=0.001,
                restitution=0.0,
                is_visible=True,
            )
            scene.add_shape_mesh(
                object_body,
                mesh=object_mesh,
                cfg=object_cfg,
                color=None if object_color is None else tuple(map(float, object_color)),
                label="assembly_parent_sdf",
            )
            secondary_base_pos = np.asarray(secondary_pose_base, dtype=np.float32)
            secondary_base_quat = Rotation.from_euler(
                "xyz", secondary_euler_base
            ).as_quat().astype(np.float32)
            if randomize_secondary_pose:
                secondary_pos, secondary_quat = self.secondaryPoseDRs[
                    world_id
                ].sample_SE3_randomization(
                    secondary_base_pos,
                    secondary_base_quat,
                    secondary_x_jit,
                    secondary_y_jit,
                    secondary_z_jit,
                    None,
                    None,
                    secondary_z_eul_jit,
                )
            else:
                secondary_pos, secondary_quat = (
                    secondary_base_pos,
                    secondary_base_quat,
                )
            secondary_body = scene.add_body(
                xform=wp.transform(
                    wp.vec3(*secondary_pos), wp.quat(*secondary_quat)
                ),
                label="assembly_child",
            )
            secondary_local_indices.append(secondary_body - world_body_start)
            secondary_initial_positions.append(secondary_pos)
            secondary_initial_orientations.append(secondary_quat)
            child_color = np.asarray(secondary_color, dtype=np.float32)[:3]
            if randomize_object_color:
                child_color = self.objectColorDRs[world_id].sample_color(
                    child_color,
                    mode=object_color_mode,
                    strength=object_color_strength,
                    recolor_palette=object_recolor_palette,
                    recolor_target_color=object_recolor_target_color,
                )
            secondary_cfg = newton.ModelBuilder.ShapeConfig(
                density=500,
                mu=3.0,
                mu_torsional=0.005,
                mu_rolling=0.0001,
                margin=0.0,
                gap=0.001,
                restitution=0.0,
                is_visible=True,
            )
            scene.add_shape_mesh(
                secondary_body,
                mesh=secondary_mesh,
                cfg=secondary_cfg,
                color=tuple(map(float, child_color)),
                label="assembly_child_sdf",
            )
            protected_obbs = ()
            secondary_world_center = None
            secondary_bbox = self.distractorDRs[world_id].read_obj_bbox(
                secondary_obj_path
            )
            if secondary_bbox is not None:
                secondary_bbox_center, secondary_dims = secondary_bbox
                secondary_rotation = Rotation.from_quat(secondary_quat)
                secondary_world_center = np.asarray(
                    secondary_pos
                    + secondary_rotation.apply(secondary_bbox_center),
                    dtype=np.float32,
                )
                protected_obbs = (
                    {
                        "xy": secondary_world_center[:2],
                        "half_extents": 0.5
                        * np.asarray(secondary_dims, dtype=np.float32),
                        "yaw": float(secondary_rotation.as_euler("xyz")[2]),
                        "clearance": float(distractor_clearance),
                    },
                )
            if randomize_distractors:
                target_bbox = self.distractorDRs[world_id].read_obj_bbox(
                    self.fpsa_object_samples[world_id]["obj_path"]
                    if self.fpsa_object_samples[world_id] is not None
                    else manipulated_obj_path
                )
                if target_bbox is None:
                    raise ValueError("Cannot compute the pickup object's bounding box")
                target_bbox_center, target_dims = target_bbox
                object_rotation = Rotation.from_quat(object_quat)
                target_world_center = np.asarray(
                    object_pos + object_rotation.apply(target_bbox_center),
                    dtype=np.float32,
                )
                target_yaw = float(object_rotation.as_euler("xyz")[2])
                grasp_world_pos = np.asarray(
                    object_pos + object_rotation.apply(grasp["t"]),
                    dtype=np.float32,
                )
                task_path_xy = [nominal_home_tcp[:2], grasp_world_pos[:2]]
                effective_path_clearance = float(distractor_path_clearance)
                if secondary_world_center is not None:
                    task_path_xy.append(secondary_world_center[:2])
                    parent_radius_xy = float(
                        np.linalg.norm(0.5 * np.asarray(target_dims[:2]))
                    )
                    effective_path_clearance += parent_radius_xy
                initial_pose_xy_margin = (
                    float(np.hypot(self.initial_ee_x_jit, self.initial_ee_y_jit))
                    if self.randomize_initial_ee_pose
                    else 0.0
                )
                protected_paths_xy = (
                    {
                        "points": initial_robot_path_xy,
                        "clearance": float(distractor_path_clearance)
                        + initial_pose_xy_margin,
                    },
                    {
                        "points": tuple(task_path_xy),
                        "clearance": effective_path_clearance
                        + initial_pose_xy_margin,
                    },
                    {
                        "points": (self.offset[:2], grasp_world_pos[:2]),
                        "clearance": float(distractor_path_clearance)
                        + initial_pose_xy_margin,
                    },
                    {
                        # Approximate the swept arm, not just the TCP/carried
                        # parent path, while the batched model is being built.
                        "points": (
                            self.offset[:2],
                            task_path_xy[-1],
                        ),
                        "clearance": float(distractor_path_clearance)
                        + initial_pose_xy_margin,
                    },
                )
                distractors = self.distractorDRs[world_id].sample_and_add_distractors(
                    scene,
                    distractor_root=distractor_root,
                    asset_paths=distractor_asset_paths,
                    mesh_cache=distractor_mesh_cache,
                    num_range=(distractor_count, distractor_count),
                    target_size_range=distractor_target_size_range,
                    workspace=distractor_workspace,
                    target_xy=target_world_center[:2],
                    target_half_extents=0.5 * np.asarray(target_dims, dtype=np.float32),
                    target_yaw=target_yaw,
                    clearance=distractor_clearance,
                    protected_obbs=protected_obbs,
                    protected_paths_xy=protected_paths_xy,
                    path_clearance=effective_path_clearance,
                    robot_base_exclusion=distractor_robot_base_exclusion,
                    robot_base_xy=self.offset[:2],
                    ground_z=self.ground_heights[world_id],
                    collision=False,
                )
                if len(distractors) != distractor_count:
                    raise RuntimeError(
                        f"MuJoCo batched worlds require {distractor_count} distractors per world, "
                        f"but world {world_id} placed only {len(distractors)}"
                    )
            ground_shape_id = scene.add_ground_plane(
                height=self.ground_heights[world_id],
                cfg=ground_cfg,
                color=None,
                label="ground",
            )
            for shape_id in world_gripper_shape_ids:
                scene.add_shape_collision_filter_pair(shape_id, ground_shape_id)
            scene.end_world()

        self.object_body_index = int(object_local_indices[0])
        if any(index != self.object_body_index for index in object_local_indices):
            raise RuntimeError("World body layouts differ across assembly worlds")
        self.initial_obj_pos = np.asarray(initial_positions, dtype=np.float32)
        self.initial_obj_quat = np.asarray(initial_orientations, dtype=np.float32)
        self.secondary_body_index = int(secondary_local_indices[0])
        if any(index != self.secondary_body_index for index in secondary_local_indices):
            raise RuntimeError("Assembly child body layouts differ across worlds")
        self.secondary_initial_pos = np.asarray(
            secondary_initial_positions, dtype=np.float32
        )
        self.secondary_initial_quat = np.asarray(
            secondary_initial_orientations, dtype=np.float32
        )
        self.grasp_local_positions = wp.array(grasp_local_positions, dtype=wp.vec3, device=self.device)
        self.grasp_local_position = grasp_local_positions[0]
        self.grasp_rotations = wp.array(grasp_rotations, dtype=wp.vec4, device=self.device)
        if self.verbose:
            print(
                f"[Newton init] scene builder ready in {time.perf_counter() - init_start:.2f}s "
                f"(GSO meshes loaded={len(distractor_mesh_cache)})"
            )
        self.finalize(robot_builder, scene)
        if self.verbose:
            print(f"[Newton init] CUDA model/solver ready in {time.perf_counter() - init_start:.2f}s")
        # Match the PyBullet implementation's ``waite_scene_stable``: let the
        # randomized object settle before caching the lift baseline and before
        # the state-machine interpolation snapshots are used.
        for _ in range(30):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        wp.synchronize_device(self.device)
        wp.copy(self.task_init_body_q, self.state_0.body_q)
        settled_body_q = self.state_0.body_q.numpy()
        self.initial_obj_pos = np.asarray(
            [
                settled_body_q[world * self.num_bodies_per_world + self.object_body_index, :3]
                for world in range(self.world_count)
            ],
            dtype=np.float32,
        )
        self.secondary_initial_pos = np.asarray(
            [
                settled_body_q[
                    world * self.num_bodies_per_world + self.secondary_body_index,
                    :3,
                ]
                for world in range(self.world_count)
            ],
            dtype=np.float32,
        )
        self.secondary_initial_quat = np.asarray(
            [
                settled_body_q[
                    world * self.num_bodies_per_world + self.secondary_body_index,
                    3:7,
                ]
                for world in range(self.world_count)
            ],
            dtype=np.float32,
        )
        if self.viewer is not None:
            self.viewer.set_camera(wp.vec3(1.0, -1.0, 0.75), -25.0, 135.0)

    def make_scene(
        self,
        env_mesh_path=None,
        assembly_parent_path=None,
        assembly_parent_collision_path=None,
        assembly_child_path=None,
        assembly_child_collision_path=None,
        initial_grasp_path=None,
        if_FPSA_tool=False,
        fpsa_tool_aug_root=None,
        fpsa_tool_include_base=False,
        parentobj_pose_base=(0.45, -0.05, 0.05),
        parentobj_euler_base=(0.0, 0.0, 0.0),
        childobj_pose_base=(0.70, -0.05, 0.05),
        childobj_euler_base=(0.0, 0.0, 0.0),
        randomize_parent_objpose=True,
        parentobj_x_jit=0.05,
        parentobj_y_jit=0.10,
        parentobj_z_jit=0.05,
        parentobj_z_eul_jit=0.0,
        randomize_child_objpose=True,
        childobj_x_jit=0.05,
        childobj_y_jit=0.10,
        childobj_z_jit=0.05,
        childobj_z_eul_jit=0.0,
        child_rgba=(0.90, 0.03, 0.03, 1.0),
        assembly_axis_local=(0.0, 0.0, 1.0),
        child_to_parent_target_pos=(0.0, 0.0, 0.0),
        child_to_parent_target_euler=(0.0, 0.0, 0.0),
        assembly_rotational_symmetry_order=4,
        safe_assembly_approach=0.10,
        fix_parent_to_gripper=True,
        randomize_object_in_hand_pose=True,
        object_in_hand_x_jit=0.002,
        object_in_hand_y_jit=0.002,
        object_in_hand_z_jit=0.003,
        object_in_hand_roll_jit=0.0174533,
        object_in_hand_pitch_jit=0.0174533,
        object_in_hand_yaw_jit=0.0349066,
        sdf_max_resolution=128,
        sdf_narrow_band_range=(-0.01, 0.01),
        sdf_margin=0.0,
        sdf_texture_format="uint16",
        sdf_cache_dir="~/.cache/fpsa_newton/sdf",
        object_contact_voxel_resolution=(3, 3, 2),
        child_contact_voxel_resolution=(3, 3, 3),
        rigid_contact_max_per_world=128,
        **kwargs,
    ):
        del assembly_parent_collision_path, assembly_child_collision_path
        if assembly_parent_path is None or assembly_child_path is None:
            raise ValueError(
                "assembly_parent_path and assembly_child_path must be provided"
            )
        if initial_grasp_path is None:
            raise ValueError("initial_grasp_path must be provided")

        axis = np.asarray(assembly_axis_local, dtype=np.float32)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1.0e-8:
            raise ValueError("assembly_axis_local must be non-zero")
        self.assembly_axis_local_np = axis / axis_norm
        self.child_to_parent_target_pos = np.asarray(
            child_to_parent_target_pos, dtype=np.float32
        )
        self.child_to_parent_target_quat = Rotation.from_euler(
            "xyz", child_to_parent_target_euler
        ).as_quat().astype(np.float32)
        symmetry_order = int(assembly_rotational_symmetry_order)
        if symmetry_order < 1 or symmetry_order > 8:
            raise ValueError(
                "assembly_rotational_symmetry_order must be in [1, 8]"
            )
        self.assembly_rotational_symmetry_order = symmetry_order
        self.assembly_symmetry_angle_step = 2.0 * math.pi / symmetry_order
        self.safe_assembly_approach = float(safe_assembly_approach)
        self.fix_parent_to_gripper = bool(fix_parent_to_gripper)
        self.randomize_object_in_hand_pose = bool(randomize_object_in_hand_pose)
        self.object_in_hand_pos_jit = np.asarray(
            [object_in_hand_x_jit, object_in_hand_y_jit, object_in_hand_z_jit],
            dtype=np.float32,
        )
        self.object_in_hand_eul_jit = np.asarray(
            [
                object_in_hand_roll_jit,
                object_in_hand_pitch_jit,
                object_in_hand_yaw_jit,
            ],
            dtype=np.float32,
        )
        if np.any(self.object_in_hand_pos_jit < 0.0):
            raise ValueError("object-in-hand position jitter ranges must be non-negative")
        if np.any(self.object_in_hand_eul_jit < 0.0):
            raise ValueError("object-in-hand Euler jitter ranges must be non-negative")
        self._build_scene(
            env_mesh_path=env_mesh_path,
            manipulated_obj_path=assembly_parent_path,
            initial_grasp_path=initial_grasp_path,
            secondary_obj_path=assembly_child_path,
            if_FPSA=if_FPSA_tool,
            fpsa_aug_root=fpsa_tool_aug_root,
            fpsa_include_base=fpsa_tool_include_base,
            obj_pose_base=parentobj_pose_base,
            obj_euler_base=parentobj_euler_base,
            secondary_pose_base=childobj_pose_base,
            secondary_euler_base=childobj_euler_base,
            randomize_objpose=randomize_parent_objpose,
            obj_x_jit=parentobj_x_jit,
            obj_y_jit=parentobj_y_jit,
            obj_z_jit=parentobj_z_jit,
            obj_z_eul_jit=parentobj_z_eul_jit,
            randomize_secondary_pose=randomize_child_objpose,
            secondary_x_jit=childobj_x_jit,
            secondary_y_jit=childobj_y_jit,
            secondary_z_jit=childobj_z_jit,
            secondary_z_eul_jit=childobj_z_eul_jit,
            secondary_color=child_rgba,
            sdf_max_resolution=sdf_max_resolution,
            sdf_narrow_band_range=sdf_narrow_band_range,
            sdf_margin=sdf_margin,
            sdf_texture_format=sdf_texture_format,
            sdf_cache_dir=sdf_cache_dir,
            object_contact_voxel_resolution=object_contact_voxel_resolution,
            secondary_contact_voxel_resolution=child_contact_voxel_resolution,
            rigid_contact_max_per_world=rigid_contact_max_per_world,
            **kwargs,
        )
        self.assembly_parent_id = self.object_body_index
        self.assembly_child_id = self.secondary_body_index
        self.parent_obj_id = self.object_body_index
        self.child_obj_id = self.secondary_body_index
        self.fpsa_sample = self.fpsa_object_sample
        self.assembly_parent_path = (
            self.fpsa_sample["obj_path"]
            if self.fpsa_sample is not None
            else assembly_parent_path
        )
        self.assembly_child_path = assembly_child_path
        self.initial_grasp_path = (
            self.fpsa_sample["grasp_path"]
            if self.fpsa_sample is not None
            else initial_grasp_path
        )
        self.initial_parent_pos, self.initial_parent_orn = (
            self.get_parent_obj_pose()
        )
        self.initial_child_pos, self.initial_child_orn = self.get_child_obj_pose()

    def _body_pose(self, body_index, world_id=0):
        body_q = self.state_0.body_q.numpy()
        transform = body_q[
            int(world_id) * self.num_bodies_per_world + int(body_index)
        ]
        return (
            np.asarray(transform[:3], dtype=np.float32),
            np.asarray(transform[3:7], dtype=np.float32),
        )

    def get_parent_obj_pose(self, world_id=0):
        return self._body_pose(self.object_body_index, world_id)

    def get_child_obj_pose(self, world_id=0):
        return self._body_pose(self.secondary_body_index, world_id)

    def get_assembly_target_parent_pose(self, world_id=0):
        child_pos, child_quat = self.get_child_obj_pose(world_id)
        child_rot = Rotation.from_quat(child_quat)
        target_pos = child_pos + child_rot.apply(
            self.child_to_parent_target_pos
        )
        base_target_quat = (
            child_rot * Rotation.from_quat(self.child_to_parent_target_quat)
        ).as_quat()
        target_quat, _ = self._nearest_symmetric_target_rotation(
            base_target_quat, int(world_id)
        )
        return target_pos.astype(np.float32), target_quat.astype(np.float32)

    def _nearest_symmetric_target_rotation(
        self,
        base_target_quat,
        world_id=0,
        reference_quat=None,
        symmetry_index=None,
    ):
        """Choose the square-equivalent target closest to the held object."""
        world_id = int(world_id)
        if symmetry_index is None and hasattr(
            self, "assembly_symmetry_indices"
        ):
            symmetry_index = int(
                self.assembly_symmetry_indices.numpy()[world_id]
            )
        if symmetry_index is None:
            symmetry_index = -1
        if reference_quat is None:
            _, reference_quat = self.get_parent_obj_pose(world_id)
        reference_quat = np.asarray(reference_quat, dtype=np.float64)
        base_rotation = Rotation.from_quat(base_target_quat)
        candidates = []
        for index in range(self.assembly_rotational_symmetry_order):
            local_symmetry = Rotation.from_rotvec(
                self.assembly_axis_local_np
                * (self.assembly_symmetry_angle_step * index)
            )
            candidates.append((base_rotation * local_symmetry).as_quat())
        if symmetry_index < 0:
            scores = [
                abs(float(np.dot(candidate, reference_quat)))
                for candidate in candidates
            ]
            symmetry_index = int(np.argmax(scores))
        return (
            np.asarray(candidates[symmetry_index], dtype=np.float32),
            symmetry_index,
        )

    def get_preassembly_parent_pose(self, world_id=0):
        target_pos, target_quat = self.get_assembly_target_parent_pose(world_id)
        _, child_quat = self.get_child_obj_pose(world_id)
        approach_axis = Rotation.from_quat(child_quat).apply(
            self.assembly_axis_local_np
        )
        return (
            target_pos + self.safe_assembly_approach * approach_axis,
            target_quat,
        )

    def configure_collision_model(self):
        """Reduce contact manifolds while preserving both hard SDF surfaces."""
        resolutions = self.model._shape_voxel_resolution.numpy()
        parent_shape_ids = [
            i
            for i, label in enumerate(self.model.shape_label)
            if label == "assembly_parent_sdf"
        ]
        child_shape_ids = [
            i
            for i, label in enumerate(self.model.shape_label)
            if label == "assembly_child_sdf"
        ]
        if len(parent_shape_ids) != self.world_count or len(
            child_shape_ids
        ) != self.world_count:
            raise RuntimeError(
                "Expected one parent and one child SDF shape per Newton world"
            )
        resolutions[parent_shape_ids] = self.object_contact_voxel_resolution
        resolutions[child_shape_ids] = self.secondary_contact_voxel_resolution
        self.model._shape_voxel_resolution = wp.array(
            resolutions, dtype=wp.vec3i, device=self.device
        )

    @staticmethod
    def _pose_matrix(position, quaternion):
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
        matrix[:3, 3] = position
        return matrix

    def setup_tasks(self):
        schedule = list(AssemblyTask)
        self.task_schedule = wp.array(
            schedule, dtype=wp.int32, device=self.device
        )
        self.task_time_soft_limits = wp.array(
            TASK_DURATIONS, dtype=wp.float32, device=self.device
        )
        self.task_idx = wp.zeros(
            self.world_count, dtype=wp.int32, device=self.device
        )
        self.task_time_elapsed = wp.zeros(
            self.world_count, dtype=wp.float32, device=self.device
        )
        self.task_done = wp.zeros(
            self.world_count, dtype=wp.int32, device=self.device
        )
        self.task_init_body_q = wp.clone(self.state_0.body_q)
        self.ee_pos_target = wp.zeros(
            self.world_count, dtype=wp.vec3, device=self.device
        )
        self.ee_pos_target_interpolated = wp.zeros(
            self.world_count, dtype=wp.vec3, device=self.device
        )
        self.ee_rot_target = wp.zeros(
            self.world_count, dtype=wp.vec4, device=self.device
        )
        self.ee_rot_target_interpolated = wp.zeros(
            self.world_count, dtype=wp.vec4, device=self.device
        )
        self.gripper_target_interpolated = wp.zeros(
            (self.world_count, PANDA_GRIPPER_DOF_COUNT),
            dtype=wp.float32,
            device=self.device,
        )
        self.assembly_symmetry_indices = wp.array(
            np.full(self.world_count, -1, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        delta_positions = np.zeros((self.world_count, 3), dtype=np.float32)
        delta_rotations = np.zeros((self.world_count, 4), dtype=np.float32)
        delta_rotations[:, 3] = 1.0
        if self.fix_parent_to_gripper and self.randomize_object_in_hand_pose:
            for world_id, randomizer in enumerate(self.objectInHandPoseDRs):
                delta_positions[world_id], delta_rotations[world_id] = (
                    randomizer.sample_SE3_randomization(
                        pos=np.zeros(3, dtype=np.float32),
                        orn=np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                        x_jitter_range=self.object_in_hand_pos_jit[0],
                        y_jitter_range=self.object_in_hand_pos_jit[1],
                        z_jitter_range=self.object_in_hand_pos_jit[2],
                        x_euler_jitter_range=self.object_in_hand_eul_jit[0],
                        y_euler_jitter_range=self.object_in_hand_eul_jit[1],
                        z_euler_jitter_range=self.object_in_hand_eul_jit[2],
                    )
                )
        self.object_in_hand_delta_positions = wp.array(
            delta_positions, dtype=wp.vec3, device=self.device
        )
        self.object_in_hand_delta_rotations = wp.array(
            delta_rotations, dtype=wp.vec4, device=self.device
        )
        self.parent_attachment_enabled = wp.zeros(
            self.world_count, dtype=wp.int32, device=self.device
        )
        self.attached_gripper_width = wp.zeros(
            self.world_count, dtype=wp.float32, device=self.device
        )
        self.ee_to_parent_attachments = wp.zeros(
            self.world_count, dtype=wp.transform, device=self.device
        )
        joint_children = self.model.joint_child.numpy()
        joint_q_starts = self.model.joint_q_start.numpy()
        joint_qd_starts = self.model.joint_qd_start.numpy()
        parent_joint_ids = []
        for world_id in range(self.world_count):
            parent_body_id = (
                world_id * self.num_bodies_per_world + self.object_body_index
            )
            matches = np.flatnonzero(joint_children == parent_body_id)
            if matches.size != 1:
                raise RuntimeError(
                    "Expected exactly one free joint for each assembly parent"
                )
            parent_joint_ids.append(int(matches[0]))
        self.parent_joint_q_starts = wp.array(
            joint_q_starts[parent_joint_ids], dtype=wp.int32, device=self.device
        )
        self.parent_joint_qd_starts = wp.array(
            joint_qd_starts[parent_joint_ids], dtype=wp.int32, device=self.device
        )
        gripper_body_mask = np.zeros(self.num_bodies_per_world, dtype=np.int32)
        gripper_body_mask[list(self.robot_gripper_body_indices)] = 1
        self.gripper_body_mask = wp.array(
            gripper_body_mask, dtype=wp.int32, device=self.device
        )
        self.child_to_parent_target_tf = matrix_to_transform(
            self._pose_matrix(
                self.child_to_parent_target_pos,
                self.child_to_parent_target_quat,
            )
        )
        self.assembly_axis_local = wp.vec3(
            *map(float, self.assembly_axis_local_np)
        )

    def set_joint_targets(self):
        wp.launch(
            set_assembly_target_pose_kernel,
            dim=self.world_count,
            inputs=[
                self.task_schedule,
                self.task_time_soft_limits,
                self.task_idx,
                self.task_time_elapsed,
                self.frame_dt,
                self.task_init_body_q,
                self.state_0.body_q,
                self.object_body_index,
                self.secondary_body_index,
                self.grasp_local_positions,
                self.grasp_rotations,
                self.child_to_parent_target_tf,
                self.assembly_axis_local,
                self.assembly_rotational_symmetry_order,
                self.assembly_symmetry_angle_step,
                self.safe_approach,
                self.safe_grasp_offset + 0.12,
                self.safe_assembly_approach,
                self.home_positions,
                self.home_rotations,
                self.ee_index,
                self.ee_local_transform,
                self.num_bodies_per_world,
                self.parent_attachment_enabled,
                self.attached_gripper_width,
            ],
            outputs=[
                self.ee_pos_target,
                self.ee_pos_target_interpolated,
                self.ee_rot_target,
                self.ee_rot_target_interpolated,
                self.gripper_target_interpolated,
                self.assembly_symmetry_indices,
            ],
            device=self.device,
        )
        self.pos_obj.set_target_positions(self.ee_pos_target_interpolated)
        self.rot_obj.set_target_rotations(self.ee_rot_target_interpolated)
        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(
                self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters
            )
        joint_targets = self.control.joint_target_q.reshape(
            (self.world_count, -1)
        )
        wp.copy(
            joint_targets[:, :PANDA_ARM_DOF_COUNT],
            self.joint_q_ik[:, :PANDA_ARM_DOF_COUNT],
        )
        wp.copy(
            joint_targets[
                :,
                PANDA_ARM_DOF_COUNT : PANDA_ARM_DOF_COUNT
                + PANDA_GRIPPER_DOF_COUNT,
            ],
            self.gripper_target_interpolated,
        )
        wp.launch(
            advance_assembly_task_kernel,
            dim=self.world_count,
            inputs=[
                self.task_time_soft_limits,
                self.state_0.body_q,
                self.state_0.body_qd,
                self.state_0.joint_q,
                self.state_0.joint_qd,
                self.parent_joint_q_starts,
                self.parent_joint_qd_starts,
                self.coords_per_world,
                self.num_bodies_per_world,
                int(self.fix_parent_to_gripper),
                self.object_body_index,
                self.ee_index,
                self.ee_local_transform,
                self.object_in_hand_delta_positions,
                self.object_in_hand_delta_rotations,
            ],
            outputs=[
                self.task_idx,
                self.task_time_elapsed,
                self.task_init_body_q,
                self.task_done,
                self.parent_attachment_enabled,
                self.ee_to_parent_attachments,
                self.attached_gripper_width,
            ],
            device=self.device,
        )

    def simulate(self):
        """Advance physics while enforcing post-grasp parent attachments."""
        for _ in range(self.sim_substeps):
            self.collision_pipeline.collide(self.state_0, self.contacts)
            wp.launch(
                filter_attached_parent_gripper_contacts_kernel,
                dim=self.contacts.rigid_contact_shape0.shape[0],
                inputs=[
                    self.contacts.rigid_contact_count,
                    self.contacts.rigid_contact_shape0,
                    self.contacts.rigid_contact_shape1,
                    self.model.shape_body,
                    self.gripper_body_mask,
                    self.parent_attachment_enabled,
                    self.object_body_index,
                    self.num_bodies_per_world,
                ],
                device=self.device,
            )
            self.state_0.clear_forces()
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(
                enforce_parent_attachment_kernel,
                dim=self.world_count,
                inputs=[
                    self.parent_attachment_enabled,
                    self.ee_to_parent_attachments,
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.joint_q,
                    self.state_0.joint_qd,
                    self.parent_joint_q_starts,
                    self.parent_joint_qd_starts,
                    self.object_body_index,
                    self.ee_index,
                    self.ee_local_transform,
                    self.num_bodies_per_world,
                ],
                device=self.device,
            )

    def refresh_status(self):
        task_index = int(self.task_idx.numpy()[0])
        self.state_idx = task_index
        new_state = TASK_NAMES[task_index]
        if new_state != self.state:
            self.state = new_state
            print(f"state -> {self.state}")
        self.done = bool(np.all(self.task_done.numpy()))

    def _alignment_metrics_from_body_q(
        self, body_q, world_id, symmetry_index=None
    ):
        body_start = int(world_id) * self.num_bodies_per_world
        parent = body_q[body_start + self.object_body_index]
        child = body_q[body_start + self.secondary_body_index]
        parent_pos = np.asarray(parent[:3], dtype=np.float64)
        parent_rot = Rotation.from_quat(parent[3:7])
        child_pos = np.asarray(child[:3], dtype=np.float64)
        child_rot = Rotation.from_quat(child[3:7])
        target_pos = child_pos + child_rot.apply(
            self.child_to_parent_target_pos
        )
        base_target_quat = (
            child_rot * Rotation.from_quat(self.child_to_parent_target_quat)
        ).as_quat()
        target_quat, symmetry_index = self._nearest_symmetric_target_rotation(
            base_target_quat,
            world_id,
            reference_quat=parent_rot.as_quat(),
            symmetry_index=symmetry_index,
        )
        target_rot = Rotation.from_quat(target_quat)
        axis_world = child_rot.apply(self.assembly_axis_local_np)
        delta = parent_pos - target_pos
        axial_error = float(np.dot(delta, axis_world))
        radial_error = float(
            np.linalg.norm(delta - axial_error * axis_world)
        )
        parent_axis = parent_rot.apply(self.assembly_axis_local_np)
        target_axis = target_rot.apply(self.assembly_axis_local_np)
        axis_error = float(
            np.arccos(np.clip(np.dot(parent_axis, target_axis), -1.0, 1.0))
        )
        orientation_error = float(
            np.linalg.norm((target_rot.inv() * parent_rot).as_rotvec())
        )
        initial_child_pos = np.asarray(
            self.secondary_initial_pos[int(world_id)], dtype=np.float64
        )
        initial_child_rot = Rotation.from_quat(
            self.secondary_initial_quat[int(world_id)]
        )
        child_position_drift = float(np.linalg.norm(child_pos - initial_child_pos))
        child_rotation_drift = float(
            np.linalg.norm((initial_child_rot.inv() * child_rot).as_rotvec())
        )
        return {
            "radial_error": radial_error,
            "axial_error": axial_error,
            "axis_error_rad": axis_error,
            "orientation_error_rad": orientation_error,
            "child_position_drift": child_position_drift,
            "child_rotation_drift_rad": child_rotation_drift,
            "parent_pos": parent_pos,
            "target_pos": target_pos,
            "assembly_symmetry_index": symmetry_index,
            "assembly_symmetry_degrees": float(
                math.degrees(self.assembly_symmetry_angle_step * symmetry_index)
            ),
        }

    def get_assembly_alignment_metrics(self, world_id=0):
        return self._alignment_metrics_from_body_q(
            self.state_0.body_q.numpy(), int(world_id)
        )

    def is_parent_grasped(self, world_id=0):
        return bool(
            self.task_idx.numpy()[int(world_id)]
            >= AssemblyTask.LIFT_PARENT.value
        )

    def is_successes(
        self,
        radial_tol=0.012,
        axial_tol=0.015,
        axis_tol_deg=10.0,
        orientation_tol_deg=10.0,
        child_position_drift_tol=0.015,
        child_rotation_drift_tol_deg=8.0,
        require_grasp=True,
    ):
        body_q = self.state_0.body_q.numpy()
        task_indices = self.task_idx.numpy()
        symmetry_indices = self.assembly_symmetry_indices.numpy()
        attachment_enabled = self.parent_attachment_enabled.numpy().astype(bool)
        successes = np.zeros(self.world_count, dtype=bool)
        for world_id in range(self.world_count):
            metrics = self._alignment_metrics_from_body_q(
                body_q, world_id, int(symmetry_indices[world_id])
            )
            aligned = (
                metrics["radial_error"] <= float(radial_tol)
                and abs(metrics["axial_error"]) <= float(axial_tol)
                and metrics["axis_error_rad"]
                <= math.radians(float(axis_tol_deg))
                and metrics["orientation_error_rad"]
                <= math.radians(float(orientation_tol_deg))
                and metrics["child_position_drift"]
                <= float(child_position_drift_tol)
                and metrics["child_rotation_drift_rad"]
                <= math.radians(float(child_rotation_drift_tol_deg))
            )
            grasped = (
                task_indices[world_id] >= AssemblyTask.LIFT_PARENT.value
                and (
                    not self.fix_parent_to_gripper
                    or attachment_enabled[world_id]
                )
            )
            successes[world_id] = (
                aligned
                and (not require_grasp or grasped)
            )
        return successes

    def get_policy_successes(self):
        """Match the legacy Gym success test without state-machine state."""
        body_q = self.state_0.body_q.numpy()
        contacts = self.get_robot_object_contact_mask(self.object_body_index)
        joint_q = self.state_0.joint_q.reshape((self.world_count, -1)).numpy()
        gripper_widths = np.mean(
            joint_q[:, PANDA_ARM_DOF_COUNT : PANDA_ARM_DOF_COUNT + 2],
            axis=1,
        )
        successes = np.zeros(self.world_count, dtype=bool)
        for world_id in range(self.world_count):
            metrics = self._alignment_metrics_from_body_q(body_q, world_id)
            aligned = (
                metrics["radial_error"] <= 0.018
                and abs(metrics["axial_error"]) <= 0.025
                and metrics["axis_error_rad"] <= math.radians(15.0)
            )
            successes[world_id] = (
                aligned
                and contacts[world_id]
                and gripper_widths[world_id] < 0.03
            )
        return successes

    def is_success(
        self,
        radial_tol=0.012,
        axial_tol=0.015,
        axis_tol_deg=10.0,
        orientation_tol_deg=10.0,
        child_position_drift_tol=0.015,
        child_rotation_drift_tol_deg=8.0,
        require_grasp=True,
        return_info=False,
        debug=False,
        world_id=0,
    ):
        world_id = int(world_id)
        success = bool(
            self.is_successes(
                radial_tol=radial_tol,
                axial_tol=axial_tol,
                axis_tol_deg=axis_tol_deg,
                orientation_tol_deg=orientation_tol_deg,
                child_position_drift_tol=child_position_drift_tol,
                child_rotation_drift_tol_deg=child_rotation_drift_tol_deg,
                require_grasp=require_grasp,
            )[world_id]
        )
        info = self.get_assembly_alignment_metrics(world_id)
        info.update(
            success=success,
            axis_error_deg=math.degrees(info["axis_error_rad"]),
            orientation_error_deg=math.degrees(
                info["orientation_error_rad"]
            ),
            child_rotation_drift_deg=math.degrees(
                info["child_rotation_drift_rad"]
            ),
        )
        if debug:
            print("Assembly success:", info)
        return (success, info) if return_info else success


AssemblySimulation = AssemblySim
