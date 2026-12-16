"""Minimal Newton/MuJoCo reproduction of ``sim_world/Sim_PickUp.py``.

The task deliberately mirrors ``example_ik_cube_stacking.py``:
Warp kernels produce interpolated task targets, Newton IK writes joint targets,
MuJoCo advances physics, and a convergence-gated kernel advances the state.
"""

from __future__ import annotations

import enum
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
from .src.mesh_utils import load_grasp_pose, load_newton_mesh, load_newton_mesh_with_sdf


PICKUP_JOINT_POSITIONS = (
    -0.0768761337796847,
    0.1692503838434554,
    -0.5782208367480097,
    -1.4272947420449444,
    0.055714113760170644,
    1.5859262946844102,
    0.0,
    PANDA_OPEN_POSITION,
    PANDA_OPEN_POSITION,
)

# Newton resolves ``color=None`` to its per-shape palette.  ViewerGL multiplies
# textured meshes by that resolved color, so identical background instances in
# different worlds otherwise appear with different tints.  White preserves the
# authored OBJ/MTL texture without recoloring it.
BACKGROUND_ALBEDO = (1.0, 1.0, 1.0)


class PickUpTask(enum.IntEnum):
    HOME = 0
    MOVE_PREGRASP = 1
    OPEN_GRIPPER = 2
    MOVE_GRASP = 3
    CLOSE_GRIPPER = 4
    LIFT_OBJECT = 5


TASK_NAMES = tuple(task.name.lower() for task in PickUpTask)
GRIPPER_CLOSED = 0.0
GRIPPER_OPEN = 1.0


@wp.kernel(enable_backward=False)
def apply_binary_gripper_state_kernel(
    gripper_state: wp.array2d[wp.float32],
    joint_targets: wp.array2d[wp.float32],
):
    """Map PyBullet's 0/1 state to the two Panda finger joint targets."""
    tid = wp.tid()
    opening = 0.0
    if gripper_state[tid, 0] >= 0.5:
        opening = PANDA_OPEN_POSITION
    joint_targets[tid, PANDA_ARM_DOF_COUNT] = opening
    joint_targets[tid, PANDA_ARM_DOF_COUNT + 1] = opening


@wp.kernel(enable_backward=False)
def set_pickup_target_pose_kernel(
    task_schedule: wp.array[wp.int32],
    task_time_soft_limits: wp.array[wp.float32],
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_dt: float,
    task_init_body_q: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    object_body_index: int,
    grasp_local_positions: wp.array[wp.vec3],
    grasp_rotations: wp.array[wp.vec4],
    safe_approach: float,
    lift_distance: float,
    home_positions: wp.array[wp.vec3],
    home_rotations: wp.array[wp.vec4],
    ee_index: int,
    ee_local_transform: wp.transform,
    num_bodies_per_world: int,
    ee_pos_target: wp.array[wp.vec3],
    ee_pos_target_interpolated: wp.array[wp.vec3],
    ee_rot_target: wp.array[wp.vec4],
    ee_rot_target_interpolated: wp.array[wp.vec4],
    gripper_target: wp.array2d[wp.float32],
):
    tid = wp.tid()
    idx = task_idx[tid]
    task = task_schedule[idx]
    duration = task_time_soft_limits[idx]
    task_time_elapsed[tid] += task_dt
    t = wp.min(1.0, task_time_elapsed[tid] / duration)

    ee_body_id = tid * num_bodies_per_world + ee_index
    ee_prev = task_init_body_q[ee_body_id] * ee_local_transform
    ee_pos_prev = wp.transform_get_translation(ee_prev)
    ee_rot_prev = wp.transform_get_rotation(ee_prev)

    object_body_id = tid * num_bodies_per_world + object_body_index
    object_tf = body_q[object_body_id]
    grasp_pos = wp.transform_point(object_tf, grasp_local_positions[tid])
    grasp_rot_vec = grasp_rotations[tid]
    grasp_rot = wp.quaternion(grasp_rot_vec[:3], grasp_rot_vec[3])

    home_pos = home_positions[tid]
    home_rot_vec = home_rotations[tid]
    target_pos = home_pos
    target_rot = wp.quaternion(home_rot_vec[:3], home_rot_vec[3])
    gripper_state = GRIPPER_OPEN

    if task == PickUpTask.HOME.value:
        target_pos = home_pos
        target_rot = wp.quaternion(home_rot_vec[:3], home_rot_vec[3])
    elif task == PickUpTask.MOVE_PREGRASP.value:
        target_pos = grasp_pos + wp.vec3(0.0, 0.0, safe_approach)
        target_rot = grasp_rot
    elif task == PickUpTask.OPEN_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
    elif task == PickUpTask.MOVE_GRASP.value:
        target_pos = grasp_pos
        target_rot = grasp_rot
    elif task == PickUpTask.CLOSE_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
        gripper_state = GRIPPER_CLOSED
    elif task == PickUpTask.LIFT_OBJECT.value:
        target_pos = ee_pos_prev + wp.vec3(0.0, 0.0, lift_distance)
        target_rot = ee_rot_prev
        gripper_state = GRIPPER_CLOSED

    ee_pos_target[tid] = target_pos
    ee_rot_target[tid] = target_rot[:4]
    ee_pos_target_interpolated[tid] = ee_pos_prev * (1.0 - t) + target_pos * t
    ee_rot_target_interpolated[tid] = wp.quat_slerp(ee_rot_prev, target_rot, t)[:4]
    # Match PyBullet exactly: state 1 is fully open and state 0 is fully closed.
    # Joint-space widths are produced separately by apply_binary_gripper_state_kernel.
    gripper_target[tid, 0] = gripper_state
    gripper_target[tid, 1] = gripper_state


@wp.kernel(enable_backward=False)
def advance_pickup_task_kernel(
    task_time_soft_limits: wp.array[wp.float32],
    ee_pos_target: wp.array[wp.vec3],
    ee_rot_target: wp.array[wp.vec4],
    body_q: wp.array[wp.transform],
    num_bodies_per_world: int,
    ee_index: int,
    ee_local_transform: wp.transform,
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_init_body_q: wp.array[wp.transform],
    task_done: wp.array[wp.int32],
):
    tid = wp.tid()
    idx = task_idx[tid]
    ee_body_id = tid * num_bodies_per_world + ee_index
    ee_current = body_q[ee_body_id] * ee_local_transform
    pos_error = wp.length(
        ee_pos_target[tid] - wp.transform_get_translation(ee_current)
    )
    target_vec = ee_rot_target[tid]
    target_rotation = wp.quaternion(target_vec[:3], target_vec[3])
    relative_rotation = (
        wp.transform_get_rotation(ee_current) * wp.quat_inverse(target_rotation)
    )
    rot_error = wp.degrees(
        2.0
        * wp.atan2(
            wp.length(relative_rotation[:3]), wp.abs(relative_rotation[3])
        )
    )
    converged = (
        task_time_elapsed[tid] >= task_time_soft_limits[idx]
        and pos_error < 0.001
        and rot_error < 0.5
    )
    if converged:
        if idx < wp.len(task_time_soft_limits) - 1:
            task_idx[tid] = idx + 1
            task_time_elapsed[tid] = 0.0
            body_start = tid * num_bodies_per_world
            for i in range(num_bodies_per_world):
                body_id = body_start + i
                task_init_body_q[body_id] = body_q[body_id]
        else:
            task_done[tid] = 1


class PickUpSim(BaseSimulation):
    def __init__(self, viewer=None, joint_positions=None, **kwargs):
        if joint_positions is None:
            joint_positions = PICKUP_JOINT_POSITIONS
        super().__init__(
            viewer=viewer,
            joint_positions=joint_positions,
            **kwargs,
        )
        self.collide_substeps = False
        for seeds in self.world_randomization_seeds:
            seeds.update(
                object_pose=seeds["camera_intrinsic"] + 101,
                fpsa_object=seeds["camera_intrinsic"] + 211,
                distractor=seeds["camera_intrinsic"] + 307,
                outscene_pose=seeds["camera_intrinsic"] + 401,
                plane_height=seeds["camera_intrinsic"] + 503,
            )
        self.objposeDRs = [PoseDR(seed=seeds["object_pose"]) for seeds in self.world_randomization_seeds]
        self.fpsaObjectDRs = [FPSAObjectDR(seed=seeds["fpsa_object"]) for seeds in self.world_randomization_seeds]
        self.distractorDRs = [DistractorDR(seed=seeds["distractor"]) for seeds in self.world_randomization_seeds]
        self.outsceneDRs = [PoseDR(seed=seeds["outscene_pose"]) for seeds in self.world_randomization_seeds]
        self.collplaneDRs = [PoseDR(seed=seeds["plane_height"]) for seeds in self.world_randomization_seeds]
        self.objposeDR = self.objposeDRs[0]
        self.fpsaObjectDR = self.fpsaObjectDRs[0]
        self.distractorDR = self.distractorDRs[0]
        self.outsceneDR = self.outsceneDRs[0]
        self.collplaneDR = self.collplaneDRs[0]
        self.safe_approach = 0.10
        self.lift_distance = 0.15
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

    def make_scene(
        self,
        env_mesh_path=None,
        manipulated_obj_path=None,
        initial_grasp_path=None,
        if_FPSA=False,
        fpsa_aug_root=None,
        fpsa_include_base=True,
        fpsa_asset_pool_size=32,
        obj_pose_base=(0.55, 0.0, 0.10),
        obj_euler_base=(0.0, 0.0, 0.0),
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
        rigid_contact_max_per_world=256,
        randomize_objpose=True,
        obj_x_jit=0.15,
        obj_y_jit=0.20,
        obj_z_eul_jit=np.pi,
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
        if manipulated_obj_path is None or initial_grasp_path is None:
            raise ValueError("manipulated_obj_path and initial_grasp_path are required")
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
                color=BACKGROUND_ALBEDO,
                load_texture=True,
            )
            if env_mesh_path
            else None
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
        initial_positions = []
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
                    color=BACKGROUND_ALBEDO,
                    label="background",
                )
            object_mesh, grasp, object_color = world_assets[world_id]
            base_pos = np.asarray(obj_pose_base, dtype=np.float32)
            base_quat = Rotation.from_euler("xyz", obj_euler_base).as_quat().astype(np.float32)
            if randomize_objpose:
                object_pos, object_quat = self.objposeDRs[world_id].sample_SE3_randomization(
                    base_pos, base_quat,
                    obj_x_jit, obj_y_jit, None,
                    None, None, obj_z_eul_jit,
                )
            else:
                object_pos, object_quat = base_pos, base_quat
            object_body = scene.add_body(
                xform=wp.transform(wp.vec3(*object_pos), wp.quat(*object_quat)),
                label="pickup_object",
            )
            object_local_indices.append(object_body - world_body_start)
            initial_positions.append(object_pos)
            grasp_rotations.append(self._fixed_normal_grasp_quaternion(object_quat, grasp["quat"]))
            grasp_local_positions.append(wp.vec3(*map(float, grasp["t"])))
            object_cfg = newton.ModelBuilder.ShapeConfig(
                density=400.0,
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
                label="pickup_object_sdf",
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
                        "points": (nominal_home_tcp[:2], grasp_world_pos[:2]),
                        "clearance": float(distractor_path_clearance)
                        + initial_pose_xy_margin,
                    },
                    {
                        # A conservative arm-sweep proxy.  Protecting only the
                        # TCP path still lets elbow links hit tall boxes.
                        "points": (self.offset[:2], grasp_world_pos[:2]),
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
                    protected_paths_xy=protected_paths_xy,
                    path_clearance=distractor_path_clearance,
                    robot_base_exclusion=distractor_robot_base_exclusion,
                    robot_base_xy=self.offset[:2],
                    ground_z=self.ground_heights[world_id],
                    collision=True,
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
            raise RuntimeError("World body layouts differ; batched pickup requires identical layouts")
        self.initial_obj_pos = np.asarray(initial_positions, dtype=np.float32)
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
        if self.viewer is not None:
            self.viewer.set_camera(wp.vec3(1.0, -1.0, 0.75), -25.0, 135.0)

    def configure_collision_model(self):
        """Bound SDF contact-manifold density without changing the SDF itself."""
        resolutions = self.model._shape_voxel_resolution.numpy()
        object_shape_ids = [
            shape_id
            for shape_id, label in enumerate(self.model.shape_label)
            if label == "pickup_object_sdf"
        ]
        if len(object_shape_ids) != self.world_count:
            raise RuntimeError(
                f"Expected one pickup SDF shape per world, got {len(object_shape_ids)} "
                f"for {self.world_count} worlds"
            )
        resolutions[object_shape_ids] = self.object_contact_voxel_resolution
        self.model._shape_voxel_resolution = wp.array(
            resolutions,
            dtype=wp.vec3i,
            device=self.device,
        )

    def setup_tasks(self):
        schedule = list(PickUpTask)
        self.task_schedule = wp.array(schedule, dtype=wp.int32, device=self.device)
        self.task_time_soft_limits = wp.array(
            [0.01, 4.0, 0.25, 2.0, 0.5, 2.0], dtype=wp.float32, device=self.device
        )
        self.task_idx = wp.zeros(self.world_count, dtype=wp.int32, device=self.device)
        self.task_time_elapsed = wp.zeros(self.world_count, dtype=wp.float32, device=self.device)
        self.task_done = wp.zeros(self.world_count, dtype=wp.int32, device=self.device)
        self.task_init_body_q = wp.clone(self.state_0.body_q)
        self.ee_pos_target = wp.zeros(self.world_count, dtype=wp.vec3, device=self.device)
        self.ee_pos_target_interpolated = wp.zeros(self.world_count, dtype=wp.vec3, device=self.device)
        self.ee_rot_target = wp.zeros(self.world_count, dtype=wp.vec4, device=self.device)
        self.ee_rot_target_interpolated = wp.zeros(self.world_count, dtype=wp.vec4, device=self.device)
        self.gripper_state_target = wp.zeros(
            (self.world_count, PANDA_GRIPPER_DOF_COUNT), dtype=wp.float32, device=self.device
        )
        # Keep the shared action-collection interface, but the values are now
        # strictly binary states rather than interpolated finger widths.
        self.gripper_target_interpolated = self.gripper_state_target

    def set_joint_targets(self):
        wp.launch(
            set_pickup_target_pose_kernel,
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
                self.grasp_local_positions,
                self.grasp_rotations,
                self.safe_approach,
                self.lift_distance,
                self.home_positions,
                self.home_rotations,
                self.ee_index,
                self.ee_local_transform,
                self.num_bodies_per_world,
            ],
            outputs=[
                self.ee_pos_target,
                self.ee_pos_target_interpolated,
                self.ee_rot_target,
                self.ee_rot_target_interpolated,
                self.gripper_state_target,
            ],
            device=self.device,
        )
        self.pos_obj.set_target_positions(self.ee_pos_target_interpolated)
        self.rot_obj.set_target_rotations(self.ee_rot_target_interpolated)
        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)
        joint_targets = self.control.joint_target_q.reshape((self.world_count, -1))
        wp.copy(joint_targets[:, :PANDA_ARM_DOF_COUNT], self.joint_q_ik[:, :PANDA_ARM_DOF_COUNT])
        wp.launch(
            apply_binary_gripper_state_kernel,
            dim=self.world_count,
            inputs=[self.gripper_state_target],
            outputs=[joint_targets],
            device=self.device,
        )
        wp.launch(
            advance_pickup_task_kernel,
            dim=self.world_count,
            inputs=[
                self.task_time_soft_limits,
                self.ee_pos_target,
                self.ee_rot_target,
                self.state_0.body_q,
                self.num_bodies_per_world,
                self.ee_index,
                self.ee_local_transform,
            ],
            outputs=[
                self.task_idx,
                self.task_time_elapsed,
                self.task_init_body_q,
                self.task_done,
            ],
            device=self.device,
        )

    def refresh_status(self):
        """Poll CUDA task state without putting a host barrier in every frame."""
        task_index = int(self.task_idx.numpy()[0])
        new_state = TASK_NAMES[task_index]
        if new_state != self.state:
            self.state = new_state
            print(f"state -> {self.state}")
        self.done = bool(np.all(self.task_done.numpy()))

    def is_success(self, lift_height_threshold=0.08, require_contact=True, world_id=0):
        return bool(
            self.is_successes(
                lift_height_threshold=lift_height_threshold,
                require_contact=require_contact,
            )[int(world_id)]
        )

    def is_successes(self, lift_height_threshold=0.08, require_contact=True):
        """Evaluate every world after one device-to-host state transfer."""
        body_q = self.state_0.body_q.numpy()
        body_ids = (
            np.arange(self.world_count, dtype=np.int64) * self.num_bodies_per_world
            + self.object_body_index
        )
        heights = body_q[body_ids, 2] - self.initial_obj_pos[:, 2]
        successes = heights > float(lift_height_threshold)
        if require_contact:
            successes &= self.get_robot_object_contact_mask(
                self.object_body_index
            )
        return successes

    def get_policy_successes(self):
        return self.is_successes(require_contact=True)


# Original class name and a concise alias are both supported.
PickUpSimulation = PickUpSim
