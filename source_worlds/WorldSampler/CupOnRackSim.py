"""Newton/MuJoCo CupOnRack task.

This module replaces the original PyBullet scene while reusing the shared
Newton Panda, calibrated cameras, policy-action API, and domain randomizers.
The rack and both cups use COACD convex collision proxies with MuJoCo contacts.
"""

from __future__ import annotations

import enum
import math
import time
import warnings
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import newton

if __package__ in (None, ""):
    from Base_Simulation import (
        PANDA_ARM_DOF_COUNT, PANDA_GRIPPER_DOF_COUNT, PANDA_OPEN_POSITION, BaseSimulation,
    )
    from VisualDR import PoseDR
    from src.mesh_utils import load_coacd_convex_meshes, load_grasp_pose, load_newton_mesh
else:
    from .Base_Simulation import (
        PANDA_ARM_DOF_COUNT, PANDA_GRIPPER_DOF_COUNT, PANDA_OPEN_POSITION, BaseSimulation,
    )
    from .VisualDR import PoseDR
    from .src.mesh_utils import load_coacd_convex_meshes, load_grasp_pose, load_newton_mesh


WORLD_SAMPLER_ROOT = Path(__file__).resolve().parent
# Nominal ready pose solved against the CupOnRack grasp frame.  The TCP keeps
# the nominal grasp orientation but starts 20 cm higher than the approach-ray
# pose, giving the wrist camera a wider initial view of the workspace.
CUP_ON_RACK_JOINT_POSITIONS = (
    -1.3137608766555786,
    0.9311183094978333,
    1.4152170419692993,
    -1.3082166910171509,
    -0.028522048145532608,
    1.6143107414245605,
    -1.33848229249055,
    PANDA_OPEN_POSITION,
    PANDA_OPEN_POSITION,
)


class CupOnRackTask(enum.IntEnum):
    HOME = 0
    APPROACH_CUP = 1
    MOVE_PREGRASP = 2
    OPEN_GRIPPER = 3
    MOVE_GRASP = 4
    CLOSE_GRIPPER = 5
    EXTRACT_CUP = 6


TASK_NAMES = tuple(task.name.lower() for task in CupOnRackTask)
TASK_DURATIONS = (0.01, 2.0, 0.5, 0.25, 1.0, 0.75, 1.0)


def _add_coacd_object(
    builder,
    *,
    transform,
    label,
    visual_mesh,
    collision_meshes,
    visual_cfg,
    collision_cfg,
    color,
    density,
):
    """Add one dynamic visual mesh backed by convex MuJoCo collision geoms."""
    body = builder.add_body(
        xform=transform,
        mass=float(visual_mesh.mass) * density,
        com=wp.vec3(*np.asarray(visual_mesh.com, dtype=np.float32)),
        inertia=wp.mat33(np.asarray(visual_mesh.inertia) * density),
        lock_inertia=True,
        label=label,
    )
    visual_shape = builder.add_shape_mesh(
        body,
        mesh=visual_mesh,
        cfg=visual_cfg,
        color=color,
        label=f"{label}_visual",
    )
    for part_id, mesh in enumerate(collision_meshes):
        builder.add_shape_convex_hull(
            body,
            mesh=mesh,
            cfg=collision_cfg,
            custom_attributes={
                "mujoco:condim": 6,
            },
            label=f"{label}_coacd_{part_id:03d}",
        )
    return body, visual_shape


@wp.kernel(enable_backward=False)
def apply_gripper_target_kernel(
    gripper_target: wp.array2d[wp.float32],
    joint_targets: wp.array2d[wp.float32],
):
    """Copy state-machine finger targets into the Panda controls."""
    tid = wp.tid()
    left = wp.clamp(gripper_target[tid, 0], 0.0, PANDA_OPEN_POSITION)
    right = wp.clamp(gripper_target[tid, 1], 0.0, PANDA_OPEN_POSITION)
    joint_targets[tid, PANDA_ARM_DOF_COUNT] = left
    joint_targets[tid, PANDA_ARM_DOF_COUNT + 1] = right


@wp.kernel(enable_backward=False)
def set_cup_on_rack_target_pose_kernel(
    task_schedule: wp.array[wp.int32],
    task_time_soft_limits: wp.array[wp.float32],
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_dt: float,
    task_init_body_q: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    object_body_index: int,
    grasp_local_positions: wp.array[wp.vec3],
    grasp_local_rotations: wp.array[wp.vec4],
    cup_approach_directions: wp.array[wp.vec3],
    pregrasp_directions: wp.array[wp.vec3],
    safe_approach: float,
    safe_grasp_offset: float,
    extraction_distance: float,
    pregrasp_finger_position: float,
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
    """Generate the seven Cartesian targets for the scripted expert."""
    tid = wp.tid()
    idx = task_idx[tid]
    task = task_schedule[idx]
    duration = task_time_soft_limits[idx]
    task_time_elapsed[tid] += task_dt
    raw_t = wp.min(1.0, task_time_elapsed[tid] / duration)
    # Smoothstep remains useful for hold/grasp/extraction states.  The two
    # approach states below use Hermite interpolation with shared velocities.
    t = raw_t * raw_t * (3.0 - 2.0 * raw_t)

    body_start = tid * num_bodies_per_world
    ee_prev = task_init_body_q[body_start + ee_index] * ee_local_transform
    ee_pos_prev = wp.transform_get_translation(ee_prev)
    ee_rot_prev = wp.transform_get_rotation(ee_prev)
    object_tf = body_q[body_start + object_body_index]
    grasp_pos = wp.transform_point(object_tf, grasp_local_positions[tid])
    grasp_local_rot_vec = grasp_local_rotations[tid]
    grasp_local_rot = wp.quaternion(
        grasp_local_rot_vec[:3], grasp_local_rot_vec[3]
    )
    grasp_rot = wp.transform_get_rotation(object_tf) * grasp_local_rot
    extraction_direction = wp.quat_rotate(
        grasp_rot, wp.vec3(0.0, -1.0, 0.0)
    )

    home_rot_vec = home_rotations[tid]
    home_pos = home_positions[tid]
    approach_pos = grasp_pos + safe_approach * cup_approach_directions[tid]
    pregrasp_pos = grasp_pos + safe_grasp_offset * pregrasp_directions[tid]

    target_pos = home_pos
    target_rot = wp.quaternion(home_rot_vec[:3], home_rot_vec[3])
    interpolation_start_pos = ee_pos_prev
    gripper_position = pregrasp_finger_position
    use_hermite = False
    segment_start_pos = home_pos
    segment_start_velocity = wp.vec3(0.0, 0.0, 0.0)
    segment_end_velocity = wp.vec3(0.0, 0.0, 0.0)

    approach_duration = task_time_soft_limits[CupOnRackTask.APPROACH_CUP.value]
    pregrasp_duration = task_time_soft_limits[CupOnRackTask.MOVE_PREGRASP.value]
    approach_velocity = (pregrasp_pos - home_pos) / (
        approach_duration + pregrasp_duration
    )

    if task == CupOnRackTask.APPROACH_CUP.value:
        segment_start_pos = home_pos
        target_pos = approach_pos
        segment_end_velocity = approach_velocity
        use_hermite = True
        # Align the wrist while approaching the cup, then preserve this
        # orientation through pregrasp and grasp.
        target_rot = grasp_rot
    elif task == CupOnRackTask.MOVE_PREGRASP.value:
        segment_start_pos = approach_pos
        target_pos = pregrasp_pos
        segment_start_velocity = approach_velocity
        use_hermite = True
        target_rot = grasp_rot
    elif task == CupOnRackTask.OPEN_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
    elif task == CupOnRackTask.MOVE_GRASP.value:
        target_pos = grasp_pos
        target_rot = grasp_rot
    elif task == CupOnRackTask.CLOSE_GRIPPER.value:
        target_pos = ee_pos_prev
        target_rot = ee_rot_prev
        gripper_position = 0.0
    elif task == CupOnRackTask.EXTRACT_CUP.value:
        target_pos = ee_pos_prev + extraction_distance * extraction_direction
        target_rot = ee_rot_prev
        gripper_position = 0.0

    ee_pos_target[tid] = target_pos
    ee_rot_target[tid] = target_rot[:4]
    if use_hermite:
        t2 = raw_t * raw_t
        t3 = t2 * raw_t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + raw_t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        ee_pos_target_interpolated[tid] = (
            h00 * segment_start_pos
            + h10 * duration * segment_start_velocity
            + h01 * target_pos
            + h11 * duration * segment_end_velocity
        )
    else:
        ee_pos_target_interpolated[tid] = (
            interpolation_start_pos * (1.0 - t) + target_pos * t
        )
    ee_rot_target_interpolated[tid] = wp.quat_slerp(ee_rot_prev, target_rot, t)[:4]
    gripper_target[tid, 0] = gripper_position
    gripper_target[tid, 1] = gripper_position


@wp.kernel(enable_backward=False)
def advance_cup_on_rack_task_kernel(
    task_time_soft_limits: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    num_bodies_per_world: int,
    task_idx: wp.array[wp.int32],
    task_time_elapsed: wp.array[wp.float32],
    task_init_body_q: wp.array[wp.transform],
    task_done: wp.array[wp.int32],
):
    """Advance on elapsed time, matching the original PyBullet state machine."""
    tid = wp.tid()
    idx = task_idx[tid]
    if task_time_elapsed[tid] >= task_time_soft_limits[idx]:
        if idx < wp.len(task_time_soft_limits) - 1:
            task_idx[tid] = idx + 1
            task_time_elapsed[tid] = 0.0
            body_start = tid * num_bodies_per_world
            for index in range(num_bodies_per_world):
                body_id = body_start + index
                task_init_body_q[body_id] = body_q[body_id]
        else:
            task_done[tid] = 1


class CupOnRackSim(BaseSimulation):
    """Batched Newton simulation for removing a mug from a mug tree."""

    def __init__(self, viewer=None, joint_positions=None, **kwargs):
        if joint_positions is None:
            joint_positions = CUP_ON_RACK_JOINT_POSITIONS
        super().__init__(viewer=viewer, joint_positions=joint_positions, **kwargs)
        for seeds in self.world_randomization_seeds:
            seeds["cluster_pose"] = seeds["camera_intrinsic"] + 1201
            seeds["collision_plane_pose"] = seeds["camera_intrinsic"] + 1301
        self.clusterPoseDRs = [
            PoseDR(seed=seeds["cluster_pose"])
            for seeds in self.world_randomization_seeds
        ]
        self.collplaneDRs = [
            PoseDR(seed=seeds["collision_plane_pose"])
            for seeds in self.world_randomization_seeds
        ]
        self.clusterPoseDR = self.clusterPoseDRs[0]
        self.collplaneDR = self.collplaneDRs[0]
        # The shared collector records no FPSA sample for this fixed-asset task.
        self.fpsa_object_samples = [None] * self.world_count
        self.safe_grasp_offset = 0.05
        self.extraction_distance = 0.20
        self.state_idx = 0
        self.state = TASK_NAMES[0]

    @staticmethod
    def _asset_path(path, default_relative):
        candidate = Path(default_relative) if path is None else Path(path).expanduser()
        if not candidate.is_absolute():
            repo_candidate = Path(__file__).resolve().parents[2] / candidate
            local_candidate = WORLD_SAMPLER_ROOT / candidate
            candidate = repo_candidate if repo_candidate.exists() else local_candidate
        candidate = candidate.resolve()
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        return candidate

    def _sample_visual_randomization(
        self,
        *,
        randomize_lighting,
        randomize_image_noise,
        randomize_camera_intrinsic,
        randomize_campose,
        randomize_fisheye_cam,
        cam_xyz_jit,
        cam_eul_jit,
        fisheye_eyz_jit,
        fisheye_eul_jit,
        agentview_focal_scale_range,
        agentview_principal_jit_px,
        eye_focal_scale_range,
        eye_principal_jit_px,
    ):
        for world_id in range(self.world_count):
            if randomize_lighting:
                self.lightingDRs[world_id].sample_lighting_randomization()
            else:
                self.lightingDRs[world_id].reset_to_default()
            if randomize_image_noise:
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
                self.agentview_intrinsics[world_id] = self.camIntrinsicDRs[
                    world_id
                ].sample_intrinsic_randomization(
                    self.agentview_base_intrinsic,
                    agentview_focal_scale_range,
                    agentview_principal_jit_px,
                    self.agentview_width,
                    self.agentview_height,
                )
                self.eye_Ks[world_id] = self.camIntrinsicDRs[
                    world_id
                ].sample_intrinsic_randomization(
                    self.eye_base_K,
                    eye_focal_scale_range,
                    eye_principal_jit_px,
                    640,
                    480,
                )
            if randomize_campose:
                self.extrinsic_cams[world_id] = self.camposeDRs[
                    world_id
                ].sample_SE3_randomization(
                    self.agentview_base_extrinsic_cam[:3, 3],
                    Rotation.from_matrix(
                        self.agentview_base_extrinsic_cam[:3, :3]
                    ).as_quat(),
                    cam_xyz_jit,
                    cam_xyz_jit,
                    cam_xyz_jit,
                    cam_eul_jit,
                    cam_eul_jit,
                    cam_eul_jit,
                    get_matrix=True,
                )
            if randomize_fisheye_cam:
                self.T_eye_parent_cams[world_id] = self.fisheyeCamDRs[
                    world_id
                ].sample_SE3_randomization(
                    self.T_eye_base_parent_cam[:3, 3],
                    Rotation.from_matrix(
                        self.T_eye_base_parent_cam[:3, :3]
                    ).as_quat(),
                    fisheye_eyz_jit,
                    fisheye_eyz_jit,
                    fisheye_eyz_jit,
                    fisheye_eul_jit,
                    fisheye_eul_jit,
                    fisheye_eul_jit,
                    get_matrix=True,
                )
        self.agentview_intrinsic = self.agentview_intrinsics[0]
        self.eye_K = self.eye_Ks[0]
        self.extrinsic_cam = self.extrinsic_cams[0]
        self.T_eye_parent_cam = self.T_eye_parent_cams[0]

    def make_scene(
        self,
        env_mesh_path=None,
        manipulated_cup_path=None,
        static_cup_path=None,
        mug_tree_path=None,
        initial_grasp_path=None,
        cluster_offset=(0.4, 0.0, 0.0),
        z_axis_rotation=0.0,
        randomize_cluster_pose=True,
        cluster_x_jit=0.03,
        cluster_y_jit=0.06,
        cluster_z_jit=0.0,
        cluster_z_eul_jit=math.pi / 4.0,
        safe_approach=0.10,
        safe_grasp_offset=0.05,
        cup_radial_blend=0.25,
        extraction_distance=0.20,
        settle_steps=600,
        settle_linear_velocity_threshold=0.005,
        settle_angular_velocity_threshold=0.05,
        settle_consecutive_steps=5,
        randomize_lighting=True,
        randomize_campose=True,
        cam_xyz_jit=0.01,
        cam_eul_jit=0.005,
        randomize_fisheye_cam=True,
        fisheye_eyz_jit=0.005,
        fisheye_eul_jit=0.002,
        randomize_camera_intrinsic=True,
        agentview_focal_scale_range=(0.80, 1.25),
        agentview_principal_jit_px=8.0,
        eye_focal_scale_range=(0.82, 1.22),
        eye_principal_jit_px=8.0,
        randomize_image_noise=True,
        randomize_object_color=True,
        object_color_mode="bounded",
        object_color_strength=0.35,
        randomize_robot_texture=True,
        robot_texture_patterns=("checkers", "gradient", "noise", "plain"),
        robot_texture_size=128,
        robot_texture_per_link=True,
        robot_texture_specular_range=(0.02, 0.25),
        robot_original_texture_prob=0.10,
        randomize_skybox=True,
        skybox_texture_patterns=("checkers", "gradient", "noise", "plain"),
        skybox_texture_size=512,
        randomize_table_texture=True,
        table_texture_patterns=("checkers", "gradient", "noise", "plain"),
        table_texture_size=512,
        randomize_plane_height=True,
        plane_height_jit=0.003,
        coacd_threshold=0.03,
        coacd_preprocess_resolution=100,
        rigid_contact_max_per_world=192,
        **_unused,
    ):
        init_start = time.perf_counter()
        self.safe_approach = float(safe_approach)
        self.safe_grasp_offset = float(safe_grasp_offset)
        self.cup_radial_blend = float(cup_radial_blend)
        self.extraction_distance = float(extraction_distance)
        self.settle_max_steps = max(0, int(settle_steps))
        self.settle_linear_velocity_threshold = float(
            settle_linear_velocity_threshold
        )
        self.settle_angular_velocity_threshold = float(
            settle_angular_velocity_threshold
        )
        self.settle_consecutive_steps = int(settle_consecutive_steps)
        self.rigid_contact_max_per_world = int(rigid_contact_max_per_world)

        if abs(float(cluster_z_eul_jit)) > math.pi / 4.0 + 1.0e-8:
            raise ValueError(
                "cluster yaw randomization must stay within [-45, 45] degrees"
            )
        if not self.safe_approach > self.safe_grasp_offset > 0.0:
            raise ValueError(
                "approach offsets must satisfy safe_approach > "
                "safe_grasp_offset > 0"
            )
        if not 1.0 >= self.cup_radial_blend >= 0.0:
            raise ValueError(
                "cup_radial_blend must stay within [0, 1]"
            )
        if (
            self.settle_linear_velocity_threshold < 0.0
            or self.settle_angular_velocity_threshold < 0.0
        ):
            raise ValueError("settle velocity thresholds must be non-negative")
        if self.settle_consecutive_steps < 1:
            raise ValueError("settle_consecutive_steps must be positive")
        if coacd_threshold <= 0.0:
            raise ValueError("coacd_threshold must be positive")
        if coacd_preprocess_resolution < 1:
            raise ValueError("coacd_preprocess_resolution must be positive")

        manipulated_cup_path = self._asset_path(
            manipulated_cup_path, "objects/google_mug/model.obj"
        )
        static_cup_path = self._asset_path(
            static_cup_path, "objects/YCB_mug/textured.obj"
        )
        mug_tree_path = self._asset_path(
            mug_tree_path, "objects/mug_tree/mug_tree.obj"
        )
        initial_grasp_path = self._asset_path(
            initial_grasp_path, "objects/google_mug/grasp_pose.yaml"
        )
        # Accept legacy background paths without loading the reconstructed scene.
        del env_mesh_path
        self.manipulated_cup_path = str(manipulated_cup_path)
        self.static_cup_path = str(static_cup_path)
        self.mug_tree_path = str(mug_tree_path)
        self.initial_grasp_path = str(initial_grasp_path)

        self._sample_visual_randomization(
            randomize_lighting=randomize_lighting,
            randomize_image_noise=randomize_image_noise,
            randomize_camera_intrinsic=randomize_camera_intrinsic,
            randomize_campose=randomize_campose,
            randomize_fisheye_cam=randomize_fisheye_cam,
            cam_xyz_jit=cam_xyz_jit,
            cam_eul_jit=cam_eul_jit,
            fisheye_eyz_jit=fisheye_eyz_jit,
            fisheye_eul_jit=fisheye_eul_jit,
            agentview_focal_scale_range=agentview_focal_scale_range,
            agentview_principal_jit_px=agentview_principal_jit_px,
            eye_focal_scale_range=eye_focal_scale_range,
            eye_principal_jit_px=eye_principal_jit_px,
        )

        mesh_paths = (manipulated_cup_path, static_cup_path, mug_tree_path)
        manipulated_mesh, static_mesh, rack_mesh = (
            load_newton_mesh(path, load_texture=True) for path in mesh_paths
        )
        collision_meshes = tuple(
            load_coacd_convex_meshes(
                path,
                threshold=coacd_threshold,
                preprocess_resolution=coacd_preprocess_resolution,
            )
            for path in mesh_paths
        )
        manipulated_collision_meshes, static_collision_meshes, rack_collision_meshes = (
            collision_meshes
        )
        grasp = load_grasp_pose(initial_grasp_path)
        self.pregrasp_finger_position = float(
            np.clip(0.5 * grasp["pregrasp_opening"], 0.0, PANDA_OPEN_POSITION)
        )

        robot_builder = self.build_franka(robot_base_pos=self.offset)
        self._robot_visual_geometry_cache = {}
        self._skybox_mesh_templates = {}
        for shape_id, body_id in enumerate(robot_builder.shape_body):
            if body_id in self.robot_gripper_body_indices and (
                robot_builder.shape_flags[shape_id]
                & newton.ShapeFlags.COLLIDE_SHAPES
            ):
                robot_builder.shape_gap[shape_id] = 0.001

        robot_visual_link_ids = [
            robot_builder.shape_body[shape_id]
            for shape_id in range(robot_builder.shape_count)
            if robot_builder.shape_flags[shape_id] & newton.ShapeFlags.VISIBLE
        ]
        robot_texture_cfgs = []
        for world_id in range(self.world_count):
            cfg = None
            if randomize_robot_texture:
                cfg = self.robotTextureDRs[world_id].sample_robot_textures(
                    robot_visual_link_ids,
                    patterns=robot_texture_patterns,
                    texture_size=robot_texture_size,
                    per_link=robot_texture_per_link,
                    specular_range=robot_texture_specular_range,
                    original_texture_prob=robot_original_texture_prob,
                )
            robot_texture_cfgs.append(cfg)

        base_pos = np.asarray(cluster_offset, dtype=np.float32)
        base_quat = Rotation.from_euler(
            "xyz", (0.0, 0.0, z_axis_rotation)
        ).as_quat().astype(np.float32)
        cluster_positions = []
        cluster_quaternions = []
        ground_heights = []
        for world_id in range(self.world_count):
            if randomize_cluster_pose:
                position, quaternion = self.clusterPoseDRs[
                    world_id
                ].sample_SE3_randomization(
                    base_pos,
                    base_quat,
                    cluster_x_jit,
                    cluster_y_jit,
                    cluster_z_jit,
                    None,
                    None,
                    cluster_z_eul_jit,
                )
            else:
                position, quaternion = base_pos.copy(), base_quat.copy()
            cluster_positions.append(np.asarray(position, dtype=np.float32))
            cluster_quaternions.append(np.asarray(quaternion, dtype=np.float32))
            if randomize_plane_height:
                ground_pos = self.collplaneDRs[world_id].sample_pos_randomization(
                    (0.0, 0.0, 0.0), z_jitter_range=plane_height_jit
                )
                ground_heights.append(float(ground_pos[2]))
            else:
                ground_heights.append(0.0)
        self.cluster_positions = np.stack(cluster_positions)
        self.cluster_quaternions = np.stack(cluster_quaternions)
        self.ground_heights = np.asarray(ground_heights, dtype=np.float32)

        rack_vertices = np.asarray(rack_mesh.vertices, dtype=np.float32)
        rack_bounds = np.stack(
            [rack_vertices.min(axis=0), rack_vertices.max(axis=0)]
        )
        rack_center_local = rack_bounds.mean(axis=0)

        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        object_local_indices = []
        rack_local_indices = []
        static_local_indices = []
        initial_cup_positions = []
        grasp_local_rotations = []
        grasp_local_positions = []
        cup_approach_directions = []
        pregrasp_directions = []
        self.object_shape_indices = {
            "mug_tree": [],
            "static_cup": [],
            "manipulated_cup": [],
        }
        ground_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu=0.6,
            mu_torsional=0.0005,
            mu_rolling=0.000011,
            is_visible=False,
        )
        object_density = 500.0
        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            has_shape_collision=False,
            has_particle_collision=False,
            collision_group=0,
            is_visible=True,
        )
        collision_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu=0.5,
            mu_torsional=0.0005,
            mu_rolling=0.000011,
            margin=0.0,
            gap=0.001,
            restitution=0.0,
            is_visible=False,
        )

        for world_id in range(self.world_count):
            scene.begin_world()
            world_body_start = scene.body_count
            robot_shape_start = scene.shape_count
            scene.add_builder(robot_builder)
            self.add_world_cameras(scene, world_id, world_body_start)
            world_gripper_shapes = [
                robot_shape_start + shape_id
                for shape_id, body_id in enumerate(robot_builder.shape_body)
                if body_id in self.robot_gripper_body_indices
                and robot_builder.shape_flags[shape_id]
                & newton.ShapeFlags.COLLIDE_SHAPES
            ]
            texture_cfg = robot_texture_cfgs[world_id]
            if texture_cfg is not None and texture_cfg["applied"]:
                self._apply_robot_textures_to_builder(
                    scene, robot_builder, robot_shape_start, texture_cfg
                )
            if randomize_skybox:
                self._add_randomized_skybox(
                    scene,
                    world_id,
                    skybox_texture_patterns,
                    skybox_texture_size,
                )
            self._add_table(
                scene, world_id, randomize_table_texture,
                table_texture_patterns, table_texture_size,
            )

            position = cluster_positions[world_id]
            quaternion = cluster_quaternions[world_id]
            transform = wp.transform(wp.vec3(*position), wp.quat(*quaternion))
            rotation = Rotation.from_quat(quaternion)
            rack_color = static_color = manipulated_color = (1.0, 1.0, 1.0)
            if randomize_object_color:
                randomizer = self.objectColorDRs[world_id]
                rack_color = randomizer.sample_color(
                    (0.55, 0.34, 0.18),
                    mode=object_color_mode,
                    strength=object_color_strength,
                )
                static_color = randomizer.sample_color(
                    (0.78, 0.78, 0.78),
                    mode=object_color_mode,
                    strength=object_color_strength,
                )
                manipulated_color = randomizer.sample_color(
                    (0.85, 0.85, 0.85),
                    mode=object_color_mode,
                    strength=object_color_strength,
                )

            rack_body, rack_shape = _add_coacd_object(
                scene,
                transform=transform,
                label="mug_tree",
                visual_mesh=rack_mesh,
                collision_meshes=rack_collision_meshes,
                visual_cfg=visual_cfg,
                collision_cfg=collision_cfg,
                color=tuple(map(float, rack_color)),
                density=object_density,
            )
            rack_local_indices.append(rack_body - world_body_start)
            self.object_shape_indices["mug_tree"].append(rack_shape)

            static_body, static_shape = _add_coacd_object(
                scene,
                transform=transform,
                label="static_cup",
                visual_mesh=static_mesh,
                collision_meshes=static_collision_meshes,
                visual_cfg=visual_cfg,
                collision_cfg=collision_cfg,
                color=tuple(map(float, static_color)),
                density=object_density,
            )
            static_local_indices.append(static_body - world_body_start)
            self.object_shape_indices["static_cup"].append(static_shape)

            object_body, object_shape = _add_coacd_object(
                scene,
                transform=transform,
                label="manipulated_cup",
                visual_mesh=manipulated_mesh,
                collision_meshes=manipulated_collision_meshes,
                visual_cfg=visual_cfg,
                collision_cfg=collision_cfg,
                color=tuple(map(float, manipulated_color)),
                density=object_density,
            )
            object_local_indices.append(object_body - world_body_start)
            initial_cup_positions.append(position)
            self.object_shape_indices["manipulated_cup"].append(object_shape)

            grasp_local = np.asarray(grasp["t"], dtype=np.float32)
            grasp_world = position + rotation.apply(grasp_local)
            rack_center = position + rotation.apply(rack_center_local)
            radial = grasp_world - rack_center
            radial[2] = 0.0
            if np.linalg.norm(radial) < 1.0e-6:
                radial = rotation.apply(np.asarray([1.0, 0.0, 0.0]))
            radial /= np.linalg.norm(radial)
            pregrasp = grasp_world - position
            pregrasp /= max(np.linalg.norm(pregrasp), 1.0e-6)
            cup_approach = (
                self.cup_radial_blend * radial
                + (1.0 - self.cup_radial_blend) * pregrasp
            )
            cup_approach /= max(np.linalg.norm(cup_approach), 1.0e-6)

            grasp_local_positions.append(wp.vec3(*grasp_local))
            grasp_local_rotations.append(
                np.asarray(grasp["quat"], dtype=np.float32)
            )
            cup_approach_directions.append(cup_approach)
            pregrasp_directions.append(pregrasp)

            ground_shape = scene.add_ground_plane(
                height=ground_heights[world_id],
                cfg=ground_cfg,
                color=None,
                label="ground",
            )
            for shape_id in world_gripper_shapes:
                scene.add_shape_collision_filter_pair(shape_id, ground_shape)
            scene.end_world()

        self.object_body_index = int(object_local_indices[0])
        self.rack_body_index = int(rack_local_indices[0])
        self.static_cup_body_index = int(static_local_indices[0])
        for indices, name in (
            (object_local_indices, "manipulated cup"),
            (rack_local_indices, "mug tree"),
            (static_local_indices, "static cup"),
        ):
            if len(set(indices)) != 1:
                raise RuntimeError(f"World body layouts differ for {name}")
        self.grasp_local_positions = wp.array(
            grasp_local_positions, dtype=wp.vec3, device=self.device
        )
        self.grasp_local_position = grasp_local_positions[0]
        self.grasp_local_rotations = wp.array(
            grasp_local_rotations, dtype=wp.vec4, device=self.device
        )
        self.cup_approach_directions = wp.array(
            cup_approach_directions, dtype=wp.vec3, device=self.device
        )
        self.pregrasp_directions = wp.array(
            pregrasp_directions, dtype=wp.vec3, device=self.device
        )
        self.initial_obj_pos = np.asarray(initial_cup_positions, dtype=np.float32)

        self.finalize(robot_builder, scene)
        self.scene_settle_result = self.wait_for_scene_stability(
            max_steps=self.settle_max_steps
        )
        wp.copy(self.task_init_body_q, self.state_0.body_q)
        body_q = self.state_0.body_q.numpy()
        self.initial_obj_pos = np.asarray(
            [
                body_q[
                    world_id * self.num_bodies_per_world
                    + self.object_body_index,
                    :3,
                ]
                for world_id in range(self.world_count)
            ],
            dtype=np.float32,
        )
        rack_indices = (
            np.arange(self.world_count) * self.num_bodies_per_world + self.rack_body_index
        )
        self.initial_rack_pose = body_q[rack_indices].copy()
        self.initial_rack_pos = self.initial_rack_pose[:, :3]
        self.policy_success_frames = np.zeros(self.world_count, dtype=int)
        self.initial_cup_rack_distance = np.linalg.norm(
            self.initial_obj_pos - self.initial_rack_pos, axis=1
        )
        self.mug_tree = self.rack_body_index
        self.static_cup = self.static_cup_body_index
        self.manipulated_cup_id = self.object_body_index
        if self.viewer is not None:
            self.viewer.set_camera(wp.vec3(1.0, -1.0, 0.75), -25.0, 135.0)
        if self.verbose:
            print(
                f"[Newton init] CupOnRack ready in "
                f"{time.perf_counter() - init_start:.2f}s "
                f"(worlds={self.world_count}, "
                f"settle_steps={self.scene_settle_result['steps_run']})"
            )

    def get_task_object_velocities(self, world_id=None):
        """Return linear/angular velocities for every task object."""
        if world_id is None:
            world_ids = range(self.world_count)
        else:
            world_id = int(world_id)
            if not 0 <= world_id < self.world_count:
                raise IndexError(
                    f"world_id must be in [0, {self.world_count})"
                )
            world_ids = (world_id,)

        body_qd = self.state_0.body_qd.numpy()
        body_inv_mass = self.model.body_inv_mass.numpy()
        objects = (
            ("mug_tree", self.rack_body_index),
            ("static_cup", self.static_cup_body_index),
            ("manipulated_cup", self.object_body_index),
        )
        report = []
        for current_world_id in world_ids:
            body_start = current_world_id * self.num_bodies_per_world
            for name, local_body_index in objects:
                body_id = body_start + local_body_index
                velocity = np.asarray(body_qd[body_id], dtype=np.float64)
                linear = velocity[:3]
                angular = velocity[3:]
                report.append(
                    {
                        "world_id": current_world_id,
                        "name": name,
                        "movable": bool(body_inv_mass[body_id] > 0.0),
                        "linear_velocity": linear.copy(),
                        "angular_velocity": angular.copy(),
                        "linear_speed": float(np.linalg.norm(linear)),
                        "angular_speed": float(np.linalg.norm(angular)),
                    }
                )
        return report

    def wait_for_scene_stability(
        self,
        max_steps=None,
        *,
        linear_velocity_threshold=None,
        angular_velocity_threshold=None,
        consecutive_steps=None,
        print_velocities=False,
        raise_on_timeout=True,
    ):
        """Advance physics until every movable task object stays below limits.

        ``max_steps`` is a hard upper bound, not a fixed settling duration.
        The method returns as soon as all movable task objects remain below
        both velocity thresholds for ``consecutive_steps`` frames.
        """
        max_steps = (
            self.settle_max_steps if max_steps is None else int(max_steps)
        )
        linear_threshold = (
            self.settle_linear_velocity_threshold
            if linear_velocity_threshold is None
            else float(linear_velocity_threshold)
        )
        angular_threshold = (
            self.settle_angular_velocity_threshold
            if angular_velocity_threshold is None
            else float(angular_velocity_threshold)
        )
        required_stable_steps = (
            self.settle_consecutive_steps
            if consecutive_steps is None
            else int(consecutive_steps)
        )
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if linear_threshold < 0.0 or angular_threshold < 0.0:
            raise ValueError("velocity thresholds must be non-negative")
        if required_stable_steps < 1:
            raise ValueError("consecutive_steps must be positive")
        if max_steps < required_stable_steps:
            raise ValueError(
                "max_steps must be at least consecutive_steps so stability "
                "can be established"
            )

        stable_steps = 0
        report = self.get_task_object_velocities()
        steps_run = 0
        for steps_run in range(1, max_steps + 1):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
            wp.synchronize_device(self.device)
            report = self.get_task_object_velocities()
            movable = [item for item in report if item["movable"]]
            below_limits = all(
                item["linear_speed"] <= linear_threshold
                and item["angular_speed"] <= angular_threshold
                for item in movable
            )
            stable_steps = stable_steps + 1 if below_limits else 0
            if stable_steps >= required_stable_steps:
                break

        stable = stable_steps >= required_stable_steps
        if print_velocities:
            for item in report:
                linear = np.array2string(
                    item["linear_velocity"], precision=6, suppress_small=True
                )
                angular = np.array2string(
                    item["angular_velocity"], precision=6, suppress_small=True
                )
                print(
                    f"[scene velocity] world={item['world_id']} "
                    f"object={item['name']} linear={linear} m/s "
                    f"|v|={item['linear_speed']:.6e} angular={angular} rad/s "
                    f"|w|={item['angular_speed']:.6e}"
                )

        if not stable:
            fast_objects = [
                f"world={item['world_id']}:{item['name']}"
                f"(|v|={item['linear_speed']:.3e}, "
                f"|w|={item['angular_speed']:.3e})"
                for item in report
                if item["movable"]
                and (
                    item["linear_speed"] > linear_threshold
                    or item["angular_speed"] > angular_threshold
                )
            ]
            message = (
                f"Scene did not stabilize within {max_steps} steps; "
                + (", ".join(fast_objects) or "stability window was not met")
            )
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            if raise_on_timeout:
                raise TimeoutError(message)

        return {
            "stable": stable,
            "steps_run": steps_run,
            "stable_steps": stable_steps,
            "velocities": report,
        }

    def setup_tasks(self):
        self.task_schedule = wp.array(
            list(CupOnRackTask), dtype=wp.int32, device=self.device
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
        self.gripper_state_target = wp.zeros(
            (self.world_count, PANDA_GRIPPER_DOF_COUNT),
            dtype=wp.float32,
            device=self.device,
        )
        self.gripper_target_interpolated = self.gripper_state_target

    def set_joint_targets(self):
        wp.launch(
            set_cup_on_rack_target_pose_kernel,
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
                self.grasp_local_rotations,
                self.cup_approach_directions,
                self.pregrasp_directions,
                self.safe_approach,
                self.safe_grasp_offset,
                self.extraction_distance,
                self.pregrasp_finger_position,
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
        wp.launch(
            apply_gripper_target_kernel,
            dim=self.world_count,
            inputs=[self.gripper_state_target],
            outputs=[joint_targets],
            device=self.device,
        )
        wp.launch(
            advance_cup_on_rack_task_kernel,
            dim=self.world_count,
            inputs=[
                self.task_time_soft_limits,
                self.state_0.body_q,
                self.num_bodies_per_world,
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
        task_index = int(self.task_idx.numpy()[0])
        self.state_idx = task_index
        new_state = TASK_NAMES[task_index]
        if new_state != self.state:
            self.state = new_state
            if self.verbose:
                print(f"state -> {self.state}")
        self.done = bool(np.all(self.task_done.numpy()))

    def get_object_poses(self, world_id=0):
        body_q = self.state_0.body_q.numpy()
        start = int(world_id) * self.num_bodies_per_world

        def pose(local_index):
            transform = body_q[start + local_index]
            return transform[:3].copy(), transform[3:7].copy()

        return {
            "mug_tree": pose(self.rack_body_index),
            "static_cup": pose(self.static_cup_body_index),
            "manipulated_cup": pose(self.object_body_index),
        }

    def is_successes(
        self,
        height_threshold=0.1,
        dist_threshold=0.1,
    ):
        """Return success per world for the remove-cup-from-tree task.

        Success matches the original PyBullet definition: the cup is above the
        absolute height threshold, is far enough from the mug-tree origin, and
        is currently in contact with the Panda.
        """
        body_q = self.state_0.body_q.numpy()
        starts = np.arange(self.world_count, dtype=np.int64)
        starts *= self.num_bodies_per_world
        cup_positions = body_q[starts + self.object_body_index, :3]
        rack_positions = body_q[starts + self.rack_body_index, :3]
        lifted = cup_positions[:, 2] > float(height_threshold)
        far_enough = (
            np.linalg.norm(cup_positions - rack_positions, axis=1)
            > float(dist_threshold)
        )
        grasped = self.get_robot_object_contact_mask(self.object_body_index)
        return lifted & far_enough & grasped

    def is_success(
        self,
        height_threshold=0.1,
        dist_threshold=0.1,
        world_id=0,
    ):
        return bool(
            self.is_successes(
                height_threshold=height_threshold,
                dist_threshold=dist_threshold,
            )[int(world_id)]
        )

    def _cup_contacts(self):
        self.solver.update_contacts(self.contacts, self.state_0)
        count = int(self.contacts.rigid_contact_count.numpy()[0])
        shape0 = self.contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:count]
        shape_body = self.model.shape_body.numpy()
        fingers = np.zeros((self.world_count, 2), dtype=bool)
        detached = np.ones(self.world_count, dtype=bool)
        active = self.solver.mjw_data.contact.efc_address.numpy()[:count, 0] >= 0
        for first, second, engaged in zip(shape0, shape1, active):
            if first < 0 or second < 0:
                continue
            bodies = int(shape_body[first]), int(shape_body[second])
            for cup, other in (bodies, bodies[::-1]):
                if cup < 0 or cup % self.num_bodies_per_world != self.object_body_index:
                    continue
                world = cup // self.num_bodies_per_world
                local = other - world * self.num_bodies_per_world
                if local in (self.rack_body_index, self.static_cup_body_index):
                    detached[world] = False
                for finger, index in enumerate(self.robot_gripper_body_indices[-2:]):
                    if local == index and engaged:
                        fingers[world, finger] = True
        return fingers, detached

    def _extraction_conditions(self):
        poses = self.state_0.body_q.numpy().reshape(
            self.world_count, self.num_bodies_per_world, 7
        )
        cup, rack = poses[:, self.object_body_index], poses[:, self.rack_body_index]
        rack_move = rack[:, :3] - self.initial_rack_pose[:, :3]
        relative_move = cup[:, :3] - self.initial_obj_pos - rack_move
        distance = np.linalg.norm(relative_move, axis=1)
        rack_distance = np.linalg.norm(rack_move, axis=1)
        dot = np.abs(np.sum(rack[:, 3:] * self.initial_rack_pose[:, 3:], axis=1))
        rack_rotation = np.rad2deg(2 * np.arccos(np.clip(dot, 0, 1)))
        fingers, detached = self._cup_contacts()
        mask = (distance >= 0.10) & (cup[:, 2] > 0.10)
        if getattr(self, "require_outward_extraction", False):
            mask &= (cup[:, 0] > rack[:, 0]) & (relative_move[:, 0] >= 0.10)
        mask &= (rack_distance <= 0.02) & (rack_rotation <= 10.0)
        metrics = dict(
            relative_displacement=distance.tolist(),
            relative_displacement_x=relative_move[:, 0].tolist(),
            cup_height=cup[:, 2].tolist(),
            finger_contacts=fingers.tolist(),
            detached=detached.tolist(),
            rack_displacement=rack_distance.tolist(),
            rack_rotation_deg=rack_rotation.tolist(),
        )
        return mask & fingers.all(axis=1) & detached, metrics

    def step_policy(self, actions, frame_count=1, active_mask=None):
        super().step_policy(actions, frame_count=frame_count, active_mask=active_mask)
        extracted, _ = self._extraction_conditions()
        frames = np.where(extracted, self.policy_success_frames + frame_count, 0)
        if active_mask is not None:
            frames = np.where(active_mask, frames, self.policy_success_frames)
        self.policy_success_frames = frames

    def get_policy_successes(self):
        return self.policy_success_frames >= max(1, round(0.5 * self.fps))


CupOnRackSimulation = CupOnRackSim
