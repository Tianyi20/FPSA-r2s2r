"""Standalone Newton scene construction for the assembly task.

This module intentionally has no dependency on Sim_PickUp. AssemblySim calls
this task-local builder while both task simulators inherit BaseSimulation
directly.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import newton

from ..Base_Simulation import PANDA_OPEN_POSITION
from ..VisualDR import DistractorDR
from .mesh_utils import load_grasp_pose, load_newton_mesh, load_newton_mesh_with_sdf


ASSEMBLY_JOINT_POSITIONS = [
    -0.0768761337796847,
    0.1692503838434554,
    -0.5782208367480097,
    -1.4272947420449444,
    0.055714113760170644,
    1.5859262946844102,
    0.0,
    PANDA_OPEN_POSITION,
    PANDA_OPEN_POSITION,
]
ASSEMBLY_BACKGROUND_ALBEDO = (1.0, 1.0, 1.0)


def build_assembly_scene(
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
    object_mass=0.85,
    object_friction=0.9,
    secondary_mass=0.2,
    secondary_friction=0.8,
    secondary_color=(0.90, 0.03, 0.03),
    gripper_hold_width=0.01,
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
    gripper_hold_width = float(gripper_hold_width)
    if not 0.0 <= gripper_hold_width <= PANDA_OPEN_POSITION:
        raise ValueError(
            f"gripper_hold_width must be in [0, {PANDA_OPEN_POSITION}]"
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
    robot_builder = self.build_franka(ASSEMBLY_JOINT_POSITIONS, robot_base_pos=self.offset)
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
    grasp_hold_widths = []
    ground_cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6, is_visible=False)
    for world_id in range(self.world_count):
        world_body_start = scene.body_count
        scene.begin_world() # Newton 会进入一个新的 World 上下文
        robot_shape_start = scene.shape_count
        scene.add_builder(robot_builder)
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
        grasp_hold_widths.append(gripper_hold_width)
        object_cfg = newton.ModelBuilder.ShapeConfig(
            density=(
                500.0
                if object_mass is None
                else float(object_mass) / max(float(object_mesh.mass), 1.0e-12)
            ),
            margin=0.0,
            gap=0.001,
            mu=float(object_friction),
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
            density=(
                400.0
                if secondary_mass is None
                else float(secondary_mass)
                / max(float(secondary_mesh.mass), 1.0e-12)
            ),
            margin=0.0,
            gap=0.001,
            mu=float(secondary_friction),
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
            protected_path_xy = (grasp_world_pos[:2],)
            effective_path_clearance = float(distractor_path_clearance)
            if secondary_world_center is not None:
                protected_path_xy = (
                    target_world_center[:2],
                    secondary_world_center[:2],
                )
                parent_radius_xy = float(
                    np.linalg.norm(0.5 * np.asarray(target_dims[:2]))
                )
                effective_path_clearance += parent_radius_xy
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
                protected_path_xy=protected_path_xy,
                path_clearance=effective_path_clearance,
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
    self.grasp_hold_widths = wp.array(
        grasp_hold_widths, dtype=wp.float32, device=self.device
    )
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
