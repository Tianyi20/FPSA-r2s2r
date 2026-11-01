"""Shared Newton/MuJoCo simulation, IK, rendering, and observation support."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import warp as wp

import newton
import newton.ik as ik
from newton.sensors import SensorCamera

if __package__ in (None, ""):
    from VisualDR import (
        ImgNoiseDR,
        IntrinsicDR,
        LightingDR,
        ObjectColorDR,
        PoseDR,
        TextureDR,
    )
    from src.mesh_utils import matrix_to_transform
else:
    from .VisualDR import (
        ImgNoiseDR,
        IntrinsicDR,
        LightingDR,
        ObjectColorDR,
        PoseDR,
        TextureDR,
    )
    from .src.mesh_utils import matrix_to_transform


PANDA_ARM_DOF_COUNT = 7
PANDA_GRIPPER_DOF_COUNT = 2
PANDA_OPEN_POSITION = 0.04
PANDA_DEFAULT_JOINT_POSITIONS = (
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
PANDA_MJCF_PATH = (
    Path(__file__).resolve().parents[3]
    / "data/franka_panda_menagerie/mjx_panda.xml"
)


@wp.kernel(enable_backward=False)
def fill_body_camera_transforms_kernel(
    body_q: wp.array[wp.transform],
    body_indices: wp.array[wp.int32],
    local_transforms: wp.array[wp.transform],
    output: wp.array[wp.transform],
):
    tid = wp.tid()
    output[tid] = body_q[body_indices[tid]] * local_transforms[tid]


@wp.kernel(enable_backward=False)
def pack_observation_state_kernel(
    body_q: wp.array[wp.transform],
    joint_q: wp.array[wp.float32],
    coords_per_world: int,
    num_bodies_per_world: int,
    ee_index: int,
    ee_local_transform: wp.transform,
    output: wp.array2d[wp.float32],
):
    """Pack only the low-dimensional state needed by the dataset writer."""
    tid = wp.tid()
    ee_tf = body_q[tid * num_bodies_per_world + ee_index] * ee_local_transform
    position = wp.transform_get_translation(ee_tf)
    rotation = wp.transform_get_rotation(ee_tf)
    output[tid, 0] = position[0]
    output[tid, 1] = position[1]
    output[tid, 2] = position[2]
    output[tid, 3] = rotation[0]
    output[tid, 4] = rotation[1]
    output[tid, 5] = rotation[2]
    output[tid, 6] = rotation[3]
    gripper_open = 0.0
    joint_start = tid * coords_per_world
    if 0.5 * (joint_q[joint_start + 7] + joint_q[joint_start + 8]) >= 0.8 * PANDA_OPEN_POSITION:
        gripper_open = 1.0
    output[tid, 7] = gripper_open


@wp.kernel(enable_backward=False)
def pack_action_kernel(
    positions: wp.array[wp.vec3],
    rotations: wp.array[wp.vec4],
    gripper_targets: wp.array2d[wp.float32],
    output: wp.array2d[wp.float32],
):
    """Pack pose and gripper targets into one host-transfer buffer."""
    tid = wp.tid()
    position = positions[tid]
    rotation = rotations[tid]
    output[tid, 0] = position[0]
    output[tid, 1] = position[1]
    output[tid, 2] = position[2]
    output[tid, 3] = rotation[0]
    output[tid, 4] = rotation[1]
    output[tid, 5] = rotation[2]
    output[tid, 6] = rotation[3]
    gripper_open = 0.0
    if gripper_targets[tid, 0] >= 0.8 * PANDA_OPEN_POSITION:
        gripper_open = 1.0
    output[tid, 7] = gripper_open


@wp.kernel(enable_backward=False)
def count_target_shape_pixels_kernel(
    shape_indices: wp.array3d[wp.uint32],
    target_shape_mask: wp.array[wp.int32],
    pixel_counts: wp.array[wp.int32],
):
    view_id, row, column = wp.tid()
    shape_id = shape_indices[view_id, row, column]
    if shape_id < wp.uint32(wp.len(target_shape_mask)):
        index = wp.int32(shape_id)
        if target_shape_mask[index] != 0:
            wp.atomic_add(pixel_counts, view_id, 1)


@wp.kernel(enable_backward=False)
def count_robot_object_contacts_kernel(
    rigid_contact_count: wp.array[wp.int32],
    rigid_contact_shape0: wp.array[wp.int32],
    rigid_contact_shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    robot_body_count: int,
    object_body_index: int,
    num_bodies_per_world: int,
    contact_counts: wp.array[wp.int32],
):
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

    world0 = body0 / num_bodies_per_world
    world1 = body1 / num_bodies_per_world
    if world0 != world1:
        return
    local0 = body0 % num_bodies_per_world
    local1 = body1 % num_bodies_per_world
    object_robot_pair = (
        local0 == object_body_index
        and local1 >= 0
        and local1 < robot_body_count
    ) or (
        local1 == object_body_index
        and local0 >= 0
        and local0 < robot_body_count
    )
    if object_robot_pair:
        wp.atomic_add(contact_counts, world0, 1)


class BaseSimulation:
    """Base class following the control/simulate/render split of the MuJoCo example."""

    collect_eye_in_hand_by_default = True

    def __init__(
        self,
        viewer=None,
        *,
        joint_positions,
        world_count=1,
        fps=60,
        sim_substeps=10,
        seed=42,
        world_seeds=None,
        device=None,
        verbose=True,
        use_cuda_graph=True,
        randomize_initial_ee_pose=True,
        offset=(0.0, 0.0, 0.0),
        initial_ee_x_jit=0.04,
        initial_ee_y_jit=0.05,
        initial_ee_z_jit=0.05,
        initial_ee_eul_jit=0.12,
        initial_ee_z_offset=0.0,
        newton_light_exposure=3.0,
        status_check_interval=None,
        collision_max_triangle_pairs=None,
        viewer_world_limit=16,
        trajectory_quality_max_position_step=0.05,
        trajectory_quality_max_rotation_step_deg=10.0,
        trajectory_quality_max_following_position_error=0.05,
        trajectory_quality_max_following_rotation_error_deg=10.0,
        trajectory_quality_quaternion_norm_tolerance=0.05,
        trajectory_quality_min_target_pixels=1,
        **_legacy,
    ):
        self.viewer = viewer
        initial_joint_positions = np.asarray(joint_positions, dtype=np.float32)
        if initial_joint_positions.shape != (
            PANDA_ARM_DOF_COUNT + PANDA_GRIPPER_DOF_COUNT,
        ):
            raise ValueError(
                "joint_positions must contain seven Panda arm joints and two "
                "finger joints"
            )
        if not np.all(np.isfinite(initial_joint_positions)):
            raise ValueError("joint_positions must contain only finite values")
        self.initial_joint_positions = initial_joint_positions.copy()
        self.world_count = int(world_count)
        self.fps = int(fps)
        self.sim_substeps = int(sim_substeps)
        if self.world_count < 1:
            raise ValueError("world_count must be positive")
        if self.fps < 1:
            raise ValueError("fps must be positive")
        if self.sim_substeps < 1:
            raise ValueError("sim_substeps must be positive")
        self.frame_dt = 1.0 / self.fps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.seed = int(seed)
        if world_seeds is None:
            self.world_seeds = [self.seed + world_id for world_id in range(self.world_count)]
        else:
            self.world_seeds = [int(value) for value in world_seeds]
            if len(self.world_seeds) != self.world_count:
                raise ValueError(
                    f"world_seeds must contain one seed per world: "
                    f"expected {self.world_count}, got {len(self.world_seeds)}"
                )
        if len(set(self.world_seeds)) != len(self.world_seeds):
            raise ValueError("Every Newton world must have a distinct randomization seed")
        self.rng = np.random.default_rng(self.seed)
        # This simulation intentionally targets Newton/MuJoCo on CUDA only.  Do
        # not silently fall back to CPU: it hides CUDA setup problems and can
        # produce a simulation with very different performance characteristics.
        requested_device = "cuda:0" if device is None else device
        self.device = wp.get_device(requested_device)
        if not self.device.is_cuda:
            raise RuntimeError(
                f"sim_newton_world requires a CUDA device, got {self.device}. "
                "Run it in the newton environment on a CUDA-capable machine."
            )
        self.verbose = bool(verbose)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.randomize_initial_ee_pose = bool(randomize_initial_ee_pose)
        self.offset = np.asarray(offset, dtype=np.float32).reshape(3)
        self.initial_ee_x_jit = float(initial_ee_x_jit)
        self.initial_ee_y_jit = float(initial_ee_y_jit)
        self.initial_ee_z_jit = float(initial_ee_z_jit)
        self.initial_ee_eul_jit = float(initial_ee_eul_jit)
        self.initial_ee_z_offset = float(initial_ee_z_offset)
        if not np.isfinite(self.initial_ee_z_offset):
            raise ValueError("initial_ee_z_offset must be finite")
        self.newton_light_exposure = float(newton_light_exposure)
        if not np.isfinite(self.newton_light_exposure) or self.newton_light_exposure <= 0.0:
            raise ValueError("newton_light_exposure must be finite and positive")
        self.status_check_interval = max(
            1,
            int(self.fps if status_check_interval is None else status_check_interval),
        )
        self.collision_max_triangle_pairs = int(
            max(1_000_000, 2048 * self.world_count)
            if collision_max_triangle_pairs is None
            else collision_max_triangle_pairs
        )
        if self.collision_max_triangle_pairs < 1:
            raise ValueError("collision_max_triangle_pairs must be positive")
        self.viewer_world_limit = None if viewer_world_limit is None else max(1, int(viewer_world_limit))
        self.trajectory_quality_thresholds = {
            "max_position_step": float(trajectory_quality_max_position_step),
            "max_rotation_step_deg": float(
                trajectory_quality_max_rotation_step_deg
            ),
            "max_following_position_error": float(
                trajectory_quality_max_following_position_error
            ),
            "max_following_rotation_error_deg": float(
                trajectory_quality_max_following_rotation_error_deg
            ),
            "quaternion_norm_tolerance": float(
                trajectory_quality_quaternion_norm_tolerance
            ),
            "min_target_pixels": int(trajectory_quality_min_target_pixels),
        }
        for name, value in self.trajectory_quality_thresholds.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"trajectory quality threshold {name} must be finite and positive"
                )
        self.collide_substeps = True
        self.sim_time = 0.0
        self.episode_steps = 0
        self.done = False
        self.start_time = None
        self.graph = None
        self.graph_ik = None
        self._init_domain_randomizers()
        self._init_camera_model()

    def _init_domain_randomizers(self):
        offsets = {
            "lighting": 101,
            "agent_image": 211,
            "eye_image": 307,
            "camera_pose": 401,
            "fisheye_pose": 503,
            "object_color": 601,
            "robot_texture": 701,
            "skybox_texture": 751,
            "camera_intrinsic": 809,
            "initial_ee_pose": 907,
        }
        self.world_randomization_seeds = [
            {name: world_seed + offset for name, offset in offsets.items()}
            for world_seed in self.world_seeds
        ]
        self.lightingDRs = [LightingDR(seed=seeds["lighting"]) for seeds in self.world_randomization_seeds]
        self.agentviewImgDRs = [
            ImgNoiseDR(seed=seeds["agent_image"], camera_name=f"agentview_{world_id}")
            for world_id, seeds in enumerate(self.world_randomization_seeds)
        ]
        self.eyeImgDRs = [
            ImgNoiseDR(seed=seeds["eye_image"], camera_name=f"eye_in_hand_{world_id}")
            for world_id, seeds in enumerate(self.world_randomization_seeds)
        ]
        self.camposeDRs = [PoseDR(seed=seeds["camera_pose"]) for seeds in self.world_randomization_seeds]
        self.fisheyeCamDRs = [PoseDR(seed=seeds["fisheye_pose"]) for seeds in self.world_randomization_seeds]
        self.objectColorDRs = [ObjectColorDR(seed=seeds["object_color"]) for seeds in self.world_randomization_seeds]
        self.robotTextureDRs = [TextureDR(seed=seeds["robot_texture"]) for seeds in self.world_randomization_seeds]
        self.skyboxTextureDRs = [TextureDR(seed=seeds["skybox_texture"]) for seeds in self.world_randomization_seeds]
        self.camIntrinsicDRs = [IntrinsicDR(seed=seeds["camera_intrinsic"]) for seeds in self.world_randomization_seeds]
        self.initialEePoseDRs = [PoseDR(seed=seeds["initial_ee_pose"]) for seeds in self.world_randomization_seeds]
        # World-zero aliases preserve the old single-world API.
        self.lightingDR = self.lightingDRs[0]
        self.agentviewImgDR = self.agentviewImgDRs[0]
        self.eyeImgDR = self.eyeImgDRs[0]
        self.camposeDR = self.camposeDRs[0]
        self.fisheyeCamDR = self.fisheyeCamDRs[0]
        self.objectColorDR = self.objectColorDRs[0]
        self.robotTextureDR = self.robotTextureDRs[0]
        self.skyboxTextureDR = self.skyboxTextureDRs[0]
        self.camIntrinsicDR = self.camIntrinsicDRs[0]
        self.initialEePoseDR = self.initialEePoseDRs[0]

    def _init_camera_model(self):
        self.agentview_width = 224
        self.agentview_height = 224
        self.agentview_base_intrinsic = np.asarray(
            [[161.4085, 0.0, 113.5782], [0.0, 287.1429, 113.4512], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.agentview_intrinsic = self.agentview_base_intrinsic.copy()
        self.agentview_intrinsics = [self.agentview_base_intrinsic.copy() for _ in range(self.world_count)]
        self.agentview_base_extrinsic_cam = np.asarray(
            [
                [-0.808, 0.3283, -0.4892, 0.8758],
                [0.5837, 0.3327, -0.7407, 0.6006],
                [-0.0804, -0.884, -0.4604, 0.4729],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.extrinsic_cam = self.agentview_base_extrinsic_cam.copy()
        self.extrinsic_cams = [self.agentview_base_extrinsic_cam.copy() for _ in range(self.world_count)]
        self.eye_obs_width = 224
        self.eye_obs_height = 224
        self.eye_base_K = np.asarray(
            [[242.78325327, 0.0, 316.28355305], [0.0, 243.37493553, 211.80725024], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.eye_K = self.eye_base_K.copy()
        self.eye_Ks = [self.eye_base_K.copy() for _ in range(self.world_count)]
        self.eye_D = np.asarray([-0.04749038, 0.01991722, -0.02552236, 0.0084535], dtype=np.float64)
        self.T_eye_base_parent_cam = np.asarray(
            [[0, -1, 0, 0.05054945], [1, 0, 0, -0.00619893], [0, 0, 1, 0.01294445], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        self.T_eye_parent_cam = self.T_eye_base_parent_cam.copy()
        self.T_eye_parent_cams = [self.T_eye_base_parent_cam.copy() for _ in range(self.world_count)]

    def _apply_robot_textures_to_builder(
        self, scene, robot_builder, shape_start, texture_cfg
    ):
        """Attach sampled textures to copied robot visual meshes."""
        specular = texture_cfg.get("specular")
        roughness = (
            None
            if specular is None
            else float(np.clip(1.0 - specular, 0.02, 1.0))
        )
        mesh_cache = {}
        for local_shape_id in range(robot_builder.shape_count):
            if not (
                robot_builder.shape_flags[local_shape_id]
                & newton.ShapeFlags.VISIBLE
            ):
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
                        denom = np.maximum(
                            projected.max(axis=0) - lower, 1.0e-6
                        )
                        uvs = (projected - lower) / denom
                    geometry = (
                        vertices,
                        np.asarray(source.indices, dtype=np.int32),
                        None
                        if source.normals is None
                        else np.asarray(source.normals, dtype=np.float32),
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

    def _add_randomized_skybox(
        self, scene, world_id, patterns, texture_size
    ):
        """Add the same randomized enclosure used by the Newton scenes."""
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
        for wall_id, (half_extents, position, randomize_texture) in enumerate(
            specs
        ):
            mesh_template = self._skybox_mesh_templates.get(half_extents)
            if mesh_template is None:
                mesh_template = newton.Mesh.create_box(
                    *half_extents, compute_inertia=False
                )
                self._skybox_mesh_templates[half_extents] = mesh_template
            mesh = mesh_template
            color = (0.0, 0.0, 0.0)
            if randomize_texture:
                mesh = mesh_template.copy()
                texture_cfg = self.skyboxTextureDRs[
                    world_id
                ].sample_procedural_texture(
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

    def build_franka(self, robot_base_pos=(0.0, 0.0, 0.0)):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_mjcf(
            PANDA_MJCF_PATH,
            xform=wp.transform(wp.vec3(*map(float, robot_base_pos)), wp.quat_identity()),
            floating=False,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
            collider_classes=("collision", ".*collision.*"),
            force_show_colliders=False,
        )
        builder.joint_q[:9] = self.initial_joint_positions.tolist()
        builder.joint_target_q[:9] = self.initial_joint_positions.tolist()
        builder.joint_target_mode[:9] = [newton.JointTargetMode.POSITION] * 9
        # Gripper drive parameters match example_ik_cube_stacking.py.
        builder.joint_target_ke[:9] = [4500, 4500, 3500, 3500, 2000, 2000, 2000, 2000, 2000]
        builder.joint_target_kd[:9] = [450, 450, 350, 350, 200, 200, 200, 400, 400]
        builder.joint_effort_limit[:9] = [87, 87, 87, 87, 12, 12, 12, 2500, 2500]
        builder.joint_armature[:9] = [0.3] * 4 + [0.11] * 3 + [0.15] * 2

        # Use MuJoCo's native gravity compensation. This mirrors
        # example_ik_cube_stacking.py and does not inject external joint forces.
        joint_gravcomp = builder.custom_attributes["mujoco:jnt_actgravcomp"]
        if joint_gravcomp.values is None:
            joint_gravcomp.values = {}
        for dof_index in range(PANDA_ARM_DOF_COUNT):
            joint_gravcomp.values[dof_index] = True

        body_gravcomp = builder.custom_attributes["mujoco:gravcomp"]
        if body_gravcomp.values is None:
            body_gravcomp.values = {}
        # Panda body 0 is the fixed link0. Compensate the moving arm, hand,
        # and fingers through MuJoCo's native body gravity compensation.
        for body_index in range(1, builder.body_count):
            body_gravcomp.values[body_index] = 1.0

        body_leaf_names = [label.rsplit("/", 1)[-1] for label in builder.body_label]
        self.robot_gripper_body_indices = tuple(
            index
            for index, name in enumerate(body_leaf_names)
            if name in {"hand", "left_finger", "right_finger"}
        )
        for shape_index, body_index in enumerate(builder.shape_body):
            if body_index not in self.robot_gripper_body_indices or not (
                builder.shape_flags[shape_index]
                & newton.ShapeFlags.COLLIDE_SHAPES
            ):
                continue
            # gripper lateral friction
            builder.shape_material_mu[shape_index] = 5.0
            # gripper torsional friction
            builder.shape_material_mu_torsional[shape_index] = 0.02
            # gripper rolling friction
            builder.shape_material_mu_rolling[shape_index] = 0.0004

        # The Panda MJCF authors its TCP as the non-colliding ``gripper`` site.
        # Read that transform from the model instead of hard-coding an offset.
        tcp_shape_indices = [
            index
            for index, (label, flags) in enumerate(
                zip(builder.shape_label, builder.shape_flags)
            )
            if label.rsplit("/", 1)[-1] == "gripper"
            and flags & newton.ShapeFlags.SITE
        ]
        if len(tcp_shape_indices) != 1:
            raise RuntimeError(
                f"Expected one Panda gripper TCP site, found {len(tcp_shape_indices)}"
            )
        tcp_shape_index = tcp_shape_indices[0]
        self.robot_tcp_body_index = builder.shape_body[tcp_shape_index]
        self.robot_tcp_local_transform = wp.transform(
            *builder.shape_transform[tcp_shape_index]
        )

        return builder

    def get_initial_robot_clearance_path(self, robot_builder):
        """Return the initial arm centerline and TCP before scene construction.

        Distractors are authored before the batched scene is finalized, so the
        collision pipeline cannot be queried while they are sampled.  Forward
        kinematics on the already-built single Panda gives us a conservative
        centerline for rejecting boxes that intersect the robot at reset.  The
        finalized model is retained and reused by :meth:`finalize`.
        """
        model_single = getattr(self, "model_single", None)
        if model_single is None:
            model_single = robot_builder.finalize(device=self.device)
            self.model_single = model_single

        state = model_single.state()
        newton.eval_fk(model_single, model_single.joint_q, model_single.joint_qd, state)
        body_q = state.body_q.numpy()

        # MJCF bodies 0..hand form the serial arm chain.  Finger bodies branch
        # after the hand and are covered by the path clearance around the TCP.
        chain_end = int(self.robot_tcp_body_index) + 1
        centerline = tuple(
            np.asarray(position[:2], dtype=np.float32)
            for position in body_q[:chain_end]
        )
        tcp_tf = (
            wp.transform(*body_q[self.robot_tcp_body_index])
            * self.robot_tcp_local_transform
        )
        tcp_position = np.asarray(
            wp.transform_get_translation(tcp_tf), dtype=np.float32
        )
        return centerline, tcp_position

    def finalize(self, robot_builder, scene_builder):
        """Create MuJoCo, collision, IK, viewer, and Warp camera state."""
        self.robot_body_count = robot_builder.body_count
        if getattr(self, "model_single", None) is None:
            self.model_single = robot_builder.finalize(device=self.device)
        self.model = scene_builder.finalize(device=self.device)
        self.num_bodies_per_world = self.model.body_count // self.world_count
        self.dofs_per_world = self.model.joint_dof_count // self.world_count
        self.coords_per_world = self.model.joint_coord_count // self.world_count
        self.configure_collision_model()

        # Tasks may provide a measured per-world contact budget.  Set it before
        # the collision pipeline and solver are constructed.
        contact_budget = getattr(self, "rigid_contact_max_per_world", None)
        if contact_budget is not None:
            self.model.rigid_contact_max = int(contact_budget) * self.world_count

        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            solver="newton",
            integrator="implicitfast",
            iterations=20,
            ls_iterations=100,
            nconmax=1000,
            njmax=2000,
            cone="elliptic",
            impratio=1000.0,
            use_mujoco_contacts=False,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        wp.copy(self.control.joint_target_q, self.model.joint_q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            rigid_contact_max=self.model.rigid_contact_max,
            max_triangle_pairs=self.collision_max_triangle_pairs,
        )
        self.contacts = self.collision_pipeline.contacts()
        self._setup_ik()
        self._randomize_and_cache_home_poses()
        self.setup_tasks()
        self._observation_state_buffer = wp.empty(
            (self.world_count, 8), dtype=wp.float32, device=self.device
        )
        self._action_buffer = wp.empty(
            (self.world_count, 8), dtype=wp.float32, device=self.device
        )
        self._policy_position_targets = wp.clone(self.home_positions)
        self._policy_rotation_targets = wp.clone(self.home_rotations)
        self._policy_gripper_targets = wp.full(
            (self.world_count, PANDA_GRIPPER_DOF_COUNT),
            PANDA_OPEN_POSITION,
            dtype=wp.float32,
            device=self.device,
        )
        self._policy_contact_counts = wp.zeros(
            self.world_count, dtype=wp.int32, device=self.device
        )
        self._policy_actions = np.concatenate(
            [
                self.home_positions.numpy(),
                self.home_rotations.numpy(),
                np.ones((self.world_count, 1), dtype=np.float32),
            ],
            axis=1,
        ).astype(np.float32, copy=False)
        self.reset_trajectory_quality()
        # Viewer/physics-only runs should not pay for two batched camera buffers
        # (roughly 400 MB at 1k x 224 x 224) or SensorCamera acceleration data.
        # Data collection initializes this lazily on the first image request.
        self.sensor_camera = None
        if self.viewer is not None:
            self.viewer.picking_enabled = False
            self.viewer.set_model(self.model)
            if self.viewer_world_limit is not None and self.world_count > self.viewer_world_limit:
                visible_worlds = set(range(self.viewer_world_limit))
                if getattr(self.viewer, "_visible_worlds", None) != visible_worlds:
                    self.viewer.set_visible_worlds(visible_worlds)
            if hasattr(self.viewer, "renderer"):
                self.viewer.set_world_offsets(wp.vec3(2.5, 2.5, 0.0))
        if self.use_cuda_graph:
            self.capture()

    def _setup_ik(self):
        self.ee_index = self.robot_tcp_body_index
        self.ee_local_transform = self.robot_tcp_local_transform
        body_q = self.state_0.body_q.numpy()
        ee_tf = wp.transform(*body_q[self.ee_index]) * self.ee_local_transform
        self.home_pos = wp.vec3(wp.transform_get_translation(ee_tf))
        self.home_rot = wp.quat(wp.transform_get_rotation(ee_tf))
        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_index,
            link_offset=wp.transform_get_translation(self.ee_local_transform),
            target_positions=wp.array([self.home_pos] * self.world_count, dtype=wp.vec3, device=self.device),
        )
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_index,
            link_offset_rotation=wp.transform_get_rotation(self.ee_local_transform),
            target_rotations=wp.array([self.home_rot[:4]] * self.world_count, dtype=wp.vec4, device=self.device),
        )
        self.obj_joint_limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.model_single.joint_limit_lower,
            joint_limit_upper=self.model_single.joint_limit_upper,
        )
        ik_dofs = self.model_single.joint_coord_count
        self.joint_q_ik = wp.clone(self.model.joint_q.reshape((self.world_count, -1))[:, :ik_dofs])
        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(
            model=self.model_single,
            n_problems=self.world_count,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

    def _randomize_and_cache_home_poses(self):
        """Solve the initial Z offset and optional SE(3) randomization.

        The previous Newton port only stored ``randomize_initial_ee_pose`` and
        never changed a joint.  Here the sampled targets are solved before the
        physics/IK CUDA graphs are captured, then the reached poses become the
        per-world HOME targets just as in ``sim_world.Base_Simulation``.
        """
        nominal_pos = np.asarray(self.home_pos, dtype=np.float32)
        nominal_pos[2] += self.initial_ee_z_offset
        nominal_quat = np.asarray(self.home_rot, dtype=np.float32)
        target_positions = []
        target_rotations = []
        for world_id in range(self.world_count):
            if self.randomize_initial_ee_pose:
                position, rotation = self.initialEePoseDRs[world_id].sample_SE3_randomization(
                    nominal_pos,
                    nominal_quat,
                    self.initial_ee_x_jit,
                    self.initial_ee_y_jit,
                    self.initial_ee_z_jit,
                    self.initial_ee_eul_jit,
                    self.initial_ee_eul_jit,
                    self.initial_ee_eul_jit,
                )
            else:
                position, rotation = nominal_pos.copy(), nominal_quat.copy()
            target_positions.append(position)
            target_rotations.append(rotation)

        target_positions_wp = wp.array(target_positions, dtype=wp.vec3, device=self.device)
        target_rotations_wp = wp.array(target_rotations, dtype=wp.vec4, device=self.device)
        needs_ik = self.randomize_initial_ee_pose or self.initial_ee_z_offset != 0.0
        if needs_ik:
            self.pos_obj.set_target_positions(target_positions_wp)
            self.rot_obj.set_target_rotations(target_rotations_wp)
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=max(48, self.ik_iters))

            state_joint_q = self.state_0.joint_q.reshape((self.world_count, -1))
            wp.copy(state_joint_q[:, : self.joint_q_ik.shape[1]], self.joint_q_ik)
            wp.copy(self.state_1.joint_q, self.state_0.joint_q)
            wp.copy(self.model.joint_q, self.state_0.joint_q)
            wp.copy(self.control.joint_target_q, self.state_0.joint_q)
            newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
            newton.eval_fk(self.model, self.state_1.joint_q, self.state_1.joint_qd, self.state_1)
            wp.synchronize_device(self.device)

        body_q = self.state_0.body_q.numpy()
        reached_positions = []
        reached_rotations = []
        for world_id in range(self.world_count):
            body_id = world_id * self.num_bodies_per_world + self.ee_index
            transform = wp.transform(*body_q[body_id]) * self.ee_local_transform
            reached_positions.append(np.asarray(wp.transform_get_translation(transform), dtype=np.float32))
            reached_rotations.append(np.asarray(wp.transform_get_rotation(transform), dtype=np.float32))
        self.home_positions = wp.array(reached_positions, dtype=wp.vec3, device=self.device)
        self.home_rotations = wp.array(reached_rotations, dtype=wp.vec4, device=self.device)
        self.home_pos = wp.vec3(*reached_positions[0])
        self.home_rot = wp.quat(*reached_rotations[0])
        self.pos_obj.set_target_positions(self.home_positions)
        self.rot_obj.set_target_rotations(self.home_rotations)

    def setup_tasks(self):
        raise NotImplementedError

    def configure_collision_model(self):
        """Task hook for collision-only model metadata before pipeline capture."""

    def set_joint_targets(self):
        raise NotImplementedError

    def refresh_status(self):
        """Optional, infrequent device-to-host task status update."""

    def capture(self):
        with wp.ScopedCapture(device=self.device) as capture:
            self.simulate()
        self.graph = capture.graph
        with wp.ScopedCapture(device=self.device) as capture:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)
        self.graph_ik = capture.graph

    def simulate(self):
        if not self.collide_substeps:
            self.collision_pipeline.collide(self.state_0, self.contacts)

        for _ in range(self.sim_substeps):
            if self.collide_substeps:
                self.collision_pipeline.collide(self.state_0, self.contacts)

            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.episode_steps == 1:
            self.start_time = time.perf_counter()
        self.set_joint_targets()
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self.episode_steps += 1
        if self.episode_steps == 1 or self.episode_steps % self.status_check_interval == 0:
            self.refresh_status()
        # if self.verbose and self.start_time is not None and self.episode_steps % self.fps == 0:
        #     elapsed = time.perf_counter() - self.start_time
        #     print(f"step={self.episode_steps} sim={self.sim_time:.2f}s wall={elapsed:.2f}s")
        tock = time.perf_counter()
        if self.verbose and self.episode_steps > 1:
            elapsed = tock - self.start_time
            print(
                f"Step {self.episode_steps} | "
                f"Time: {elapsed:.2f}s | "
                f"Sim time: {self.sim_time:.2f}s | "
                f"RT factor: {self.world_count * self.sim_time / elapsed:.2f}",
                end="\r",
                flush=True,
            )

    def apply_policy_actions(self, actions, active_mask=None):
        """Apply one batch of absolute TCP pose and gripper commands."""
        actions = np.asarray(actions, dtype=np.float32)
        expected_shape = (self.world_count, 8)
        if actions.shape != expected_shape:
            raise ValueError(
                f"actions must have shape {expected_shape}, got {actions.shape}"
            )
        if not np.all(np.isfinite(actions)):
            raise ValueError("actions must contain only finite values")

        if active_mask is None:
            active_mask = np.ones(self.world_count, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool)
            if active_mask.shape != (self.world_count,):
                raise ValueError(
                    f"active_mask must have shape ({self.world_count},), "
                    f"got {active_mask.shape}"
                )

        applied = self._policy_actions.copy()
        applied[active_mask] = actions[active_mask]
        quaternion_norms = np.linalg.norm(applied[:, 3:7], axis=1)
        if np.any(quaternion_norms < 1.0e-8):
            bad_worlds = np.flatnonzero(quaternion_norms < 1.0e-8).tolist()
            raise ValueError(f"zero-length policy quaternion in worlds {bad_worlds}")
        applied[:, 3:7] /= quaternion_norms[:, None]
        self._policy_actions = applied

        self._policy_position_targets.assign(applied[:, :3])
        self._policy_rotation_targets.assign(applied[:, 3:7])
        # Preserve the legacy PyBullet behavior: values in [0, 0.04] are
        # literal finger widths, while larger positive policy outputs saturate
        # at the fully-open Panda joint limit.
        widths = np.clip(
            applied[:, 7], 0.0, PANDA_OPEN_POSITION
        ).astype(np.float32)
        self._policy_gripper_targets.assign(
            np.repeat(widths[:, None], PANDA_GRIPPER_DOF_COUNT, axis=1)
        )

        self.pos_obj.set_target_positions(self._policy_position_targets)
        self.rot_obj.set_target_rotations(self._policy_rotation_targets)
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
            self._policy_gripper_targets,
        )

    def advance_policy_physics(self, frame_count=1):
        """Advance physics without invoking the expert state machine."""
        frame_count = int(frame_count)
        if frame_count < 1:
            raise ValueError("frame_count must be positive")
        for _ in range(frame_count):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        self.sim_time += frame_count * self.frame_dt
        self.episode_steps += frame_count

    def step_policy(self, actions, frame_count=1, active_mask=None):
        self.apply_policy_actions(actions, active_mask=active_mask)
        self.advance_policy_physics(frame_count=frame_count)

    def get_robot_object_contact_mask(self, object_body_index):
        """Return robot/object contact state for every parallel world."""
        self.collision_pipeline.collide(self.state_0, self.contacts)
        self._policy_contact_counts.zero_()
        wp.launch(
            count_robot_object_contacts_kernel,
            dim=self.contacts.rigid_contact_shape0.shape[0],
            inputs=[
                self.contacts.rigid_contact_count,
                self.contacts.rigid_contact_shape0,
                self.contacts.rigid_contact_shape1,
                self.model.shape_body,
                self.robot_body_count,
                int(object_body_index),
                self.num_bodies_per_world,
            ],
            outputs=[self._policy_contact_counts],
            device=self.device,
        )
        return self._policy_contact_counts.numpy() > 0

    def get_policy_successes(self):
        """Task hook used by the batched Gym environment."""
        return np.asarray(self.is_successes(), dtype=bool)
            
    def render(self):
        if self.viewer is None:
            return
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def get_ee_pose(self, world_id=0):
        body_q = self.state_0.body_q.numpy()
        body_id = int(world_id) * self.num_bodies_per_world + self.ee_index
        transform = wp.transform(*body_q[body_id]) * self.ee_local_transform
        return (
            np.asarray(wp.transform_get_translation(transform), dtype=np.float32),
            np.asarray(wp.transform_get_rotation(transform), dtype=np.float32),
        )

    @staticmethod
    def _fov_from_intrinsic(K, height):
        return 2.0 * math.atan(float(height) / (2.0 * float(K[1, 1])))

    def _setup_sensor_camera(self):
        self.sensor_camera = SensorCamera(self.model)
        # SensorCamera owns one shared light rig.  _render_with_world_lighting
        # switches that rig between world renders whenever lighting differs.
        light = self.lightingDR.light_cfg
        self._sensor_light_orientation_array = None
        self._sensor_light_shadow_array = None
        self._set_sensor_light(light)
        self.sensor_camera.default_render_config.enable_shadows = True
        self.sensor_camera.default_render_config.enable_textures = True
        self._sensor_light_cfgs = [randomizer.light_cfg for randomizer in self.lightingDRs]
        signatures = [self._light_signature(config) for config in self._sensor_light_cfgs]
        self._sensor_lighting_is_shared = all(
            signature == signatures[0] for signature in signatures[1:]
        )
        # SensorCamera accepts one ray bundle for a batched render.  Use the
        # per-world intrinsics directly whenever lighting already forces
        # per-world rendering.  Only the shared-light batched path needs one
        # nominal ray bundle plus an image-plane intrinsic remap.
        self.agent_render_intrinsic = (
            self.agentview_intrinsics[0].copy()
            if self.world_count == 1
            else self.agentview_base_intrinsic.copy()
        )
        self.eye_render_K = self.eye_Ks[0].copy() if self.world_count == 1 else self.eye_base_K.copy()
        self.agent_rays = None
        self.eye_rays = None
        self._agent_per_world_rays = None
        self._eye_per_world_rays = None
        if self._sensor_lighting_is_shared:
            self.agent_rays = SensorCamera.compute_camera_rays_pinhole_opencv(
                self.agentview_width,
                self.agentview_height,
                fx=float(self.agent_render_intrinsic[0, 0]),
                fy=float(self.agent_render_intrinsic[1, 1]),
                cx=float(self.agent_render_intrinsic[0, 2]),
                cy=float(self.agent_render_intrinsic[1, 2]),
                device=self.device,
            )
            self.eye_rays = SensorCamera.compute_camera_rays_fisheye_opencv(
                self.eye_obs_width,
                self.eye_obs_height,
                fx=float(self.eye_render_K[0, 0]),
                fy=float(self.eye_render_K[1, 1]),
                cx=float(self.eye_render_K[0, 2]),
                cy=float(self.eye_render_K[1, 2]),
                image_width=640.0,
                image_height=480.0,
                k1=float(self.eye_D[0]),
                k2=float(self.eye_D[1]),
                k3=float(self.eye_D[2]),
                k4=float(self.eye_D[3]),
                device=self.device,
            )
        else:
            # Reuse one bundle per camera.  At 224x224 each is about 1.15 MiB;
            # caching both bundles for every world would cost about 689 MiB for
            # a 300-world batch.  Warm generation is cheaper than the removed
            # CPU warpPerspective and adds no device-to-host transfer.
            self._agent_per_world_rays = wp.empty(
                (self.agentview_height, self.agentview_width, 1, 2),
                dtype=wp.vec3,
                device=self.device,
            )
            self._eye_per_world_rays = wp.empty(
                (self.eye_obs_height, self.eye_obs_width, 1, 2),
                dtype=wp.vec3,
                device=self.device,
            )
            # Compile/warm both ray kernels during camera setup rather than on
            # the first recorded frame.
            self._compute_agent_world_rays(0)
            self._compute_eye_world_rays(0)
        # Stored calibration matrices use OpenCV camera axes (+Z forward,
        # +Y down); SensorCamera rays use OpenGL axes (-Z forward, +Y up).
        cv_to_newton = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        self.agent_camera_transforms = wp.array(
            [matrix_to_transform(matrix @ cv_to_newton) for matrix in self.extrinsic_cams],
            dtype=wp.transform,
            device=self.device,
        )
        self.eye_camera_transforms = wp.empty(self.world_count, dtype=wp.transform, device=self.device)
        self.eye_body_indices = wp.array(
            [world * self.num_bodies_per_world + self.ee_index for world in range(self.world_count)],
            dtype=wp.int32,
            device=self.device,
        )
        self.eye_local_transforms = wp.array(
            [matrix_to_transform(matrix @ cv_to_newton) for matrix in self.T_eye_parent_cams],
            dtype=wp.transform,
            device=self.device,
        )
        if self._sensor_lighting_is_shared:
            self.agent_intrinsic_homographies = [
                self._intrinsic_homography(
                    self.agent_render_intrinsic,
                    intrinsic,
                    self.agentview_width,
                    self.agentview_height,
                )
                for intrinsic in self.agentview_intrinsics
            ]
            self.eye_intrinsic_homographies = [
                self._intrinsic_homography(
                    self.eye_render_K,
                    intrinsic,
                    self.eye_obs_width,
                    self.eye_obs_height,
                    calibration_size=(640.0, 480.0),
                )
                for intrinsic in self.eye_Ks
            ]
        else:
            # Intrinsics are already represented by the camera rays.
            self.agent_intrinsic_homographies = [None] * self.world_count
            self.eye_intrinsic_homographies = [None] * self.world_count
        self._lighting_luts = [
            self._build_lighting_lut(randomizer.light_cfg) for randomizer in self.lightingDRs
        ]
        self.agent_color = self.sensor_camera.allocate_image_color(
            self.world_count, self.agentview_width, self.agentview_height
        )
        self.eye_color = self.sensor_camera.allocate_image_color(
            self.world_count, self.eye_obs_width, self.eye_obs_height
        )
        self._sensor_world_indices = wp.array(
            np.arange(self.world_count, dtype=np.int32),
            dtype=wp.int32,
            device=self.device,
        )
        target_body_index = getattr(self, "object_body_index", None)
        if target_body_index is None:
            raise RuntimeError(
                "Tasks using camera collection must define object_body_index "
                "for target-visibility validation"
            )
        target_body_ids = np.arange(self.world_count, dtype=np.int32)
        target_body_ids *= self.num_bodies_per_world
        target_body_ids += int(target_body_index)
        shape_body = self.model.shape_body.numpy()
        target_shape_mask = np.isin(shape_body, target_body_ids).astype(np.int32)
        if any(not np.any(shape_body == body_id) for body_id in target_body_ids):
            raise RuntimeError("Every world must contain a target-object shape")
        self._target_shape_mask = wp.array(
            target_shape_mask, dtype=wp.int32, device=self.device
        )
        self._target_pixel_counts = wp.zeros(
            self.world_count, dtype=wp.int32, device=self.device
        )
        self._visibility_shape_images = {}

    def _compute_agent_world_rays(self, world_id):
        intrinsic = self.agentview_intrinsics[int(world_id)]
        return SensorCamera.compute_camera_rays_pinhole_opencv(
            self.agentview_width,
            self.agentview_height,
            fx=float(intrinsic[0, 0]),
            fy=float(intrinsic[1, 1]),
            cx=float(intrinsic[0, 2]),
            cy=float(intrinsic[1, 2]),
            out_rays=self._agent_per_world_rays,
            device=self.device,
        )

    def _compute_eye_world_rays(self, world_id):
        intrinsic = self.eye_Ks[int(world_id)]
        return SensorCamera.compute_camera_rays_fisheye_opencv(
            self.eye_obs_width,
            self.eye_obs_height,
            fx=float(intrinsic[0, 0]),
            fy=float(intrinsic[1, 1]),
            cx=float(intrinsic[0, 2]),
            cy=float(intrinsic[1, 2]),
            image_width=640.0,
            image_height=480.0,
            k1=float(self.eye_D[0]),
            k2=float(self.eye_D[1]),
            k3=float(self.eye_D[2]),
            k4=float(self.eye_D[3]),
            out_rays=self._eye_per_world_rays,
            device=self.device,
        )

    def _set_sensor_light(self, light_cfg):
        """Set one world's PyBullet-style light on the shared Newton renderer.

        PyBullet's ``lightDirection`` points from the shaded surface toward the
        light.  Newton stores the direction in which a directional light travels
        and computes its surface-to-light vector as ``-light_orientation``.
        Therefore the direction must be negated at this backend boundary.
        """
        direction = np.asarray(light_cfg["lightDirection"], dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-8:
            direction = np.asarray([0.0, -1.0, 0.8], dtype=np.float32)
            norm = float(np.linalg.norm(direction))
        direction /= norm
        newton_orientation = -direction
        cast_shadow = bool(light_cfg.get("enable_shadows", light_cfg.get("shadow", 1)))
        if self._sensor_light_orientation_array is not None:
            # create_default_light() allocates five new device arrays.  Lighting
            # changes per world, so update the two mutable values in-place once
            # the public API has initialized the renderer's light buffers.
            self._sensor_light_orientation_array.fill_(wp.vec3(*newton_orientation))
            self._sensor_light_shadow_array.fill_(cast_shadow)
            return
        self.sensor_camera.create_default_light(
            enable_shadows=cast_shadow,
            direction=wp.vec3(*newton_orientation),
        )
        render_context = getattr(self.sensor_camera, "_render_context", None)
        self._sensor_light_orientation_array = getattr(
            render_context, "_lights_orientation", None
        )
        self._sensor_light_shadow_array = getattr(
            render_context, "_lights_cast_shadow", None
        )
        if (
            self._sensor_light_orientation_array is None
            or self._sensor_light_shadow_array is None
        ):
            # Keep compatibility with future SensorCamera backends that do not
            # expose their currently initialized arrays.
            self._sensor_light_orientation_array = None
            self._sensor_light_shadow_array = None

    @staticmethod
    def _light_signature(light_cfg):
        """Fields natively consumed by Newton's directional-light renderer."""
        direction = np.asarray(light_cfg["lightDirection"], dtype=np.float64)
        norm = max(float(np.linalg.norm(direction)), 1.0e-12)
        direction = direction / norm
        shadows = bool(light_cfg.get("enable_shadows", light_cfg.get("shadow", 1)))
        return (*np.round(direction, decimals=7).tolist(), shadows)

    def _render_with_world_lighting(
        self,
        camera_transforms,
        camera_rays,
        color_image,
        *,
        world_ray_fn=None,
        shape_index_image=None,
    ):
        """Render cameras with the light sampled for their corresponding world.

        Newton's SensorCamera has a single shared light array.  When every world
        has the same light we keep the fast batched launch.  Otherwise each view
        is rendered with an explicit world index after switching the shared
        directional light, which preserves per-world direction and shadows.
        """
        light_cfgs = self._sensor_light_cfgs
        if self._sensor_lighting_is_shared:
            self._set_sensor_light(light_cfgs[0])
            self.sensor_camera.update(
                self.state_0,
                camera_transforms,
                camera_rays,
                color_image=color_image,
                shape_index_image=shape_index_image,
            )
            return

        for world_id, light_cfg in enumerate(light_cfgs):
            self._set_sensor_light(light_cfg)
            world_rays = world_ray_fn(world_id) if world_ray_fn is not None else camera_rays
            self.sensor_camera.update(
                self.state_0,
                camera_transforms[world_id : world_id + 1],
                world_rays,
                color_image=color_image[world_id : world_id + 1],
                shape_index_image=(
                    None
                    if shape_index_image is None
                    else shape_index_image[world_id : world_id + 1]
                ),
                world_indices=self._sensor_world_indices[world_id : world_id + 1],
                sync_deformables=world_id == 0,
            )

    def _pending_visibility_shape_image(self, camera_name, width, height):
        if self._trajectory_visibility_checked[camera_name]:
            return None
        key = (int(width), int(height))
        image = self._visibility_shape_images.get(key)
        if image is None:
            image = self.sensor_camera.allocate_image_shape_index(
                self.world_count, key[0], key[1]
            )
            self._visibility_shape_images[key] = image
        return image

    def _record_initial_target_visibility(self, camera_name, shape_index_image):
        if self._trajectory_visibility_checked[camera_name]:
            return
        self._target_pixel_counts.zero_()
        wp.launch(
            count_target_shape_pixels_kernel,
            dim=shape_index_image.shape,
            inputs=[
                shape_index_image,
                self._target_shape_mask,
                self._target_pixel_counts,
            ],
            device=self.device,
        )
        counts = self._target_pixel_counts.numpy().astype(np.int64, copy=True)
        self._trajectory_initial_target_pixels[camera_name] = counts
        self._trajectory_visibility_checked[camera_name] = True
        self._fail_trajectory_quality(
            f"target_not_visible_{camera_name}",
            counts
            < self.trajectory_quality_thresholds["min_target_pixels"],
        )
        if all(self._trajectory_visibility_checked.values()):
            self._visibility_shape_images.clear()

    def _apply_lighting_response(self, image, light_cfg):
        """Approximate PyBullet's light color/intensity in linear RGB.

        Newton currently exposes directional-light orientation and shadows but
        not PyBullet's light color or coefficient controls.  Applying their
        combined response before camera-noise DR preserves the episode-level
        illumination color/exposure variation without altering geometry.
        """
        light_color = np.asarray(light_cfg.get("lightColor", [1.0, 1.0, 1.0]), dtype=np.float32)
        ambient = float(light_cfg.get("lightAmbientCoeff", 0.55))
        diffuse = float(light_cfg.get("lightDiffuseCoeff", 0.75))
        # Newton's fixed hemispheric ambient term is substantially dimmer than
        # PyBullet's default ambient/diffuse pipeline.  The configured linear
        # exposure compensates that baseline before sampled coefficients/color.
        gain = self.newton_light_exposure * light_color * ((ambient + diffuse) / 1.30)
        gain = np.clip(gain, 0.05, 6.0)
        if np.allclose(gain, 1.0, atol=1.0e-7):
            return image
        linear = np.power(np.asarray(image, dtype=np.float32) / 255.0, 2.2)
        adjusted = np.power(np.clip(linear * gain.reshape(1, 1, 3), 0.0, 1.0), 1.0 / 2.2)
        return np.rint(adjusted * 255.0).astype(np.uint8)

    def _build_lighting_lut(self, light_cfg):
        """Precompute the fixed per-episode RGB response for uint8 frames."""
        ramp = np.arange(256, dtype=np.uint8)
        image = np.broadcast_to(ramp[:, None, None], (256, 1, 3))
        adjusted = self._apply_lighting_response(image, light_cfg)[:, 0, :]
        if np.array_equal(adjusted, np.repeat(ramp[:, None], 3, axis=1)):
            return None
        return adjusted

    @staticmethod
    def _apply_lighting_lut(image, lookup):
        if lookup is None:
            return image
        output = np.empty_like(image)
        for channel in range(3):
            output[..., channel] = lookup[:, channel][image[..., channel]]
        return output

    def _ensure_sensor_camera(self):
        if self.sensor_camera is None:
            self._setup_sensor_camera()

    @staticmethod
    def _unpack_color(packed, world_id=0):
        rgba = packed.numpy().view(np.uint8).reshape((*packed.shape, 4))
        return rgba[int(world_id), ..., :3].copy()

    @staticmethod
    def _unpack_color_batch(packed):
        """Transfer one rendered CUDA image batch to host RGB arrays."""
        rgba = packed.numpy().view(np.uint8).reshape((*packed.shape, 4))
        return rgba[..., :3].copy()

    @staticmethod
    def _apply_intrinsic_map(image, source_K, target_K, calibration_size=None):
        height, width = image.shape[:2]
        homography = BaseSimulation._intrinsic_homography(
            source_K,
            target_K,
            width,
            height,
            calibration_size=calibration_size,
        )
        return BaseSimulation._apply_homography(image, homography)

    @staticmethod
    def _intrinsic_homography(source_K, target_K, width, height, calibration_size=None):
        source = np.asarray(source_K, dtype=np.float64).copy()
        target = np.asarray(target_K, dtype=np.float64).copy()
        if calibration_size is not None:
            calibration_width, calibration_height = map(float, calibration_size)
            scale = np.diag([width / calibration_width, height / calibration_height, 1.0])
            source = scale @ source
            target = scale @ target
        homography = target @ np.linalg.inv(source)
        if np.allclose(homography, np.eye(3), atol=1.0e-7):
            return None
        return homography

    @staticmethod
    def _apply_homography(image, homography):
        if homography is None:
            return image
        height, width = image.shape[:2]
        return cv2.warpPerspective(
            image,
            homography,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    def get_agentview_images(self, *, refit_bvh=True):
        """Render every Newton world with its independently sampled light."""
        self._ensure_sensor_camera()
        if refit_bvh:
            self.model.bvh_refit_shapes(self.state_0)
        shape_index_image = self._pending_visibility_shape_image(
            "agentview", self.agentview_width, self.agentview_height
        )
        self._render_with_world_lighting(
            self.agent_camera_transforms,
            self.agent_rays,
            self.agent_color,
            world_ray_fn=self._compute_agent_world_rays,
            shape_index_image=shape_index_image,
        )
        if shape_index_image is not None:
            self._record_initial_target_visibility(
                "agentview", shape_index_image
            )
        images = self._unpack_color_batch(self.agent_color)
        return np.stack(
            [
                self.agentviewImgDRs[world_id].apply_image_noise(
                    self._apply_lighting_lut(
                        self._apply_homography(
                            image,
                            self.agent_intrinsic_homographies[world_id],
                        ),
                        self._lighting_luts[world_id],
                    )
                )
                for world_id, image in enumerate(images)
            ]
        )

    def get_agentview_image(self, world_id=0):
        return self.get_agentview_images()[int(world_id)]

    def get_eye_in_hand_images(self, *, refit_bvh=True):
        """Render every wrist camera with its world's sampled light."""
        self._ensure_sensor_camera()
        wp.launch(
            fill_body_camera_transforms_kernel,
            dim=self.world_count,
            inputs=[self.state_0.body_q, self.eye_body_indices, self.eye_local_transforms],
            outputs=[self.eye_camera_transforms],
            device=self.device,
        )
        if refit_bvh:
            self.model.bvh_refit_shapes(self.state_0)
        shape_index_image = self._pending_visibility_shape_image(
            "eye_in_hand", self.eye_obs_width, self.eye_obs_height
        )
        self._render_with_world_lighting(
            self.eye_camera_transforms,
            self.eye_rays,
            self.eye_color,
            world_ray_fn=self._compute_eye_world_rays,
            shape_index_image=shape_index_image,
        )
        if shape_index_image is not None:
            self._record_initial_target_visibility(
                "eye_in_hand", shape_index_image
            )
        images = self._unpack_color_batch(self.eye_color)
        return np.stack(
            [
                self.eyeImgDRs[world_id].apply_image_noise(
                    self._apply_lighting_lut(
                        self._apply_homography(
                            image,
                            self.eye_intrinsic_homographies[world_id],
                        ),
                        self._lighting_luts[world_id],
                    )
                )
                for world_id, image in enumerate(images)
            ]
        )

    def get_eye_in_hand_image(self, world_id=0):
        return self.get_eye_in_hand_images()[int(world_id)]

    @staticmethod
    def _quaternion_angle_degrees(lhs, rhs):
        """Return shortest-path quaternion angles and a per-row validity mask."""
        lhs = np.asarray(lhs, dtype=np.float64)
        rhs = np.asarray(rhs, dtype=np.float64)
        lhs_norm = np.linalg.norm(lhs, axis=-1)
        rhs_norm = np.linalg.norm(rhs, axis=-1)
        valid = (
            np.all(np.isfinite(lhs), axis=-1)
            & np.all(np.isfinite(rhs), axis=-1)
            & (lhs_norm > 1.0e-8)
            & (rhs_norm > 1.0e-8)
        )
        angles = np.full(lhs_norm.shape, np.inf, dtype=np.float64)
        if np.any(valid):
            dots = np.sum(lhs[valid] * rhs[valid], axis=-1) / (
                lhs_norm[valid] * rhs_norm[valid]
            )
            # q and -q encode the same orientation.
            dots = np.clip(np.abs(dots), 0.0, 1.0)
            angles[valid] = np.degrees(2.0 * np.arccos(dots))
        return angles, valid

    def reset_trajectory_quality(self):
        """Reset collection-time trajectory validation for every world."""
        self._trajectory_quality_valid = np.ones(self.world_count, dtype=bool)
        self._trajectory_quality_reasons = {
            name: np.zeros(self.world_count, dtype=bool)
            for name in (
                "non_finite_observation",
                "non_finite_action",
                "invalid_observation_quaternion",
                "invalid_action_quaternion",
                "action_position_jump",
                "action_rotation_jump",
                "action_following_position_error",
                "action_following_rotation_error",
                "target_not_visible_agentview",
                "target_not_visible_eye_in_hand",
            )
        }
        self._trajectory_quality_maxima = {
            name: np.zeros(self.world_count, dtype=np.float64)
            for name in (
                "position_step",
                "rotation_step_deg",
                "following_position_error",
                "following_rotation_error_deg",
            )
        }
        self._trajectory_previous_action = None
        self._trajectory_latest_observation = None
        self._trajectory_observation_pending = False
        self._trajectory_visibility_checked = {
            "agentview": False,
            "eye_in_hand": False,
        }
        self._trajectory_initial_target_pixels = {
            "agentview": np.full(self.world_count, -1, dtype=np.int64),
            "eye_in_hand": np.full(self.world_count, -1, dtype=np.int64),
        }

    def _fail_trajectory_quality(self, reason, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.world_count,):
            raise ValueError(
                f"trajectory quality mask must have shape ({self.world_count},)"
            )
        self._trajectory_quality_reasons[reason] |= mask
        self._trajectory_quality_valid[mask] = False

    def _record_trajectory_observation(self, lowdim):
        lowdim = np.asarray(lowdim, dtype=np.float64)
        if lowdim.shape != (self.world_count, 8):
            raise ValueError(
                f"trajectory observation must have shape ({self.world_count}, 8)"
            )
        finite = np.all(np.isfinite(lowdim), axis=1)
        quat_norm = np.linalg.norm(lowdim[:, 3:7], axis=1)
        quat_valid = finite & (
            np.abs(quat_norm - 1.0)
            <= self.trajectory_quality_thresholds["quaternion_norm_tolerance"]
        )
        self._fail_trajectory_quality("non_finite_observation", ~finite)
        self._fail_trajectory_quality(
            "invalid_observation_quaternion", finite & ~quat_valid
        )
        self._trajectory_latest_observation = lowdim.copy()
        self._trajectory_observation_pending = True

    def _record_trajectory_action(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.world_count, 8):
            raise ValueError(
                f"trajectory action must have shape ({self.world_count}, 8)"
            )
        finite = np.all(np.isfinite(actions), axis=1)
        quat_norm = np.linalg.norm(actions[:, 3:7], axis=1)
        quat_valid = finite & (
            np.abs(quat_norm - 1.0)
            <= self.trajectory_quality_thresholds["quaternion_norm_tolerance"]
        )
        self._fail_trajectory_quality("non_finite_action", ~finite)
        self._fail_trajectory_quality("invalid_action_quaternion", finite & ~quat_valid)

        previous = self._trajectory_previous_action
        if previous is not None:
            position_step = np.linalg.norm(actions[:, :3] - previous[:, :3], axis=1)
            rotation_step, rotation_valid = self._quaternion_angle_degrees(
                actions[:, 3:7], previous[:, 3:7]
            )
            finite_step = finite & np.all(np.isfinite(previous), axis=1)
            self._trajectory_quality_maxima["position_step"] = np.maximum(
                self._trajectory_quality_maxima["position_step"],
                np.where(finite_step, position_step, 0.0),
            )
            self._trajectory_quality_maxima["rotation_step_deg"] = np.maximum(
                self._trajectory_quality_maxima["rotation_step_deg"],
                np.where(rotation_valid, rotation_step, 0.0),
            )
            self._fail_trajectory_quality(
                "action_position_jump",
                finite_step
                & (
                    position_step
                    > self.trajectory_quality_thresholds["max_position_step"]
                ),
            )
            self._fail_trajectory_quality(
                "action_rotation_jump",
                rotation_valid
                & (
                    rotation_step
                    > self.trajectory_quality_thresholds["max_rotation_step_deg"]
                ),
            )

            # collect_observations() runs before sim.step(), while this action
            # is collected after it.  Therefore the current observation is the
            # state reached from the previously recorded action.
            if (
                self._trajectory_observation_pending
                and self._trajectory_latest_observation is not None
            ):
                observation = self._trajectory_latest_observation
                following_position = np.linalg.norm(
                    previous[:, :3] - observation[:, :3], axis=1
                )
                following_rotation, following_rotation_valid = (
                    self._quaternion_angle_degrees(
                        previous[:, 3:7], observation[:, 3:7]
                    )
                )
                following_finite = (
                    np.all(np.isfinite(previous), axis=1)
                    & np.all(np.isfinite(observation), axis=1)
                )
                self._trajectory_quality_maxima["following_position_error"] = (
                    np.maximum(
                        self._trajectory_quality_maxima[
                            "following_position_error"
                        ],
                        np.where(following_finite, following_position, 0.0),
                    )
                )
                self._trajectory_quality_maxima[
                    "following_rotation_error_deg"
                ] = np.maximum(
                    self._trajectory_quality_maxima[
                        "following_rotation_error_deg"
                    ],
                    np.where(
                        following_rotation_valid, following_rotation, 0.0
                    ),
                )
                self._fail_trajectory_quality(
                    "action_following_position_error",
                    following_finite
                    & (
                        following_position
                        > self.trajectory_quality_thresholds[
                            "max_following_position_error"
                        ]
                    ),
                )
                self._fail_trajectory_quality(
                    "action_following_rotation_error",
                    following_rotation_valid
                    & (
                        following_rotation
                        > self.trajectory_quality_thresholds[
                            "max_following_rotation_error_deg"
                        ]
                    ),
                )

        self._trajectory_previous_action = actions.copy()
        self._trajectory_observation_pending = False

    def get_trajectory_quality_mask(self):
        return self._trajectory_quality_valid.copy()

    def get_trajectory_quality_reports(self):
        """Return JSON-serializable per-world quality diagnostics."""
        reports = []
        for world_id in range(self.world_count):
            reports.append(
                {
                    "valid": bool(self._trajectory_quality_valid[world_id]),
                    "reasons": [
                        name
                        for name, values in self._trajectory_quality_reasons.items()
                        if values[world_id]
                    ],
                    "max_position_step": float(
                        self._trajectory_quality_maxima["position_step"][world_id]
                    ),
                    "max_rotation_step_deg": float(
                        self._trajectory_quality_maxima["rotation_step_deg"][world_id]
                    ),
                    "max_following_position_error": float(
                        self._trajectory_quality_maxima[
                            "following_position_error"
                        ][world_id]
                    ),
                    "max_following_rotation_error_deg": float(
                        self._trajectory_quality_maxima[
                            "following_rotation_error_deg"
                        ][world_id]
                    ),
                    "initial_target_pixels": {
                        camera_name: (
                            None
                            if values[world_id] < 0
                            else int(values[world_id])
                        )
                        for camera_name, values in (
                            self._trajectory_initial_target_pixels.items()
                        )
                    },
                    "thresholds": dict(self.trajectory_quality_thresholds),
                }
            )
        return reports

    def collect_observations(self, use_agent_cam=True, direct=False, use_eye_in_hand=None):
        """Collect all worlds with one GPU render per enabled camera."""
        del direct
        if use_eye_in_hand is None:
            use_eye_in_hand = self.collect_eye_in_hand_by_default
        wp.launch(
            pack_observation_state_kernel,
            dim=self.world_count,
            inputs=[
                self.state_0.body_q,
                self.state_0.joint_q,
                self.coords_per_world,
                self.num_bodies_per_world,
                self.ee_index,
                self.ee_local_transform,
            ],
            outputs=[self._observation_state_buffer],
            device=self.device,
        )
        if use_agent_cam or use_eye_in_hand:
            # Both cameras observe the same rigid state.  Refit once instead of
            # rebuilding the render BVH independently for each camera.
            self.model.bvh_refit_shapes(self.state_0)
        agent_images = self.get_agentview_images(refit_bvh=False) if use_agent_cam else None
        eye_images = self.get_eye_in_hand_images(refit_bvh=False) if use_eye_in_hand else None
        lowdim = self._observation_state_buffer.numpy()
        self._record_trajectory_observation(lowdim)
        observations = []
        for world_id in range(self.world_count):
            observation = {
                "robot0_eef_pos": lowdim[world_id, :3].copy(),
                "robot0_eef_quat": lowdim[world_id, 3:7].copy(),
                "robot0_gripper_qpos": lowdim[world_id, 7:8].copy(),
            }
            if agent_images is not None:
                observation["agentview_image"] = agent_images[world_id]
            if eye_images is not None:
                observation["robot0_eye_in_hand_image"] = eye_images[world_id]
            observations.append(observation)
        return observations

    def collect_observation(self, use_agent_cam=True, direct=False, use_eye_in_hand=None, world_id=0):
        return self.collect_observations(
            use_agent_cam=use_agent_cam,
            direct=direct,
            use_eye_in_hand=use_eye_in_hand,
        )[int(world_id)]

    def collect_actions(self):
        wp.launch(
            pack_action_kernel,
            dim=self.world_count,
            inputs=[
                self.ee_pos_target_interpolated,
                self.ee_rot_target_interpolated,
                self.gripper_target_interpolated,
            ],
            outputs=[self._action_buffer],
            device=self.device,
        )
        actions = self._action_buffer.numpy()
        self._record_trajectory_action(actions)
        return actions

    def collect_action(self, world_id=0):
        return self.collect_actions()[int(world_id)]


# Keep the original spelling available to minimize downstream churn.
Base_Simulation = BaseSimulation
