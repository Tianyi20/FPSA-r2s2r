"""Archive-conditioned cup extraction; shared physics, cameras and CUDA IK."""

import inspect
from .archive_controller import APPROACH_DURATIONS, APPROACH_PHASES, CLOSE_PHASE, GRASP_PHASE, targets
from .archive_motion import ApproachClearance, plan_approach
from .cluster_placement import place_cluster
from .grasp_geometry import (
    GraspPlanningError,
    clear_cup_grasp,
    exterior_rim_grasps,
    grasp_retreat_axis,
    load_cup_grasp,
    peg_extraction_axis,
)
from source_worlds.WorldSampler.Base_Simulation import PANDA_OPEN_POSITION
from source_worlds.WorldSampler.CupOnRackSim import apply_gripper_target_kernel
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation
from source_worlds.WorldSampler.CupOnRackSim import CupOnRackSim
from sim_newton_world.Archive_Loader import ArchiveLoader


class ArchivePickUpSim(CupOnRackSim):
    def __init__(self, viewer=None, joint_positions=None, randomize_initial_ee_pose=False, **kwargs):
        super().__init__(
            viewer=viewer,
            joint_positions=joint_positions,
            randomize_initial_ee_pose=randomize_initial_ee_pose,
            **kwargs,
        )

    def make_scene(
        self,
        archive_dir="outputs/geometry_dataset/ExtractCupOnRack",
        archive_scene_ids=None,
        randomize_cluster_pose=True,
        cluster_x_jit=0.02,
        cluster_y_jit=0.02,
        grasp_anchor_xy=(0.44, 0.0),
        require_outward_extraction=False,
        **options,
    ):
        if grasp_anchor_xy is not None and self.randomize_initial_ee_pose:
            raise ValueError("HOME-aligned cluster placement requires a fixed initial TCP pose")
        self.loader = ArchiveLoader(archive_dir)
        self.require_outward_extraction = require_outward_extraction
        ids = (
            list(self.loader.by_id)
            if archive_scene_ids is None
            else list(archive_scene_ids)
        )
        if not ids:
            raise ValueError("archive_scene_ids cannot be empty")
        ids = [ids[i % len(ids)] for i in range(self.world_count)]
        self.archive_metadata = []
        grasps = []
        annotations = []
        defaults = {
            k: v.default
            for k, v in inspect.signature(CupOnRackSim.make_scene).parameters.items()
            if v.default is not inspect.Parameter.empty
        }
        defaults.update(options)
        visual_keys = inspect.signature(self._sample_visual_randomization).parameters
        self._sample_visual_randomization(**{k: defaults[k] for k in visual_keys})
        self.settle_max_steps = int(options.get("settle_steps", 600))
        self.settle_linear_velocity_threshold = 0.005
        self.settle_angular_velocity_threshold = 0.05
        self.settle_consecutive_steps = 5
        self.ground_heights = np.zeros(self.world_count, dtype=np.float32)
        self._robot_visual_geometry_cache = {}
        self._skybox_mesh_templates = {}
        robot = self.build_franka(robot_base_pos=self.offset)
        # MJCF import inherits Newton's 10 cm default gap. Match CupOnRack's
        # 1 mm gripper gap; otherwise speculative contacts engage the rack.
        for shape, body in enumerate(robot.shape_body):
            if (
                body in self.robot_gripper_body_indices
                and robot.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES
            ):
                robot.shape_gap[shape] = 0.001
        # Encode the imported robot's disabled self-collisions as one signed
        # group. Pairwise exclusions overflow MuJoCo's heterogeneous mask
        # compiler with hundreds of convex parts; this preserves the graph.
        robot.shape_collision_group = [
            -1 if group else 0 for group in robot.shape_collision_group
        ]
        robot.shape_collision_filter_pairs = []
        _, initial_tcp = self.get_initial_robot_clearance_path(robot)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        scene.gravity = wp.vec3(*self.loader.physics["simulation"]["gravity"])
        local_indices = []
        self.object_shape_indices = {
            n: [] for n in ("mug_tree", "manipulated_cup", "static_cup")
        }
        for world, scene_id in enumerate(ids):
            row, assets, poses = self.loader.load(scene_id)
            grasp = load_cup_grasp(
                assets["manipulated_cup"], self.loader.base_assets["manipulated_cup"]
            )
            annotations.append(grasp)
            rng = self.clusterPoseDRs[world].rng
            planning_error = None
            try:
                grasp = clear_cup_grasp(grasp, assets, poses)
                poses, delta = place_cluster(
                    poses, rng, grasp_local_tcp=grasp.local_tcp,
                    home_tcp_xy=initial_tcp[:2], grasp_anchor_xy=grasp_anchor_xy,
                    randomize=randomize_cluster_pose, x_jitter=cluster_x_jit,
                    y_jitter=cluster_y_jit,
                )
            except GraspPlanningError as error:
                planning_error = str(error)
                delta = np.eye(4)
            grasps.append(grasp)
            scene.begin_world()
            start = scene.body_count
            shape_start = scene.shape_count
            scene.add_builder(robot)
            self.add_world_cameras(scene, world, start)
            if defaults["randomize_robot_texture"]:
                cfg = self.robotTextureDRs[world].sample_robot_textures(
                    robot.shape_body,
                    patterns=defaults["robot_texture_patterns"],
                    texture_size=defaults["robot_texture_size"],
                    per_link=defaults["robot_texture_per_link"],
                    specular_range=defaults["robot_texture_specular_range"],
                    original_texture_prob=defaults["robot_original_texture_prob"],
                )
                if cfg["applied"]:
                    self._apply_robot_textures_to_builder(
                        scene, robot, shape_start, cfg
                    )
            if defaults["randomize_skybox"]:
                self._add_randomized_skybox(
                    scene,
                    world,
                    defaults["skybox_texture_patterns"],
                    defaults["skybox_texture_size"],
                )
            self._add_table(
                scene,
                world,
                defaults["randomize_table_texture"],
                defaults["table_texture_patterns"],
                defaults["table_texture_size"],
            )
            bodies, visuals = self.loader.add_objects(scene, assets, poses)
            local_indices.append({n: b - start for n, b in bodies.items()})
            for name, shape in visuals.items():
                self.object_shape_indices[name].append(shape)
            scene.add_ground_plane(
                height=0.0,
                cfg=self.loader.shape_config(is_visible=False),
                label="ground",
            )
            scene.end_world()
            self.archive_metadata.append(
                dict(
                    grasp_path=str(grasp.path),
                    grasp_source=grasp.source,
                    grasp_mirrored=grasp.mirrored,
                    grasp_rim_offset_deg=grasp.rim_offset_deg,
                    planning_error=planning_error,
                    placement_grasp_local_tcp=grasp.local_tcp.tolist(),
                    grasp_local_tcp=grasp.local_tcp.tolist(),
                    scene_id=scene_id,
                    hypothesis_id=row["hypothesis_id"],
                    geometry_keys=row["geometry_keys"],
                    cluster_transform=delta.tolist(),
                    physics_config=self.loader.physics,
                )
            )
        if any(indices != local_indices[0] for indices in local_indices):
            raise ValueError("Archive world body layouts differ")
        self.object_body_index = local_indices[0]["manipulated_cup"]
        self.rack_body_index = local_indices[0]["mug_tree"]
        self.static_cup_body_index = local_indices[0]["static_cup"]
        physics = self.loader.physics["simulation"]
        self.solver_options = dict(
            iterations=physics["iterations"],
            ls_iterations=physics["line_search_iterations"],
            impratio=physics["impratio"],
            nconmax=physics["nconmax"],
            njmax=physics["njmax"],
        )
        self.rigid_contact_max_per_world = physics["nconmax"]
        self.finalize(robot, scene)
        damping = self.solver.mjw_model.dof_damping.numpy()
        damping[..., -6 * len(local_indices[0]) :] = self.loader.physics[
            "simulation"
        ].get("dof_damping", 0.0)
        self.solver.mjw_model.dof_damping.assign(damping)
        self.scene_settle_result = self.wait_for_scene_stability(
            max_steps=self.settle_max_steps
        )
        wp.copy(self.task_init_body_q, self.state_0.body_q)
        q = self.state_0.body_q.numpy().reshape(
            self.world_count, self.num_bodies_per_world, 7
        )
        self.initial_obj_pos = q[:, self.object_body_index, :3].copy()
        self.initial_rack_pose = q[:, self.rack_body_index].copy()
        self.initial_static_pose = q[:, self.static_cup_body_index].copy()
        self.policy_success_frames = np.zeros(self.world_count, dtype=int)
        self.success_hold_frames = np.zeros(self.world_count, dtype=int)
        self.hold_frames = max(1, int(round(0.5 * self.fps)))
        self._hold_steps = 0
        self._motion_done = False

        home = self.home_positions.numpy()
        home_rotations = self.home_rotations.numpy()
        swap_fingers = Rotation.from_euler("z", np.pi)
        self.phase_names = APPROACH_PHASES + (("carry_outward",) if require_outward_extraction else ())
        waypoints, world_rotations = [], []
        self.planning_valid = np.ones(self.world_count, dtype=bool)
        for w, scene_id in enumerate(ids):
            _, assets, _ = self.loader.load(scene_id)

            def pose(index):
                result = np.eye(4)
                result[:3, :3] = Rotation.from_quat(q[w, index, 3:]).as_matrix()
                result[:3, 3] = q[w, index, :3]
                return result

            try:
                planning_error = self.archive_metadata[w]["planning_error"]
                if planning_error is not None:
                    raise GraspPlanningError(planning_error)
                settled_poses = {
                    "manipulated_cup": pose(self.object_body_index),
                    "mug_tree": pose(self.rack_body_index),
                    "static_cup": pose(self.static_cup_body_index),
                }
                cup_pose = settled_poses["manipulated_cup"]
                extraction = peg_extraction_axis(
                    self.loader.base_assets["manipulated_cup"],
                    assets["manipulated_cup"],
                    cup_pose,
                    assets["mug_tree"],
                    settled_poses["mug_tree"],
                )
                cup_x = self.initial_obj_pos[w, 0] - self.initial_rack_pose[w, 0]
                if require_outward_extraction and (cup_x <= 0 or extraction[0] <= 0):
                    raise GraspPlanningError("Settled cup and peg must face world +X")
                candidates = list(exterior_rim_grasps(annotations[w], assets, settled_poses))
                preferred = grasps[w]
                candidates.sort(key=lambda grasp: (
                    grasp.mirrored != preferred.mirrored,
                    abs(grasp.rim_offset_deg - preferred.rim_offset_deg),
                ))
                clearance = ApproachClearance(assets, settled_poses)
                best = None
                best_score = -np.inf
                for retreat in (0.0, 0.004, 0.008):
                    for candidate in candidates:
                        local_tcp = candidate.local_tcp.copy()
                        local_tcp[:3, 3] += retreat * grasp_retreat_axis(local_tcp[:3, :3])
                        tcp = cup_pose @ local_tcp
                        gr = Rotation.from_matrix(tcp[:3, :3])
                        quaternion = gr.as_quat()
                        flipped = (gr * swap_fingers).as_quat()
                        if abs(flipped @ home_rotations[w]) > abs(quaternion @ home_rotations[w]):
                            quaternion = flipped
                        approach, score = plan_approach(
                            clearance, home[w], home_rotations[w], tcp[:3, 3], quaternion,
                            PANDA_OPEN_POSITION,
                        )
                        if score > best_score:
                            best = candidate, tcp[:3, 3], local_tcp, quaternion, approach, retreat
                            best_score = score
                        if best_score >= 0.002:
                            break
                    if best_score >= 0.002:
                        break
                if best is None:
                    raise GraspPlanningError("No exterior approach after settling")
                candidate, g, local_tcp, quaternion, approach, retreat = best
            except GraspPlanningError as error:
                self.planning_valid[w] = False
                self.archive_metadata[w]["planning_error"] = str(error)
                waypoints.append([home[w]] * len(self.phase_names))
                world_rotations.append(home_rotations[w])
                continue
            lift = g + np.array([0.0, 0.0, 0.006])
            detached = lift + 0.15 * extraction
            path = [home[w], *approach, g, g, lift, detached]
            if require_outward_extraction:
                path.append(detached + [0.05, 0.0, 0.0])
            waypoints.append(path)
            world_rotations.append(quaternion)
            self.archive_metadata[w].update(
                grasp_mirrored=candidate.mirrored,
                grasp_rim_offset_deg=candidate.rim_offset_deg,
                grasp_local_tcp=local_tcp.tolist(),
                grasp_tcp_retract_m=retreat,
                approach_clearance_m=best_score,
                approach_waypoints=approach.tolist(),
                grasp_position=g.tolist(),
                pregrasp_position=approach[-1].tolist(),
                grasp_quaternion=quaternion.tolist(),
                grasp_local_position=local_tcp[:3, 3].tolist(),
                extraction_direction=extraction.tolist(),
                initial_cup_relative_x=float(cup_x),
                detached_position=detached.tolist(),
                final_position=path[-1].tolist(),
            )
        self.waypoints = wp.array(waypoints, dtype=wp.vec3, device=self.device)
        self.world_grasp_rotations = wp.array(
            world_rotations, dtype=wp.vec4, device=self.device
        )
        durations = list(APPROACH_DURATIONS)
        if require_outward_extraction:
            durations.append(1.25)
        frames = [max(1, int(round(duration * self.fps))) for duration in durations]
        self.durations = wp.array(frames, dtype=wp.int32, device=self.device)
        self.phase_steps = wp.zeros(self.world_count, dtype=wp.int32, device=self.device)
        self.grasp_check_frame = sum(frames[:GRASP_PHASE + 1])
        self.close_check_frame = sum(frames[:CLOSE_PHASE + 1])
        wp.copy(self.ee_pos_target_interpolated, self.home_positions)
        wp.copy(self.ee_rot_target_interpolated, self.home_rotations)
        self.gripper_state_target.fill_(PANDA_OPEN_POSITION)
        self.task_done.assign((~self.planning_valid).astype(np.int32))
        self.execution_valid = self.planning_valid.copy()

    def _check_grasp_transition(self):
        if self.episode_steps == self.grasp_check_frame:
            bodies = self.state_0.body_q.numpy().reshape(self.world_count, self.num_bodies_per_world, 7)
            stopped = []
            for world in np.flatnonzero(self.execution_valid):
                tcp = wp.transform(*bodies[world, self.ee_index]) * self.ee_local_transform
                info = self.archive_metadata[world]
                position = np.asarray(wp.transform_get_translation(tcp))
                rotation = np.asarray(wp.transform_get_rotation(tcp))
                if (np.linalg.norm(position - info["grasp_position"]) > 0.02
                        or abs(rotation @ info["grasp_quaternion"]) < np.cos(np.deg2rad(5))):
                    self.execution_valid[world] = False
                    info["execution_error"] = "TCP did not reach grasp before closing"
                    stopped.append((world, position, rotation))
            if stopped:
                positions = self.ee_pos_target_interpolated.numpy()
                rotations = self.ee_rot_target_interpolated.numpy()
                for world, position, rotation in stopped:
                    positions[world] = position
                    rotations[world] = rotation
                self.ee_pos_target_interpolated.assign(positions)
                self.ee_rot_target_interpolated.assign(rotations)
        elif self.episode_steps == self.close_check_frame:
            fingers, _ = self._cup_contacts()
            for world in np.flatnonzero(self.execution_valid & ~fingers.all(axis=1)):
                self.execution_valid[world] = False
                self.archive_metadata[world]["execution_error"] = "No bilateral cup contact before unhook"
        else:
            return
        self.task_done.assign((~self.execution_valid).astype(np.int32))

    def set_joint_targets(self):
        self._check_grasp_transition()
        wp.launch(
            targets,
            dim=self.world_count,
            inputs=[
                self.task_idx,
                self.phase_steps,
                self.durations,
                self.waypoints,
                self.world_grasp_rotations,
                self.home_rotations,
                self.ee_pos_target_interpolated,
                self.ee_rot_target_interpolated,
                self.gripper_state_target,
                self.task_done,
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
        joints = self.control.joint_target_q.reshape((self.world_count, -1))
        wp.copy(joints[:, :7], self.joint_q_ik[:, :7])
        wp.launch(
            apply_gripper_target_kernel,
            dim=self.world_count,
            inputs=[self.gripper_state_target, joints],
            device=self.device,
        )

    def refresh_status(self):
        self.state_idx = int(self.task_idx.numpy()[0])
        self.state = self.phase_names[self.state_idx] if self.execution_valid[0] else "aborted"
        self._motion_done = bool(np.all(self.task_done.numpy()))

    def step(self):
        if self._motion_done:
            # Preserve the final controls; do not reissue another extraction.
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
            self.episode_steps += 1
            self.sim_time += self.frame_dt
            self._hold_steps += 1
            mask = self.success_conditions()
            self.success_hold_frames = np.where(mask, self.success_hold_frames + 1, 0)
            self.done = self._hold_steps >= self.hold_frames
        else:
            super().step()

    def success_conditions(self):
        mask, metrics = self._extraction_conditions()
        self.last_success_metrics = dict(
            **metrics,
            planning_valid=self.planning_valid.tolist(),
            execution_valid=self.execution_valid.tolist(),
            hold_frames=self.success_hold_frames.tolist(),
        )
        return self.execution_valid & mask

    def collection_done_mask(self):
        return np.full(self.world_count, self.done, dtype=bool)

    def is_successes(self):
        return (
            self.success_hold_frames >= self.hold_frames
        ) & self.success_conditions()

    def is_success(self, world_id=0):
        return bool(self.is_successes()[world_id])
