"""Scanned laptop resting on a book and an inverted wooden organizer."""

from __future__ import annotations

from pathlib import Path

import newton
import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

if __package__ in (None, ""):
    from Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS, BaseSimulation
    from src.mesh_utils import _full_texture_hash
    from src.support_scene import SupportSceneMixin, index_support_regions
else:
    from .Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS, BaseSimulation
    from .src.mesh_utils import _full_texture_hash
    from .src.support_scene import SupportSceneMixin, index_support_regions


GSO_ROOT = Path("/mnt/storage/GoogleScannedObjects")
SCANS = {
    "laptop": "Travel_Mate_P_series_Notebook",
    "book": "Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book",
    "wooden_organizer": "Design_Ideas_Drawer_Store_Organizer",
    "mouse": "Razer_Abyssus_Ambidextrous_Gaming_Mouse",
}
PARENTS = ("book", "wooden_organizer")
SUPPORT_HEIGHT = 0.051
PULL_TRAVEL = 0.24
CONTACTS = {
    "book_supports_laptop": ("book", None, "laptop", "base"),
    "organizer_supports_laptop": ("wooden_organizer", None, "laptop", "base"),
    "book_on_desk": ("desk", None, "book", None),
    "organizer_on_desk": ("desk", None, "wooden_organizer", None),
}
LAPTOP_BASE = (0.325, 0.238, 0.014)
BASE_CENTER = (0.0, -0.066, LAPTOP_BASE[2] / 2)


def _load_scan(path, euler, height=None, centered_z=False):
    scan = trimesh.load(path, force="mesh", process=False)
    rotation = Rotation.from_euler("xyz", euler, degrees=True)
    vertices = rotation.apply(scan.vertices)
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    center = (low + high) / 2
    if not centered_z:
        center[2] = low[2]
    scale = 1 if height is None else height / (high[2] - low[2])
    points = (vertices - center) * scale
    image = scan.visual.material.image.convert("RGB")
    image.thumbnail((2048, 2048))
    texture = np.asarray(image)
    visual = newton.Mesh(
        np.asarray(points, dtype=np.float32),
        np.asarray(scan.faces, dtype=np.int32).ravel(),
        normals=np.asarray(rotation.apply(scan.vertex_normals.copy()), dtype=np.float32),
        uvs=np.asarray(scan.visual.uv, dtype=np.float32),
        texture=texture,
        compute_inertia=False,
    )
    visual._texture_hash = _full_texture_hash(texture)
    return visual, np.ptp(points, axis=0)


def _pose(position, orientation=(0, 0, 0, 1)):
    return wp.transform(wp.vec3(*position), wp.quat(*orientation))


def _inertia(mass, extents):
    squared = np.asarray(extents) ** 2
    return wp.mat33(np.diag(mass * (squared.sum() - squared) / 12))


class LaptopSupportSim(SupportSceneMixin, BaseSimulation):
    """A free laptop with two independently retractable support objects."""

    support_names = tuple(CONTACTS)
    support_by_bodies = index_support_regions(CONTACTS.values())

    def __init__(
        self, viewer=None, joint_positions=PANDA_DEFAULT_JOINT_POSITIONS, **kwargs
    ):
        super().__init__(viewer=viewer, joint_positions=joint_positions, **kwargs)

    def make_scene(
        self, gso_root=GSO_ROOT, cluster_offset=(0.47, 0.0, 0.0), show_robot=False
    ):
        self.settle_steps = 480
        self.settle_min_steps = 120
        self.settle_consecutive_steps = 24
        self.linear_threshold = 0.002
        self.angular_threshold = 0.04
        self.solver_options = {"impratio": 4.0, "iterations": 30}
        self.rigid_contact_max_per_world = 160
        self.origin = self.offset + np.asarray(cluster_offset)
        self._object_body_ids = {name: [] for name in ("laptop", *PARENTS)}
        self.object_shape_indices = {name: [] for name in SCANS}
        self._collision_shapes = {}
        slides = {parent: [] for parent in PARENTS}
        scan_poses = {
            "laptop": ((0, 0, 0), None, False),
            "book": ((90, 0, 0), SUPPORT_HEIGHT, True),
            "wooden_organizer": ((180, 0, 90), SUPPORT_HEIGHT, True),
            "mouse": ((0, 0, -13), None, False),
        }
        assets = {
            name: _load_scan(
                Path(gso_root).expanduser() / asset / "1/meshes/model.obj",
                *scan_poses[name],
            )
            for name, asset in SCANS.items()
        }

        robot = self.build_franka(tuple(self.offset + [0, -0.95, 0]))
        if not show_robot:
            for index, flags in enumerate(robot.shape_flags):
                robot.shape_flags[index] = flags & ~int(newton.ShapeFlags.VISIBLE)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        visual = newton.ModelBuilder.ShapeConfig(
            density=0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        collision = newton.ModelBuilder.ShapeConfig(
            density=0,
            mu=0.48,
            mu_torsional=0.001,
            mu_rolling=0.0001,
            gap=0,
            margin=0,
            restitution=0,
            is_visible=False,
        )
        desk = newton.Mesh.create_box(1.2, 1.2, 0.022, compute_inertia=False)
        pad = newton.Mesh.create_box(0.0845, 0.102, 0.002, compute_inertia=False)

        for world in range(self.world_count):
            scene.begin_world()
            start = scene.body_count
            scene.add_builder(robot)
            self.add_world_cameras(scene, world, start)
            ground = scene.add_ground_plane(
                height=float(self.origin[2]), cfg=collision, label="desk"
            )
            self._collision_shapes[ground] = (world, "desk", "surface")
            scene.add_shape_mesh(
                -1,
                mesh=desk,
                cfg=visual,
                color=(0.66, 0.575, 0.49),
                xform=_pose(self.origin + [0, 0, -0.022]),
                label="desk_visual",
            )
            scene.add_shape_mesh(
                -1,
                mesh=pad,
                cfg=visual,
                color=(0.33, 0.39, 0.43),
                xform=_pose(self.origin + [0.322, -0.078, 0.002]),
                label="mouse_pad",
            )
            self._add_visual(
                scene,
                "mouse",
                -1,
                assets["mouse"][0],
                visual,
                _pose(self.origin + [0.326, -0.082, 0.004]),
            )

            # The laptop's opening angle is part of the scan. Keep the entire
            # chassis free and put the COM behind the keyboard midpoint.
            body = scene.add_body(
                xform=_pose(self.origin + [0, 0, SUPPORT_HEIGHT + 0.0005]),
                com=wp.vec3(0.0, -0.019, 0.040),
                mass=2.1,
                inertia=wp.mat33(np.diag([0.022, 0.024, 0.030])),
                label="laptop",
                lock_inertia=True,
            )
            self._object_body_ids["laptop"].append(body)
            self._add_visual(scene, "laptop", body, assets["laptop"][0], visual)
            self._add_collision(
                scene,
                body,
                world,
                "laptop",
                "base",
                BASE_CENTER,
                LAPTOP_BASE,
                collision,
            )
            # A thin tilted display collider follows the open scan's screen.
            screen_rotation = Rotation.from_euler("x", -35, degrees=True).as_quat()
            self._add_collision(
                scene,
                body,
                world,
                "laptop",
                "display",
                (0, 0.121, 0.102),
                (0.321, 0.011, 0.214),
                collision,
                screen_rotation,
            )

            for name, x in zip(PARENTS, (-0.132, 0.140), strict=True):
                mesh, extents = assets[name]
                base = self.origin + [x, -0.075, SUPPORT_HEIGHT / 2]
                body, slide = self._add_support(scene, name, base, extents)
                slides[name].append(slide)
                self._object_body_ids[name].append(body)
                self._add_visual(scene, name, body, mesh, visual)
                self._add_collision(
                    scene, body, world, name, "body", (0, 0, 0), extents, collision
                )
            scene.end_world()

        self._body_indices = np.asarray(list(self._object_body_ids.values())).T
        self.object_body_index = self._object_body_ids["laptop"][0]
        self.finalize(robot, scene)
        starts = self.model.joint_target_q_start.numpy()
        self._slide_targets = {name: starts[ids] for name, ids in slides.items()}
        self.scene_settle_result = self.wait_for_scene_stability()

    def _add_visual(self, scene, name, body, mesh, cfg, transform=None):
        index = scene.add_shape_mesh(
            body,
            mesh=mesh,
            cfg=cfg,
            color=(1, 1, 1),
            xform=transform,
            label=f"{name}_visual",
        )
        self.object_shape_indices[name].append(index)

    def _add_collision(
        self,
        scene,
        body,
        world,
        name,
        region,
        center,
        extents,
        cfg,
        orientation=(0, 0, 0, 1),
    ):
        hx, hy, hz = np.asarray(extents) / 2
        index = scene.add_shape_box(
            body,
            xform=_pose(center, orientation),
            hx=hx,
            hy=hy,
            hz=hz,
            cfg=cfg,
            label=f"{name}_{region}",
            custom_attributes={"mujoco:condim": 6},
        )
        self._collision_shapes[index] = (world, name, region)

    @staticmethod
    def _add_support(scene, name, base, extents):
        # The horizontal drive withdraws the support. The vertical slide stays
        # unpowered so desk contact supplies its vertical reaction.
        runner = scene.add_link(
            xform=_pose(base),
            mass=0.08,
            inertia=_inertia(0.08, extents),
            label=f"{name}_runner",
        )
        body = scene.add_link(
            xform=_pose(base),
            mass=0.6,
            inertia=_inertia(0.6, extents),
            label=name,
        )
        x = scene.add_joint_prismatic(
            -1,
            runner,
            parent_xform=_pose(base),
            axis=wp.vec3(1, 0, 0),
            target_ke=2400,
            target_kd=42,
            effort_limit=65,
            armature=0.01,
            actuator_mode=newton.JointTargetMode.POSITION,
            label=f"{name}_withdraw",
        )
        z = scene.add_joint_prismatic(
            runner,
            body,
            axis=wp.vec3(0, 0, 1),
            damping=0.05,
            label=f"{name}_height",
        )
        scene.add_articulation([x, z], label=f"{name}_support")
        return body, x

    def _upright_stack(self, poses):
        laptop_q = poses[:, 0, 3:]
        return 1 - 2 * np.sum(laptop_q[:, :2] ** 2, axis=1) > np.cos(np.deg2rad(2))

    def validate_support_removals(self):
        """Start one independent removal trial from the same pose in each world."""
        if self.world_count != 2:
            raise ValueError("Removal validation requires two parallel worlds")
        hold = self.validate_stability(5 * self.fps)
        initial = self.state_0.body_q.numpy()[self._body_indices]
        targets = self.control.joint_target_q.numpy()
        # For each world check only the support withdrawn in that world.
        signs = np.array([-1, 1])
        indices = [
            self._slide_targets[name][world] for world, name in enumerate(PARENTS)
        ]
        # Withdraw faster than the free chassis can follow via sliding friction.
        frames_to_pull = round(0.36 * self.fps)
        max_tip = np.zeros(2)
        lost_contact_frames = np.zeros(2, dtype=int)
        first_tip = np.full(2, -1, dtype=int)
        for frame in range(1, 3 * self.fps + 1):
            f = min(frame / frames_to_pull, 1)
            targets[indices] = signs * PULL_TRAVEL * (f * f * (3 - 2 * f))
            self.control.joint_target_q.assign(targets)
            self.advance_policy_physics()
            pose = self.state_0.body_q.numpy()[self._body_indices]
            relative = (
                Rotation.from_quat(pose[:, 0, 3:])
                * Rotation.from_quat(initial[:, 0, 3:]).inv()
            )
            # The X axis points to the right; its height slopes down toward
            # the missing support when the laptop tips in the intended direction.
            tip = -signs * np.rad2deg(
                np.arcsin(np.clip(relative.as_matrix()[:, 2, 0], -1, 1))
            )
            max_tip = np.maximum(max_tip, tip)
            contact = self.get_support_contacts()
            lost_contact = ~np.array(
                [contact[key][i] for i, key in enumerate(self.support_names[:2])]
            )
            lost_contact_frames += lost_contact
            first_tip[(first_tip < 0) & lost_contact & (tip > 8)] = frame

        final = self.state_0.body_q.numpy()[self._body_indices]
        removal = []
        for world, name in enumerate(PARENTS):
            offset = signs[world] * (
                final[world, world + 1, 0] - initial[world, world + 1, 0]
            )
            remaining_drift = np.linalg.norm(
                final[world, 2 - world, :3] - initial[world, 2 - world, :3]
            )
            removal.append(
                {
                    "removed_support": name,
                    "removed_travel_m": float(offset),
                    "remaining_support_drift_m": float(remaining_drift),
                    "maximum_tip_toward_removed_deg": float(max_tip[world]),
                    "first_tip_frame": int(first_tip[world]),
                    "frames_without_removed_support_contact": int(
                        lost_contact_frames[world]
                    ),
                    "passed": bool(
                        first_tip[world] > 0
                        and offset > 0.22
                        and remaining_drift < 0.002
                    ),
                }
            )
        return {
            "passed": all(hold["passed"]) and all(row["passed"] for row in removal),
            "dual_support_hold": hold,
            "removal_trials": removal,
        }
