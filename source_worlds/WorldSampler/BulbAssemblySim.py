"""Move a two-leg guard away and tighten a seated bulb in Newton/MuJoCo."""

from __future__ import annotations

from pathlib import Path

import newton
import numpy as np
import warp as wp

if __package__ in (None, ""):
    from Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS, BaseSimulation
    from src.mesh_utils import load_textured_mesh_assets, matrix_to_transform
    from src.support_scene import SupportSceneMixin, index_support_regions
else:
    from .Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS, BaseSimulation
    from .src.mesh_utils import load_textured_mesh_assets, matrix_to_transform
    from .src.support_scene import SupportSceneMixin, index_support_regions

ASSET = Path(__file__).resolve().parent / "objects/bulb_assembly/bulb_assembly.glb"
OBJECTS = ("lamp_holder", "bulb", "guard", "book")
GUARD_BOXES = (
    ("left_front_leg", (-0.094, -0.091, 0.1325), (0.018, 0.018, 0.265)),
    ("right_front_leg", (0.094, -0.091, 0.1325), (0.018, 0.018, 0.265)),
    ("left_rear_leg", (-0.094, 0.071, 0.1325), (0.018, 0.018, 0.265)),
    ("right_rear_leg", (0.094, 0.071, 0.1325), (0.018, 0.018, 0.265)),
    ("crossbar", (0, -0.009, 0.274), (0.212, 0.186, 0.018)),
)
BOOK_EXTENTS = (0.021, 0.096, 0.181)
PEDESTAL_RISE = 0.020
PEDESTAL_HEIGHT = 0.024 + PEDESTAL_RISE
BULB_START_Z = 0.068 + PEDESTAL_RISE
SOCKET_SEAT_Z = 0.051 + PEDESTAL_RISE
BULB_BASE_RADIUS = 0.019
SCREW_PITCH = 0.043 / 4.2
SEAT_TRAVEL = BULB_START_Z - SOCKET_SEAT_Z
SEAT_ANGLE = SEAT_TRAVEL * np.pi * 2 / SCREW_PITCH
GUARD_LIFT = 0.264
GUARD_PARK_X = -0.310

CONTACTS = {
    "book_on_bench": ("bench", None, "book", None),
    "book_leans_on_guard": ("guard", "left_front_leg", "book", None),
    "guard_hits_bulb": ("guard", None, "bulb", None),
    "guard_hits_holder": ("guard", None, "lamp_holder", None),
    "book_hits_bulb": ("book", None, "bulb", None),
    "bulb_hits_hole_wall": ("lamp_holder", "wall", "bulb", None),
    "bulb_on_seat": ("lamp_holder", "seat", "bulb", "screw"),
}


def _pose(pos):
    return wp.transform(wp.vec3(*pos), wp.quat_identity())


def _add_box(scene, body, center, dimensions, cfg, label):
    hx, hy, hz = np.asarray(dimensions) / 2
    return scene.add_shape_box(
        body,
        xform=_pose(center),
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=cfg,
        label=label,
        custom_attributes={"mujoco:condim": 6},
    )


def add_bulb_colliders(scene, bulb, cfg):
    """Flat circular foot and a separate envelope for the threaded shell."""
    screw = []
    for name, radius, bottom, top in (
        ("flat_foot", BULB_BASE_RADIUS, 0.0, 0.005),
        ("thread_envelope", 0.0211, 0.005, 0.047),
    ):
        screw.append(
            scene.add_shape_cylinder(
                bulb,
                xform=_pose((0, 0, (bottom + top) / 2)),
                radius=radius,
                half_height=(top - bottom) / 2,
                cfg=cfg,
                label=f"bulb_{name}",
                custom_attributes={"mujoco:solref": wp.vec2(0.003, 1)},
            )
        )
    glass = scene.add_shape_sphere(
        bulb,
        xform=_pose((0, 0, 0.101)),
        radius=0.044,
        cfg=cfg,
        label="bulb_glass",
    )
    return screw, glass


def _ring_wall():
    """Convex wall sectors keep the mouth open all the way down to the seat."""
    # (inner radius, outer radius, z) through the stepped opening.
    sections = (
        ((0.032, 0.047, 0.080), (0.031, 0.050, 0.069)),
        ((0.031, 0.050, 0.069), (0.027, 0.051, 0.056)),
        ((0.0215, 0.049, 0.056), (0.0215, 0.049, 0.051)),
    )
    angles = np.linspace(0, 2 * np.pi, 25)
    indices = np.asarray(
        [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ],
        dtype=np.int32,
    ).ravel()
    for band in sections:
        for left, right in zip(angles[:-1], angles[1:]):
            points = [
                (r * np.cos(theta), r * np.sin(theta), z)
                for inner, outer, z in band
                for r, theta in (
                    (inner, left),
                    (outer, left),
                    (outer, right),
                    (inner, right),
                )
            ]
            yield newton.Mesh(
                np.asarray(points, dtype=np.float32), indices, compute_inertia=False
            )


class BulbAssemblySim(SupportSceneMixin, BaseSimulation):
    """Book contact, guard removal, and a coupled slide/hinge screw drive."""

    support_names = tuple(CONTACTS)
    support_by_bodies = index_support_regions(CONTACTS.values())

    def __init__(
        self, viewer=None, joint_positions=PANDA_DEFAULT_JOINT_POSITIONS, **kwargs
    ):
        super().__init__(viewer=viewer, joint_positions=joint_positions, **kwargs)

    def make_scene(
        self, mesh_path=ASSET, cluster_offset=(0.42, 0.04, 0.0), show_robot=False
    ):
        self.settle_steps = 480
        self.settle_min_steps = 120
        self.settle_consecutive_steps = 24
        self.linear_threshold = 0.002
        self.angular_threshold = 0.04
        self.solver_options = {
            "impratio": 5.0,
            "iterations": 30,
            "enable_multiccd": True,
        }
        self.rigid_contact_max_per_world = 192
        self._object_body_ids = {name: [] for name in ("bulb", "guard", "book")}
        self.object_shape_indices = {name: [] for name in OBJECTS}
        self._collision_shapes = {}
        self._joint_ids = {name: [] for name in ("lift", "park", "depth", "turn")}
        self.origin = self.offset + np.asarray(cluster_offset)
        assets = load_textured_mesh_assets(mesh_path, OBJECTS)
        rings = tuple(_ring_wall())
        # Park the Panda away from the fixture's swept volume during the
        # joint-driven validation sequence.
        robot = self.build_franka(tuple(self.offset + [0, -0.90, 0]))
        if not show_robot:
            for index, flags in enumerate(robot.shape_flags):
                robot.shape_flags[index] = flags & ~int(newton.ShapeFlags.VISIBLE)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        contact_cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            mu=0.55,
            mu_torsional=0.001,
            mu_rolling=0.0003,
            gap=0,
            margin=0,
            restitution=0,
            is_visible=False,
        )
        floor = newton.Mesh.create_box(1.2, 1.2, 0.02, compute_inertia=False)

        for world in range(self.world_count):
            scene.begin_world()
            robot_start = scene.body_count
            scene.add_builder(robot)
            self.add_world_cameras(scene, world, robot_start)
            ground = scene.add_ground_plane(
                height=float(self.origin[2]), cfg=contact_cfg, label="bench"
            )
            self._collision_shapes[ground] = (world, "bench", "top")
            scene.add_shape_mesh(
                -1,
                mesh=floor,
                cfg=visual_cfg,
                color=(0.69, 0.68, 0.63),
                xform=_pose(self.origin + [0, 0, -0.02]),
                label="bench_visual",
            )
            holder, _ = assets["lamp_holder"]
            self.object_shape_indices["lamp_holder"].append(
                scene.add_shape_mesh(
                    -1,
                    mesh=holder,
                    cfg=visual_cfg,
                    color=(1, 1, 1),
                    xform=_pose(self.origin),
                    label="lamp_holder_visual",
                )
            )
            shape = _add_box(
                scene,
                -1,
                self.origin + [0, 0.014, PEDESTAL_HEIGHT / 2],
                (0.155, 0.140, PEDESTAL_HEIGHT),
                contact_cfg,
                "holder_base",
            )
            self._collision_shapes[shape] = (world, "lamp_holder", "base")
            for ring_id, mesh in enumerate(rings):
                shape = scene.add_shape_convex_hull(
                    -1,
                    mesh=mesh,
                    cfg=contact_cfg,
                    xform=_pose(self.origin + [0, 0, PEDESTAL_RISE]),
                    label=f"socket_wall_{ring_id}",
                )
                self._collision_shapes[shape] = (world, "lamp_holder", "wall")
            shape = scene.add_shape_cylinder(
                -1,
                xform=_pose(self.origin + [0, 0, SOCKET_SEAT_Z - 0.0075]),
                radius=0.041,
                half_height=0.0075,
                cfg=contact_cfg,
                label="socket_depth_stop",
                custom_attributes={"mujoco:solref": wp.vec2(0.003, 1)},
            )
            self._collision_shapes[shape] = (world, "lamp_holder", "seat")

            body = self._add_guard(scene, assets["guard"][0], visual_cfg)
            for region, center, extents in GUARD_BOXES:
                shape = _add_box(
                    scene, body, center, extents, contact_cfg, f"guard_{region}"
                )
                self._collision_shapes[shape] = (world, "guard", region)
            body = self._add_bulb(scene, assets["bulb"][0], visual_cfg)
            screw_shapes, glass = add_bulb_colliders(scene, body, contact_cfg)
            for shape in screw_shapes:
                self._collision_shapes[shape] = (world, "bulb", "screw")
            self._collision_shapes[glass] = (world, "bulb", "glass")

            visual, transform = assets["book"]
            transform = transform.copy()
            transform[:3, 3] += self.origin
            dims = np.asarray(BOOK_EXTENTS)
            mass = 680.0 * np.prod(dims)
            squares = dims**2
            book = scene.add_body(
                xform=matrix_to_transform(transform),
                mass=mass,
                inertia=wp.mat33(np.diag(mass * (squares.sum() - squares) / 12)),
                lock_inertia=True,
                label="book",
            )
            self._add_visual(scene, "book", book, visual, visual_cfg)
            shape = _add_box(
                scene, book, (0, 0, 0), BOOK_EXTENTS, contact_cfg, "book_contact"
            )
            self._collision_shapes[shape] = (world, "book", "cover")
            scene.end_world()

        self._body_indices = np.asarray(list(self._object_body_ids.values())).T
        self.object_body_index = self._object_body_ids["bulb"][0]
        self.finalize(robot, scene)
        self._coordinates = {
            name: self.model.joint_q_start.numpy()[ids]
            for name, ids in self._joint_ids.items()
        }
        self._target_coordinates = {
            name: self.model.joint_target_q_start.numpy()[ids]
            for name, ids in self._joint_ids.items()
        }
        self._drive_targets = self.control.joint_target_q.numpy()
        self.scene_settle_result = self.wait_for_scene_stability()

    def _add_visual(self, scene, name, body, mesh, cfg):
        self._object_body_ids[name].append(body)
        self.object_shape_indices[name].append(
            scene.add_shape_mesh(
                body,
                mesh=mesh,
                cfg=cfg,
                color=(1, 1, 1),
                label=f"{name}_visual",
            )
        )

    def _add_guard(self, scene, visual, cfg):
        carrier = scene.add_link(
            xform=_pose(self.origin),
            mass=0.08,
            inertia=wp.mat33(np.eye(3) * 0.0001),
            label="guard_carrier",
        )
        guard = scene.add_link(
            xform=_pose(self.origin),
            com=wp.vec3(0, -0.009, 0.164),
            mass=0.36,
            inertia=wp.mat33(np.diag([0.004, 0.004, 0.002])),
            label="guard",
        )
        drive = dict(
            target_ke=1800,
            target_kd=31,
            effort_limit=45,
            armature=0.015,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        x = scene.add_joint_prismatic(
            -1,
            carrier,
            parent_xform=_pose(self.origin),
            axis=wp.vec3(1, 0, 0),
            label="guard_park_axis",
            **drive,
        )
        z = scene.add_joint_prismatic(
            carrier, guard, axis=wp.vec3(0, 0, 1), label="guard_lift_axis", **drive
        )
        scene.add_articulation([x, z], label="guard_drive")
        self._joint_ids["park"].append(x)
        self._joint_ids["lift"].append(z)
        self._add_visual(scene, "guard", guard, visual, cfg)
        return guard

    def _add_bulb(self, scene, visual, cfg):
        start = self.origin + [0, 0, BULB_START_Z]
        guide = scene.add_link(
            xform=_pose(start),
            mass=0.01,
            inertia=wp.mat33(np.eye(3) * 1e-6),
            label="thread_guide",
        )
        bulb = scene.add_link(
            xform=_pose(start),
            com=wp.vec3(0, 0, 0.083),
            mass=0.065,
            inertia=wp.mat33(np.diag([0.0001, 0.0001, 0.000055])),
            label="bulb",
        )
        depth = scene.add_joint_prismatic(
            -1,
            guide,
            parent_xform=_pose(start),
            axis=wp.vec3(0, 0, -1),
            damping=0.04,
            label="thread_depth",
        )
        turn = scene.add_joint_revolute(
            guide,
            bulb,
            axis=wp.vec3(0, 0, -1),
            target_ke=0.037,
            target_kd=0.007,
            armature=0.0001,
            effort_limit=0.008,
            actuator_mode=newton.JointTargetMode.POSITION,
            label="bulb_turn",
        )
        scene.add_articulation([depth, turn], label="bulb_screw_drive")
        newton.solvers.mujoco.add_equality_joint(
            scene,
            depth,
            turn,
            polycoef=(0.0, SCREW_PITCH / (2 * np.pi)),
            label="thread_pitch",
            solref=(0.002, 1.0),
            solimp=(0.995, 0.999, 0.0001, 0.5, 2.0),
        )
        self._joint_ids["depth"].append(depth)
        self._joint_ids["turn"].append(turn)
        self._add_visual(scene, "bulb", bulb, visual, cfg)
        return bulb

    def is_successes(self):
        contacts = self.get_support_contacts()
        return contacts["book_on_bench"] & contacts["book_leans_on_guard"]

    def _drive(self, lift, park, turn):
        for name, target in (("lift", lift), ("park", park), ("turn", turn)):
            self._drive_targets[self._target_coordinates[name]] = target
        self.control.joint_target_q.assign(self._drive_targets)
        self.advance_policy_physics()

    def validate_assembly(self):
        """Run an actuator-driven assembly and measure contacts and stop geometry."""
        frame_counts = {key: np.zeros(self.world_count, dtype=int) for key in CONTACTS}
        samples = []
        trajectory_frames = {}
        phase_endpoints = {}
        phase_contacts = {}

        def phase(name, targets, initial=(0.0, 0.0, 0.0), seconds=1.0):
            frames = round(self.fps * seconds)
            first = np.asarray(initial)
            last = np.asarray(targets)
            counts_before = {key: counts.copy() for key, counts in frame_counts.items()}
            for i in range(1, frames + 1):
                step = i / frames
                weights = step * step * (3 - 2 * step)
                self._drive(*(first + weights * (last - first)))
                contacts = self.get_support_contacts()
                for key, mask in contacts.items():
                    frame_counts[key] += mask
                joints = self.state_0.joint_q.numpy()
                samples.append(
                    (
                        joints[self._coordinates["depth"]],
                        joints[self._coordinates["turn"]],
                    )
                )
            trajectory_frames[name] = frames
            phase_endpoints[name] = {
                key: joints[ids].tolist() for key, ids in self._coordinates.items()
            }
            phase_contacts[name] = {
                key: (counts - counts_before[key]).tolist()
                for key, counts in frame_counts.items()
            }
            return last

        hold = phase("initial_hold", (0, 0, 0))
        initial_support = np.logical_and.reduce(
            [
                frame_counts[key] == trajectory_frames["initial_hold"]
                for key in ("book_on_bench", "book_leans_on_guard")
            ]
        )
        parked = phase("lift_guard", (GUARD_LIFT, 0, 0), hold, 1.4)
        parked = phase(
            "move_guard_sideways", (GUARD_LIFT, GUARD_PARK_X, 0), parked, 1.4
        )
        parked = phase("set_guard_down", (0, GUARD_PARK_X, 0), parked, 1.25)
        phase("settle_book", parked, parked)
        book_q = self.state_0.body_q.numpy()[self._object_body_ids["book"]]
        book_flat = np.abs(1 - 2 * np.sum(book_q[:, 3:5] ** 2, axis=1)) < 0.15
        book_clear = book_q[:, 1] - self.origin[1] < -0.065
        joints = self.state_0.joint_q.numpy()
        guard_clear = joints[self._coordinates["park"]] < -0.28
        guard_clear &= np.abs(joints[self._coordinates["lift"]]) < 0.003
        post_removal = self.get_support_contacts()
        book_released = (
            book_flat
            & book_clear
            & post_removal["book_on_bench"]
            & ~post_removal["book_leans_on_guard"]
        )
        initial_turn = np.asarray(phase_endpoints["initial_hold"]["turn"])
        bulb_untouched = np.abs(joints[self._coordinates["turn"]] - initial_turn) < 0.01
        before_turn = len(samples)
        target = (
            SEAT_ANGLE + 0.22
        )  # Command slightly beyond the seat to exercise its contact.
        tightened = phase("tighten_bulb", (0, GUARD_PARK_X, target), parked, 4.0)
        phase("hold_against_seat", tightened, tightened, 1.0)
        samples = np.asarray(samples)
        depth, angle = samples[before_turn:].transpose(1, 0, 2)
        max_stop_overlap = np.maximum(depth.max(axis=0) - SEAT_TRAVEL, 0)
        pitch_error = np.abs(depth - angle * SCREW_PITCH / (2 * np.pi)).max(axis=0)
        seating = self.get_support_contacts()["bulb_on_seat"]
        clear_contacts = np.all(
            [
                frame_counts[key] == 0
                for key in (
                    "guard_hits_bulb",
                    "guard_hits_holder",
                    "book_hits_bulb",
                    "bulb_hits_hole_wall",
                )
            ],
            axis=0,
        )
        passed = (
            initial_support
            & guard_clear
            & book_released
            & bulb_untouched
            & clear_contacts
            & seating
            & (np.abs(depth[-1] - SEAT_TRAVEL) < 0.0002)
            & (max_stop_overlap < 0.0002)
            & (pitch_error < 0.0003)
        )
        return {
            "passed": passed.tolist(),
            "frames_by_phase": trajectory_frames,
            "joint_endpoints_by_phase": phase_endpoints,
            "contacts_by_phase": phase_contacts,
            "initial_book_support": initial_support.tolist(),
            "guard_parked_clear": guard_clear.tolist(),
            "book_flat_and_clear": book_released.tolist(),
            "bulb_untouched_before_turn": bulb_untouched.tolist(),
            "contact_frames": {
                key: counts.tolist() for key, counts in frame_counts.items()
            },
            "final_seat_contact": seating.tolist(),
            "final_turn_deg": np.rad2deg(angle[-1]).tolist(),
            "final_depth_mm": (depth[-1] * 1000).tolist(),
            "expected_depth_mm": SEAT_TRAVEL * 1000,
            "max_stop_overlap_mm": (max_stop_overlap * 1000).tolist(),
            "max_pitch_error_mm": (pitch_error * 1000).tolist(),
        }
