"""Passive bookshelf and floor-stack scene built from the approved preview meshes."""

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


ASSET = (
    Path(__file__).resolve().parent / "objects/bookshelf_stack/bookshelf_and_books.glb"
)
BOOK_EXTENTS = {
    "shelf_upright": (0.035, 0.180, 0.235),
    "shelf_leaning": (0.032, 0.174, 0.216),
    "floor_stack_bottom": (0.038, 0.156, 0.238),
    "floor_stack_top": (0.035, 0.151, 0.219),
    "floor_leaning": (0.028, 0.158, 0.226),
}
# Board centers and full extents from the approved open-top bookshelf.
SHELF_BOARDS = (
    ("left", (-0.278, 0.034, 0.175), (0.024, 0.232, 0.350)),
    ("right", (0.008, 0.034, 0.175), (0.024, 0.232, 0.350)),
    ("board", (-0.135, 0.034, 0.067), (0.262, 0.232, 0.026)),
    ("back", (-0.135, 0.142, 0.208), (0.262, 0.016, 0.284)),
)
SUPPORT_EDGES = {
    "shelf_board_to_upright_book": ("bookshelf", "board", "shelf_upright", None),
    "side_panel_to_upright_book": ("bookshelf", "left", "shelf_upright", None),
    "shelf_board_to_leaning_book": ("bookshelf", "board", "shelf_leaning", None),
    "upright_book_to_shelf_leaning_book": (
        "shelf_upright",
        None,
        "shelf_leaning",
        None,
    ),
    "floor_to_bottom_book": ("floor", None, "floor_stack_bottom", None),
    "bottom_book_to_top_book": ("floor_stack_bottom", None, "floor_stack_top", None),
    "floor_to_leaning_book": ("floor", None, "floor_leaning", None),
    "top_book_to_floor_leaning_book": ("floor_stack_top", None, "floor_leaning", None),
}


def _pose(pos):
    return wp.transform(wp.vec3(*pos), wp.quat_identity())


class BookshelfStackSim(SupportSceneMixin, BaseSimulation):
    """Five free books supported by a fixed open-top shelf and the floor."""

    support_names = tuple(SUPPORT_EDGES)
    support_by_bodies = index_support_regions(SUPPORT_EDGES.values())

    def __init__(
        self, viewer=None, joint_positions=PANDA_DEFAULT_JOINT_POSITIONS, **kwargs
    ):
        super().__init__(viewer=viewer, joint_positions=joint_positions, **kwargs)

    def make_scene(
        self,
        mesh_path=ASSET,
        cluster_offset=(0.39, 0.0, 0.0),
        show_robot=False,
        settle_steps=720,
        settle_min_steps=240,
    ):
        self.settle_steps = int(settle_steps)
        self.settle_min_steps = int(settle_min_steps)
        self.settle_consecutive_steps = 24
        self.linear_threshold = 0.002
        self.angular_threshold = 0.04
        if (
            not 24 <= self.settle_steps
            or not 0 <= self.settle_min_steps <= self.settle_steps
        ):
            raise ValueError("The settling window must fit within settle_steps")

        robot = self.build_franka(tuple(self.offset))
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
            mu=0.8,
            mu_torsional=0.002,
            mu_rolling=0.0005,
            gap=0,
            margin=0,
            restitution=0,
            is_visible=False,
        )
        self.solver_options = {
            "impratio": 5.0,
            "iterations": 30,
            "enable_multiccd": True,
        }
        self.rigid_contact_max_per_world = 192
        self._object_body_ids = {name: [] for name in BOOK_EXTENTS}
        self.object_shape_indices = {name: [] for name in ("bookshelf", *BOOK_EXTENTS)}
        self._collision_shapes = {}
        assets = load_textured_mesh_assets(mesh_path, ("bookshelf", *BOOK_EXTENTS))
        origin = self.offset + np.asarray(cluster_offset)
        floor = newton.Mesh.create_box(1.4, 1.4, 0.02, compute_inertia=False)

        for world_id in range(self.world_count):
            scene.begin_world()
            robot_start = scene.body_count
            scene.add_builder(robot)
            self.add_world_cameras(scene, world_id, robot_start)
            ground = scene.add_ground_plane(
                height=float(origin[2]),
                cfg=contact_cfg,
                label="floor_contact",
            )
            self._collision_shapes[ground] = (world_id, "floor", "surface")
            scene.add_shape_mesh(
                -1,
                mesh=floor,
                cfg=visual_cfg,
                color=(0.72, 0.70, 0.66),
                xform=_pose(origin + [0, 0, -0.02]),
                label="floor_visual",
            )
            shelf_visual, _ = assets["bookshelf"]
            shelf_shape = scene.add_shape_mesh(
                -1,
                mesh=shelf_visual,
                cfg=visual_cfg,
                color=(1, 1, 1),
                xform=_pose(origin),
                label="bookshelf_visual",
            )
            self.object_shape_indices["bookshelf"].append(shelf_shape)
            for region, center, extents in SHELF_BOARDS:
                shape = self._add_box(
                    scene, -1, extents, contact_cfg, region, origin + center
                )
                self._collision_shapes[shape] = (world_id, "bookshelf", region)

            for name, extents in BOOK_EXTENTS.items():
                visual, local_transform = assets[name]
                transform = local_transform.copy()
                transform[:3, 3] += origin
                dimensions = np.asarray(extents)
                mass = 680.0 * np.prod(dimensions)
                squared = dimensions**2
                inertia = np.diag(mass * (squared.sum() - squared) / 12)
                body = scene.add_body(
                    xform=matrix_to_transform(transform),
                    mass=mass,
                    inertia=wp.mat33(inertia),
                    lock_inertia=True,
                    label=name,
                )
                self._object_body_ids[name].append(body)
                shape = scene.add_shape_mesh(
                    body,
                    mesh=visual,
                    cfg=visual_cfg,
                    color=(1, 1, 1),
                    label=f"{name}_visual",
                )
                self.object_shape_indices[name].append(shape)
                shape = self._add_box(scene, body, extents, contact_cfg, name)
                self._collision_shapes[shape] = (world_id, name, "book")
            scene.end_world()

        self._body_indices = np.asarray(list(self._object_body_ids.values())).T
        self.object_body_index = self._object_body_ids["shelf_leaning"][0]
        self.finalize(robot, scene)
        self.scene_settle_result = self.wait_for_scene_stability()

    @staticmethod
    def _add_box(scene, body, extents, config, name, origin=(0, 0, 0)):
        hx, hy, hz = np.asarray(extents) / 2
        return scene.add_shape_box(
            body,
            xform=_pose(origin),
            hx=hx,
            hy=hy,
            hz=hz,
            cfg=config,
            label=f"{name}_contact",
            custom_attributes={"mujoco:condim": 6},
        )

    def _upright_stack(self, poses):
        # World-Z projection of the five books' local long axes. This checks
        # upright, leaning, and flat poses independently of their yaw.
        up_z = 1 - 2 * np.sum(poses[..., 3:5] ** 2, axis=-1)
        nominal = [1.0, np.cos(np.deg2rad(23)), 0.0, 0.0, 0.5]
        return np.all(np.abs(up_z - nominal) < 0.13, axis=1)
