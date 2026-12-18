"""WorldSampler's kitchen scene with nested bowls and a two-point spoon rest."""

from __future__ import annotations

from collections import defaultdict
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

YCB_ROOT = Path("/mnt/storage/ycb")
GSO_ROOT = Path("/mnt/storage/GoogleScannedObjects")
MUG_PATH = Path("ACE_Coffee_Mug_Kristen_16_oz_cup/1/meshes/model.obj")
BOWL_NAMES = ("bottom_bowl", "middle_bowl", "top_bowl")
BOWL_COLORS = {
    "bottom_bowl": (44, 104, 88),
    "middle_bowl": (131, 179, 156),
    "top_bowl": (241, 229, 204),
}
SUPPORTS = (
    ("plate", None, "bottom_bowl", "foot"),
    ("bottom_bowl", None, "middle_bowl", None),
    ("middle_bowl", None, "top_bowl", None),
    ("top_bowl", "floor", "spoon", "head"),
    ("tall_mug", "lip", "spoon", "handle"),
)
SUPPORT_NAMES = (
    "plate_to_bottom_bowl",
    "bottom_bowl_to_middle_bowl",
    "middle_bowl_to_top_bowl",
    "top_bowl_to_spoon_head",
    "mug_rim_to_spoon_handle",
)
# Radii and heights (mm) are fitted to the centered scans. Each row is
# (inside radius, inside z, outside radius, outside z) at one cross-section.
_BOWL_WALL = (
    (44, 2.4, 44, 1.5),
    (55, 11.4, 55, 10.1),
    (62, 20.7, 62, 18.5),
    (68, 32.7, 68, 30.0),
    (72, 46, 72, 43),
    (75, 53.0, 76, 50.5),
    (79.6, 53.5, 79.6, 50.4),
)
_PLATE_WALL = (
    (76, 1.0, 76, 0),
    (83, 2.1, 83, 0.6),
    (88, 5.4, 88, 4.1),
    (96, 14.4, 96, 13),
    (110, 19, 110, 17.9),
    (129, 25, 129, 22.8),
)
_MUG_WALL = (
    (31, 6, 35, 0),
    (34, 45, 38, 45),
    (36, 90, 40.5, 90),
    (39, 124, 43.2, 124),
    (40.6, 131.8, 44.6, 131.8),
    (41.2, 133.5, 44.9, 133.5),
)


def _convex_proxy(points):
    hull = trimesh.convex.convex_hull(points)
    return newton.Mesh(
        np.asarray(hull.vertices, dtype=np.float32),
        np.asarray(hull.faces, dtype=np.int32).ravel(),
        compute_inertia=False,
    )


def _radial_proxy(sections, scale, count=24):
    """Sweep a cross-section into convex sectors, preserving the hollow center."""
    angles = np.linspace(0, 2 * np.pi, count + 1)
    radii_heights = np.asarray(sections, dtype=float).reshape(-1, 2) * (
        np.asarray(scale) / 1000
    )
    radius, height = radii_heights.T
    for a, b in zip(angles[:-1], angles[1:]):
        yield _convex_proxy(
            [
                (r * np.cos(angle), r * np.sin(angle), z)
                for angle in (a, b)
                for r, z in zip(radius, height)
            ]
        )


def _disk(radius, z0, z1, scale):
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radial_scale, height_scale = np.broadcast_to(scale, (2,))
    return _convex_proxy(
        [
            (
                radius * np.cos(a) * radial_scale,
                radius * np.sin(a) * radial_scale,
                z * height_scale,
            )
            for a in angles
            for z in (z0, z1)
        ]
    )


def _load_scan(path, center, scale=1.0, yaw=0.0):
    mesh = trimesh.load(
        path,
        file_type="glb" if path.name.endswith(".glb.orig") else None,
        force="mesh",
        process=False,
    )
    mesh.vertices = (
        Rotation.from_euler("z", yaw).apply(mesh.vertices) - center
    ) * scale
    return mesh


def _visual_mesh(mesh, *, steel=False, tint=None):
    material = mesh.visual.material
    # OBJ and glTF expose their base-color images under different attributes.
    image = getattr(material, "baseColorTexture", None)
    if image is None:
        image = getattr(material, "image", None)
    if image is None or mesh.visual.uv is None:
        raise ValueError(
            "Kitchen scan is missing its base-color texture or UV coordinates"
        )
    image = image.convert("RGB")
    image.thumbnail((2048, 2048))
    texture = np.asarray(image)
    if steel:
        # The scan captured dark and reddish surroundings on the steel.
        # Keep the baked variation and tone it toward neutral silver.
        luminance = np.asarray(image.convert("L"), dtype=np.float32)
        silver = 92 + 154 * np.sqrt(np.clip(luminance / 140, 0, 1))
        texture = np.repeat(silver.astype(np.uint8)[..., None], 3, axis=2)
    elif tint is not None:
        # The red channel has the most detail in the original red bowl scan.
        # Reuse its variation for the glaze and retain pale specular marks.
        source = np.asarray(image, dtype=np.float32)
        detail = 0.56 + source[..., 0:1] / 235
        glints = np.clip((source.min(axis=-1, keepdims=True) - 30) / 155, 0, 0.75)
        recolored = detail * np.asarray(tint)
        texture = np.clip(recolored + glints * (255 - recolored), 0, 255).astype(
            np.uint8
        )
    visual = newton.Mesh(
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int32).ravel(),
        normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
        uvs=np.asarray(mesh.visual.uv, dtype=np.float32),
        texture=texture,
        roughness=0.3 if steel else 0.45,
        metallic=0.85 if steel else 0.0,
        compute_inertia=False,
    )
    visual._texture_hash = _full_texture_hash(texture)
    return visual


def _add_scan(
    scene, name, scan, pose, mass, appearance, parts, visual_cfg, collision_cfg
):
    # Use the scanned surfaces to estimate mass distribution independently of
    # the fitted colliders. Surface quadrature gives thin objects usable inertia.
    triangles = scan.triangles
    samples = 0.5 * (triangles + np.roll(triangles, -1, axis=1))
    weights = np.repeat(scan.area_faces / (3 * scan.area), 3)
    samples = samples.reshape(-1, 3)
    com = weights @ samples
    offsets = samples - com
    moment = (offsets.T * weights) @ offsets
    inertia = mass * (np.eye(3) * np.trace(moment) - moment)
    body = scene.add_body(
        xform=pose,
        mass=mass,
        com=wp.vec3(*com),
        inertia=wp.mat33(inertia),
        label=name,
        lock_inertia=True,
    )
    visual = scene.add_shape_mesh(
        body,
        mesh=appearance,
        color=(1.0, 1.0, 1.0),
        cfg=visual_cfg,
        label=f"{name}_visual",
    )
    collisions = {
        scene.add_shape_convex_hull(
            body,
            mesh=mesh,
            cfg=collision_cfg,
            custom_attributes={"mujoco:condim": 6},
            label=f"{name}_{region}_{index}",
        ): region
        for index, (region, mesh) in enumerate(parts)
    }
    return body, visual, collisions


def _bowl_parts(scale):
    return [
        ("floor", _disk(0.039, 0.0007, 0.0025, scale)),
        *(
            ("foot", part)
            for part in _radial_proxy(
                ((36, 0, 44, 0), (36, 1.8, 44, 1.8)),
                scale,
                count=12,
            )
        ),
        *(("wall", part) for part in _radial_proxy(_BOWL_WALL[:4], scale)),
        *(("wall", part) for part in _radial_proxy(_BOWL_WALL[3:6], scale)),
        *(("lip", part) for part in _radial_proxy(_BOWL_WALL[5:], scale)),
    ]


def _spoon_parts(mesh, scale):
    # Split at the neck and then along the bent handle. A single hull would
    # fill the gap below the neck and could create a false contact on the bowl.
    limits = [-0.100, -0.045, 0.005, 0.055, 0.101]
    parts = []
    for index, (left, right) in enumerate(zip(limits[:-1], limits[1:])):
        part = mesh.slice_plane((left * scale, 0, 0), (1, 0, 0))
        part = part.slice_plane((right * scale, 0, 0), (-1, 0, 0))
        parts.append(("head" if index == 0 else "handle", _convex_proxy(part.vertices)))
    return parts


def _assets(ycb_root, gso_root):
    ycb_meshes = Path(ycb_root).expanduser() / "meshes"

    def ycb(name, center, scale=1.0, yaw=0.0):
        filename = (
            "textured.glb.orig"
            if name in {"031_spoon", "026_sponge"}
            else "textured.glb"
        )
        return _load_scan(
            ycb_meshes / name / "google_16k" / filename, center, scale, yaw
        )

    plate = ycb("029_plate", (-0.011679, 0.000039, -0.002320))
    plate_parts = [
        ("base", _disk(0.076, 0, 0.0030, 1.0)),
        *(("wall", part) for part in _radial_proxy(_PLATE_WALL[:4], 1.0)),
        *(("wall", part) for part in _radial_proxy(_PLATE_WALL[3:], 1.0)),
    ]
    yield (
        "plate",
        plate,
        (0, 0, 0.0005),
        Rotation.identity(),
        0.23,
        plate_parts,
    )

    bowl_specs = (
        ("bottom_bowl", 1.34, 1.02, 0.0039),
        ("middle_bowl", 1.26, 1.19, 0.0067),
        ("top_bowl", 1.03, 1.33, 0.0096),
    )
    for name, width_scale, height_scale, z in bowl_specs:
        bowl = ycb(
            "024_bowl",
            (-0.014796, -0.043753, -0.000125),
            (width_scale, width_scale, height_scale),
        )
        yield (
            name,
            bowl,
            (0, 0, z),
            Rotation.identity(),
            0.13 * width_scale * height_scale,
            _bowl_parts((width_scale, height_scale)),
        )

    mug_scale = 1.0
    mug = _load_scan(
        Path(gso_root).expanduser() / MUG_PATH,
        (-0.018233, -0.001134, 0.000500),
        mug_scale,
    )
    mug_parts = [
        ("base", _disk(0.035, 0, 0.007, mug_scale)),
        *(("wall", part) for part in _radial_proxy(_MUG_WALL[:5], mug_scale)),
        *(("lip", part) for part in _radial_proxy(_MUG_WALL[4:], mug_scale)),
    ]
    handle = mug.vertices[mug.vertices[:, 0] > 0.047 * mug_scale]
    for low, high in ((0.036, 0.070), (0.068, 0.100), (0.098, 0.122)):
        points = handle[
            (handle[:, 2] >= low * mug_scale) & (handle[:, 2] <= high * mug_scale)
        ]
        mug_parts.append(("handle", _convex_proxy(points)))
    yield (
        "tall_mug",
        mug,
        (0.175, 0.009, 0.0005),
        Rotation.identity(),
        0.23,
        mug_parts,
    )

    spoon_scale = 1.11
    spoon = ycb("031_spoon", (-0.022423, -0.016554, 0), spoon_scale, 0.366660)
    spoon_pose = Rotation.from_euler("xyz", (33.4, -42.4, 1.15), degrees=True)
    yield (
        "spoon",
        spoon,
        (0.086, -0.004, 0.097),
        spoon_pose,
        0.034,
        _spoon_parts(spoon, spoon_scale),
    )

    sponge = ycb("026_sponge", (-0.015220, 0.013820, 0.000570))
    yield (
        "sponge",
        sponge,
        (-0.083, 0.177, 0.001),
        Rotation.from_euler("z", 66, degrees=True),
        0.008,
        [("body", _convex_proxy(sponge.vertices))],
    )


class KitchenStackSim(SupportSceneMixin, BaseSimulation):
    """Static dataset scene whose support relationships are resolved by physics."""

    support_names = SUPPORT_NAMES
    support_by_bodies = index_support_regions(SUPPORTS)

    def __init__(
        self, viewer=None, joint_positions=PANDA_DEFAULT_JOINT_POSITIONS, **kwargs
    ):
        super().__init__(viewer=viewer, joint_positions=joint_positions, **kwargs)
        self.fpsa_object_samples = [None] * self.world_count

    def make_scene(
        self,
        ycb_root=YCB_ROOT,
        gso_root=GSO_ROOT,
        cluster_offset=(0.41, -0.09, 0.0),
        cluster_yaw_deg=105.0,
        cluster_xy_jitter=0.0,
        cluster_yaw_jitter_deg=0.0,
        show_robot=True,
        settle_steps=960,
        settle_min_steps=720,
        settle_consecutive_steps=24,
        settle_linear_velocity_threshold=0.002,
        settle_angular_velocity_threshold=0.04,
    ):
        self.settle_steps = int(settle_steps)
        self.settle_min_steps = int(settle_min_steps)
        self.settle_consecutive_steps = int(settle_consecutive_steps)
        self.linear_threshold = float(settle_linear_velocity_threshold)
        self.angular_threshold = float(settle_angular_velocity_threshold)
        if not 1 <= self.settle_consecutive_steps <= self.settle_steps:
            raise ValueError(
                "settle_consecutive_steps must be between one and settle_steps"
            )
        if not 0 <= self.settle_min_steps <= self.settle_steps:
            raise ValueError("settle_min_steps must be between zero and settle_steps")
        if (
            not np.isfinite([self.linear_threshold, self.angular_threshold]).all()
            or min(self.linear_threshold, self.angular_threshold) <= 0
        ):
            raise ValueError("settling velocity thresholds must be finite and positive")
        robot = self.build_franka(tuple(self.offset))
        if not show_robot:
            for shape_id, flags in enumerate(robot.shape_flags):
                robot.shape_flags[shape_id] = flags & ~int(newton.ShapeFlags.VISIBLE)
        scene = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
        visual_cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        collision_cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            mu=0.65,
            mu_torsional=0.0025,
            mu_rolling=0.0005,
            gap=0,
            margin=0,
            restitution=0,
            is_visible=False,
        )
        ground_cfg = newton.ModelBuilder.ShapeConfig(
            density=0,
            mu=0.75,
            mu_torsional=0.001,
            mu_rolling=0.00005,
            margin=0,
            gap=0,
            is_visible=False,
        )
        self.solver_options = {
            "impratio": 5.0,
            "iterations": 30,
            "njmax": 6400,
            "enable_multiccd": True,
        }
        self.rigid_contact_max_per_world = 320
        self.ground_heights = np.full(self.world_count, self.offset[2], dtype=float)
        self.object_shape_indices = defaultdict(list)
        self._object_body_ids = defaultdict(list)
        self._collision_shapes = {}
        assets = [
            (
                name,
                scan,
                pos,
                rot,
                mass,
                _visual_mesh(scan, steel=name == "spoon", tint=BOWL_COLORS.get(name)),
                parts,
            )
            for name, scan, pos, rot, mass, parts in _assets(ycb_root, gso_root)
        ]
        for world_id, world_seed in enumerate(self.world_seeds):
            rng = np.random.default_rng(world_seed)
            xy = rng.uniform(-cluster_xy_jitter, cluster_xy_jitter, size=2)
            yaw = cluster_yaw_deg + rng.uniform(
                -cluster_yaw_jitter_deg, cluster_yaw_jitter_deg
            )
            origin = self.offset + np.asarray(cluster_offset) + [*xy, 0]
            rotation = Rotation.from_euler("z", yaw, degrees=True)
            scene.begin_world()
            robot_start = scene.body_count
            scene.add_builder(robot)
            self.add_world_cameras(scene, world_id, robot_start)
            self._add_counter(scene, world_id, visual_cfg)
            scene.add_ground_plane(
                height=self.ground_heights[world_id],
                cfg=ground_cfg,
                label="counter_contact",
            )
            for name, scan, pos, rot, mass, visual, parts in assets:
                xform = wp.transform(
                    wp.vec3(*(origin + rotation.apply(pos))),
                    wp.quat(*(rotation * rot).as_quat()),
                )
                body, shape, collisions = _add_scan(
                    scene,
                    name,
                    scan,
                    xform,
                    mass,
                    visual,
                    parts,
                    visual_cfg,
                    collision_cfg,
                )
                self._object_body_ids[name].append(body)
                self.object_shape_indices[name].append(shape)
                self._collision_shapes.update(
                    {
                        shape_id: (world_id, name, region)
                        for shape_id, region in collisions.items()
                    }
                )
            scene.end_world()
        self._body_indices = np.asarray(list(self._object_body_ids.values())).T
        self._bowl_columns = [
            list(self._object_body_ids).index(name) for name in BOWL_NAMES
        ]
        self.object_body_index = self._object_body_ids["spoon"][0]
        self.finalize(robot, scene)
        self.scene_settle_result = self.wait_for_scene_stability()

    def _add_counter(self, scene, world_id, cfg):
        height = self.ground_heights[world_id]
        counter = newton.Mesh.create_box(1.2, 1.2, 0.025, compute_inertia=False)
        counter.roughness = 0.9
        scene.add_shape_mesh(
            -1,
            mesh=counter,
            cfg=cfg,
            color=(0.71, 0.56, 0.37),
            label="counter",
            xform=wp.transform(
                wp.vec3(*self.offset[:2], height - 0.025), wp.quat_identity()
            ),
        )

    def _upright_stack(self, poses):
        bowls = poses[:, self._bowl_columns]
        # Z components of each bowl's local up axes, in world coordinates.
        up_z = 1 - 2 * np.sum(bowls[..., 3:5] ** 2, axis=-1)
        orientation_ok = np.all(up_z > 0.95, axis=1)
        centered = np.all(
            np.linalg.norm(np.diff(bowls[..., :2], axis=1), axis=-1) < 0.015, axis=1
        )
        return orientation_ok & centered
