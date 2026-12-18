"""Newton multi-view export with the legacy MV-SAM3D output contract.

The directory layout, PNG numbering, RGBA-mask convention, NPZ keys, dtypes,
and tensor layouts intentionally match the original PyBullet collector.
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import warp as wp
from PIL import Image

from newton.sensors import SensorCamera

if __package__ in (None, ""):
    from BookshelfStackSim import BookshelfStackSim
    from BulbAssemblySim import BulbAssemblySim
    from CupOnRackSim import CupOnRackSim
    from KitchenStackSim import KitchenStackSim
    from LaptopSupportSim import LaptopSupportSim
    from Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS
    from src.config import load_config
    from src.mesh_utils import matrix_to_transform
    from utility import (
        build_scene_level_points, convert_save_glb, convert_save_ply,
        depth_to_pointmap, downsample_points, pointmap_to_sam3d_format,
    )
else:
    from .BookshelfStackSim import BookshelfStackSim
    from .BulbAssemblySim import BulbAssemblySim
    from .CupOnRackSim import CupOnRackSim
    from .KitchenStackSim import KitchenStackSim
    from .LaptopSupportSim import LaptopSupportSim
    from .Base_Simulation import PANDA_DEFAULT_JOINT_POSITIONS
    from .src.config import load_config
    from .src.mesh_utils import matrix_to_transform
    from .utility import (
        build_scene_level_points, convert_save_glb, convert_save_ply,
        depth_to_pointmap, downsample_points, pointmap_to_sam3d_format,
    )

MV_DEFAULT_INITIAL_EE_Z_LIFT = 0.30


class _MultiViewCapture:
    """Capture a settled WorldSampler scene from a deterministic camera orbit."""

    def __init__(
        self,
        viewer=None,
        num_views: int = 8,
        initial_ee_z_lift: float = MV_DEFAULT_INITIAL_EE_Z_LIFT,
        **sim_kwargs,
    ):
        initial_ee_z_lift = float(initial_ee_z_lift)
        if not np.isfinite(initial_ee_z_lift) or initial_ee_z_lift < 0.0:
            raise ValueError("initial_ee_z_lift must be finite and non-negative")
        sim_kwargs.setdefault("joint_positions", PANDA_DEFAULT_JOINT_POSITIONS)
        sim_kwargs.setdefault("initial_ee_z_offset", initial_ee_z_lift)
        super().__init__(viewer=viewer, **sim_kwargs)
        self._mv_sensor_camera = None
        self.num_views = int(num_views)
        if self.num_views < 1:
            raise ValueError("num_views must be positive")
        # Preserve the exact angle generation used by the previous collector.
        self.view_angles = np.linspace(
            45.0, 405.0, self.num_views, endpoint=False, dtype=np.float32
        )

    @staticmethod
    def get_intrinsics(
        fov: float, aspect: float, width: int, height: int
    ) -> Tuple[float, float, float, float]:
        fx = width / (2.0 * aspect * np.tan(np.radians(fov / 2.0)))
        fy = height / (2.0 * np.tan(np.radians(fov / 2.0)))
        return float(fx), float(fy), width / 2.0, height / 2.0

    @staticmethod
    def get_extrinsics(view_matrix: np.ndarray) -> np.ndarray:
        """Convert an OpenGL world-to-camera matrix to OpenCV camera-to-world."""
        view_matrix = np.asarray(view_matrix, dtype=np.float32).reshape(4, 4)
        cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        return (np.linalg.inv(view_matrix) @ cv_to_gl).astype(np.float32)

    @staticmethod
    def intrinsics_from_fov(
        width: int, height: int, fov_y_deg: float
    ) -> Tuple[float, float, float, float]:
        fov_y = np.deg2rad(fov_y_deg)
        fy = (height / 2.0) / np.tan(fov_y / 2.0)
        fx = fy
        return float(fx), float(fy), (width - 1) / 2.0, (height - 1) / 2.0

    @staticmethod
    def _camera_to_world(
        angle_deg: float,
        camera_target,
        camera_distance: float,
        camera_pitch: float,
    ) -> np.ndarray:
        """Build an OpenCV camera-to-world pose for an orbit view."""
        target = np.asarray(camera_target, dtype=np.float32)
        azimuth = np.deg2rad(float(angle_deg))
        pitch = np.deg2rad(float(camera_pitch))
        offset = float(camera_distance) * np.asarray(
            [
                np.cos(pitch) * np.cos(azimuth),
                np.cos(pitch) * np.sin(azimuth),
                -np.sin(pitch),
            ],
            dtype=np.float32,
        )
        eye = target + offset
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.asarray([0.0, 0.0, 1.0], dtype=np.float32))
        if np.linalg.norm(right) < 1.0e-6:
            right = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        down /= np.linalg.norm(down)
        extrinsic = np.eye(4, dtype=np.float32)
        extrinsic[:3, :3] = np.stack([right, down, forward], axis=1)
        extrinsic[:3, 3] = eye
        return extrinsic

    def _build_camera_matrices(
        self,
        angle_deg: float,
        width: int,
        height: int,
        fov_y: float,
        camera_target=(0.4, 0.0, 0.2),
        camera_distance: float = 0.7,
        camera_pitch: float = -35.0,
        camera_roll: float = 0.0,
        near: float = 0.01,
        far: float = 3.0,
    ):
        del camera_roll, near, far
        fx, fy, cx, cy = self.intrinsics_from_fov(width, height, fov_y)
        intrinsic = np.asarray(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        extrinsic = self._camera_to_world(
            angle_deg, camera_target, camera_distance, camera_pitch
        )
        cv_to_newton = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        camera_transform = matrix_to_transform(extrinsic @ cv_to_newton)
        return camera_transform, intrinsic, extrinsic

    def _render_rgb_depth_mask(
        self,
        camera_transform,
        intrinsic: np.ndarray,
        width: int,
        height: int,
        near: float,
        far: float,
        world_id: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_sensor_camera()
        # Orbit views have arbitrary resolutions and poses; keep them separate
        # from the bound agent/wrist Model Cameras used by policy observations.
        if self._mv_sensor_camera is None:
            self._mv_sensor_camera = SensorCamera(self.model)
            self._mv_sensor_camera.default_render_config.enable_shadows = True
            self._mv_sensor_camera.default_render_config.enable_textures = True
        sensor = self._mv_sensor_camera
        camera_transforms = wp.array(
            [camera_transform], dtype=wp.transform, device=self.device
        )
        rays = SensorCamera.compute_camera_rays_pinhole_opencv(
            width,
            height,
            fx=float(intrinsic[0, 0]),
            fy=float(intrinsic[1, 1]),
            cx=float(intrinsic[0, 2]),
            cy=float(intrinsic[1, 2]),
            device=self.device,
        )
        color = sensor.allocate_image_color(1, width, height)
        depth = sensor.allocate_image_depth_forward(1, width, height)
        shape_index = sensor.allocate_image_shape_index(
            1, width, height
        )
        world_indices = wp.array(
            [int(world_id)], dtype=wp.int32, device=self.device
        )
        self.model.bvh_refit_shapes(self.state_0)
        light = self.lightingDRs[int(world_id)].light_cfg
        direction = np.asarray(light["lightDirection"], dtype=np.float32)
        direction /= max(float(np.linalg.norm(direction)), 1.0e-8)
        sensor.create_default_light(
            direction=wp.vec3(*(-direction)),
            enable_shadows=bool(light.get("enable_shadows", light.get("shadow", 1))),
        )
        sensor.update(
            self.state_0,
            camera_transforms,
            rays,
            color_image=color,
            forward_depth_image=depth,
            shape_index_image=shape_index,
            world_indices=world_indices,
        )
        rgb = self._unpack_color_batch(color)[0]
        rgb = self._apply_lighting_lut(
            rgb, self._lighting_luts[int(world_id)]
        )
        depth_np = depth.numpy()[0].astype(np.float32, copy=True)
        valid = np.isfinite(depth_np) & (depth_np >= float(near)) & (
            depth_np <= float(far)
        )
        depth_np[~valid] = float(far)
        return rgb, depth_np, shape_index.numpy()[0].copy()

    def _save_object_masks(
        self,
        shape_indices: np.ndarray,
        view_idx: int,
        output_dir: Path,
        world_id: int,
    ) -> Dict[str, str]:
        saved = {}
        for object_name in self.object_shape_indices:
            mask_dir = output_dir / object_name
            mask_dir.mkdir(parents=True, exist_ok=True)
            shape_id = int(self.object_shape_indices[object_name][int(world_id)])
            mask = shape_indices == shape_id
            rgba_mask = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba_mask[mask, :3] = 255
            rgba_mask[mask, 3] = 255
            mask_file = mask_dir / f"{view_idx + 1:01d}.png"
            Image.fromarray(rgba_mask, mode="RGBA").save(mask_file)
            saved[object_name] = str(mask_file)
        return saved

    def collect_multi_view_observations(
        self,
        output_dir: str,
        width: int = 224,
        height: int = 224,
        fov_y: float = 60.0,
        near: float = 0.01,
        far: float = 3.0,
        camera_target=(0.4, 0.0, 0.18),
        camera_distance: float = 0.7,
        camera_pitch: float = -35.0,
        output_file: Optional[str] = None,
        process_res: Optional[int] = None,
        world_id: int = 0,
        camera_azimuths: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        if not 0 <= int(world_id) < self.world_count:
            raise IndexError(f"world_id must be in [0, {self.world_count})")
        if width < 1 or height < 1:
            raise ValueError("width and height must be positive")
        if not 0.0 < near < far:
            raise ValueError("expected 0 < near < far")
        view_angles = self.view_angles
        if camera_azimuths is not None:
            view_angles = np.asarray(camera_azimuths, dtype=np.float32)
            if view_angles.shape != (self.num_views,) or not np.all(np.isfinite(view_angles)):
                raise ValueError("camera_azimuths must contain one finite angle per view")
        # Re-check immediately before capture.  A timeout raises, so no image
        # can be written from a scene whose movable objects are still active.
        self.wait_for_scene_stability(print_velocities=True)
        output_dir = Path(output_dir)
        image_dir = output_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        rgb_images: List[np.ndarray] = []
        depth_maps: List[np.ndarray] = []
        intrinsics: List[np.ndarray] = []
        extrinsics: List[np.ndarray] = []
        image_files: List[Path] = []
        mask_files: List[Dict[str, str]] = []

        for index, angle in enumerate(view_angles):
            transform, intrinsic, extrinsic = self._build_camera_matrices(
                angle_deg=float(angle),
                width=width,
                height=height,
                fov_y=fov_y,
                camera_target=camera_target,
                camera_distance=camera_distance,
                camera_pitch=camera_pitch,
                near=near,
                far=far,
            )
            rgb, depth, shape_indices = self._render_rgb_depth_mask(
                transform,
                intrinsic,
                width,
                height,
                near,
                far,
                int(world_id),
            )
            image_file = image_dir / f"{index + 1:01d}.png"
            Image.fromarray(rgb).save(image_file)
            rgb_images.append(rgb)
            depth_maps.append(depth)
            intrinsics.append(intrinsic)
            extrinsics.append(extrinsic)
            image_files.append(image_file)
            mask_files.append(
                self._save_object_masks(
                    shape_indices, index, output_dir, int(world_id)
                )
            )

        rgb = np.stack(rgb_images).astype(np.uint8)
        depth = np.stack(depth_maps).astype(np.float32)
        intrinsics_array = np.stack(intrinsics).astype(np.float32)
        extrinsics_array = np.stack(extrinsics).astype(np.float32)
        pointmaps = np.stack(
            [
                depth_to_pointmap(depth[index], intrinsics_array[index])
                for index in range(depth.shape[0])
            ]
        ).astype(np.float32)
        pointmaps_sam3d = np.stack(
            [pointmap_to_sam3d_format(pointmap) for pointmap in pointmaps]
        ).astype(np.float32)

        scene_points = build_scene_level_points(
            pointmaps,
            rgb=rgb,
            extrinsics=extrinsics_array,
            max_camera_distance=1.5,
        )
        scene_points = downsample_points(scene_points, voxel_size=0.005)
        convert_save_glb(scene_points, output_dir / "scene.glb")
        convert_save_ply(
            pointmaps[0].reshape(-1, 3), output_dir / "view0_pointcloud.ply"
        )

        output_file = str(
            output_dir / "da3_output.npz"
            if output_file is None
            else Path(output_file)
        )
        if process_res is None:
            process_res = int(width)
        np.savez(
            output_file,
            depth=depth,
            pointmaps=pointmaps,
            pointmaps_sam3d=pointmaps_sam3d,
            extrinsics=extrinsics_array,
            extrinsics_convention=np.asarray("camera_to_world"),
            scene_coordinate_system=np.asarray("newton_world"),
            intrinsics=intrinsics_array,
            image_files=np.asarray([str(path) for path in image_files]),
            mask_files=np.asarray([json.dumps(paths) for paths in mask_files]),
            process_res=process_res,
            view_angles=view_angles,
        )
        return {
            "rgb": rgb,
            "depth": depth,
            "pointmaps": pointmaps,
            "pointmaps_sam3d": pointmaps_sam3d,
            "extrinsics": extrinsics_array,
            "extrinsics_convention": "camera_to_world",
            "scene_coordinate_system": "newton_world",
            "intrinsics": intrinsics_array,
            "image_files": [str(path) for path in image_files],
            "mask_files": mask_files,
            "output_file": output_file,
        }


class MV_Sim(_MultiViewCapture, CupOnRackSim):
    """CupOnRack simulation and its legacy multi-view export."""


class MV_KitchenStackSim(_MultiViewCapture, KitchenStackSim):
    """Kitchen stack simulation and multi-view export."""


class MV_BookshelfStackSim(_MultiViewCapture, BookshelfStackSim):
    """Bookshelf and floor stack simulation and multi-view export."""


class MV_BulbAssemblySim(_MultiViewCapture, BulbAssemblySim):
    """Capture the settled starting state of the bulb assembly scene."""


class MV_LaptopSupportSim(_MultiViewCapture, LaptopSupportSim):
    """Capture the settled laptop and both supports."""


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().with_name("Config_CupOnRack.yaml")),
    )
    parser.add_argument("--output_dir")
    parser.add_argument(
        "--num_views", type=int, help="Defaults to the configured azimuth count or 4."
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--fov_y", type=float, default=60.0)
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--far", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world_id", type=int, default=0)
    parser.add_argument(
        "--initial_ee_z_lift",
        type=float,
        default=MV_DEFAULT_INITIAL_EE_Z_LIFT,
    )
    return parser


def main():
    args = build_argparser().parse_args()
    config = load_config(args.config)
    simulation = config.get("simulation", "CupOnRackSim")
    collectors = {
        "CupOnRackSim": (MV_Sim, "./dataset/ExtractCupOnRack"),
        "Sim_CupOnRack": (MV_Sim, "./dataset/ExtractCupOnRack"),
        "KitchenStackSim": (MV_KitchenStackSim, "./dataset/KitchenStack"),
        "BookshelfStackSim": (MV_BookshelfStackSim, "./dataset/BookshelfStack"),
        "BulbAssemblySim": (MV_BulbAssemblySim, "./dataset/BulbAssembly"),
        "LaptopSupportSim": (MV_LaptopSupportSim, "./dataset/LaptopSupport"),
    }
    if simulation not in collectors:
        raise ValueError(f"No multi-view collector for {simulation!r}")
    collector, default_output_dir = collectors[simulation]
    multi_view_config = config.get("multi_view", {})
    camera_azimuths = multi_view_config.get("camera_azimuths")
    num_views = args.num_views
    if num_views is None:
        num_views = len(camera_azimuths) if camera_azimuths is not None else 4
    sim_config = deepcopy(config.get("sim_init", {}))
    sim_config.update(
        world_count=1,
        world_seeds=[args.seed],
        seed=args.seed,
        viewer=None,
    )
    sim = collector(
        num_views=num_views,
        initial_ee_z_lift=args.initial_ee_z_lift,
        **sim_config,
    )
    sim.make_scene(**deepcopy(config["make_scene"]))
    result = sim.collect_multi_view_observations(
        output_dir=args.output_dir or default_output_dir,
        width=args.width,
        height=args.height,
        fov_y=args.fov_y,
        near=args.near,
        far=args.far,
        world_id=args.world_id,
        **multi_view_config,
    )
    print(f"Saved multi-view observations to: {result['output_file']}")


if __name__ == "__main__":
    main()
