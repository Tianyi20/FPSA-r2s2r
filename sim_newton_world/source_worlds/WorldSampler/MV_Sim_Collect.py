import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pybullet as p
import pybullet_data as pd
from PIL import Image

from CupOnRackSim import CupOnRackSim
from utility import (
    depth_to_pointmap, pointmap_to_sam3d_format, 
    visualize_point_cloud, transform_pcd,
    downsample_points, convert_save_glb,
    build_scene_level_points, convert_save_ply
    )
from icecream import ic
"""
Capture partial GT data:
- RGB images from multiple views
- depth maps
- pointmaps (3D coordinates in camera space)
- camera extrinsics and intrinsics
- visualization files (optional)

Camera -- multi-views:
- 8 views or 4 views, it can be switched
- 360 degrees in total, with equal angle difference
"""


class MV_Sim(CupOnRackSim):
    def __init__(
        self,
        bullet_client,
        offset=(0.0, 0.0, 0.0),
        num_views: int = 8,
        cluster_offset=(0.4, 0.35, 0.0),
        z_axis_rotation: float = math.pi / 2,
    ):
        super().__init__(
            bullet_client=bullet_client,
            offset=offset,
            cluster_offset=cluster_offset,
            z_axis_rotation=z_axis_rotation,
        )
        self.num_views = int(num_views)
        self.view_angles = np.linspace(0, 270, self.num_views, endpoint=False)  # in degrees

    @staticmethod
    def get_intrinsics(fov: float, aspect: float, width: int, height: int) -> Tuple[float, float, float, float]:
        fx = width / (2 * aspect * np.tan(np.radians(fov / 2)))
        fy = height / (2 * np.tan(np.radians(fov / 2)))
        cx = width / 2
        cy = height / 2
        return fx, fy, cx, cy

    @staticmethod
    def get_extrinsics(view_matrix: np.ndarray) -> np.ndarray:
        """
        Convert PyBullet OpenGL view matrix to camera-to-world pose.
        This follows the transform convention in the original pseudo-code.
        """
        view_matrix = np.asarray(view_matrix, dtype=np.float32).reshape(4, 4)
        tc = np.array(
            [
                [1, 0, 0, 0],
                [0, -1, 0, 0],
                [0, 0, -1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        ).reshape(4, 4)
        t = np.linalg.inv(view_matrix) @ tc
        return t.astype(np.float32)

    @staticmethod
    def intrinsics_from_fov(width: int, height: int, fov_y_deg: float) -> Tuple[float, float, float, float]:
        fov_y = np.deg2rad(fov_y_deg)
        fy = (height / 2.0) / np.tan(fov_y / 2.0)
        fx = fy
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        return fx, fy, cx, cy

    @staticmethod
    def _zbuffer_to_depth(zbuffer: np.ndarray, near: float, far: float) -> np.ndarray:
        zbuffer = np.asarray(zbuffer, dtype=np.float32)
        depth = far * near / (far - (far - near) * zbuffer)
        return depth.astype(np.float32)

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
    ) -> Tuple[List[float], List[float], np.ndarray, np.ndarray]:
        view = self.bullet_client.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(camera_target),
            distance=float(camera_distance),
            yaw=float(angle_deg),
            pitch=float(camera_pitch),
            roll=float(camera_roll),
            upAxisIndex=2,
        )
        proj = self.bullet_client.computeProjectionMatrixFOV(
            fov=float(fov_y),
            aspect=float(width) / float(height),
            nearVal=float(near),
            farVal=float(far),
        )

        fx, fy, cx, cy = self.intrinsics_from_fov(width, height, fov_y)
        camera_intrinsic = np.array(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32
        )
        vm = np.array(view, dtype=np.float32).reshape(4, 4, order="F")
        extrinsic = self.get_extrinsics(view_matrix=vm)
        return view, proj, camera_intrinsic, extrinsic

    def _render_rgb_depth_mask(
        self,
        width: int,
        height: int,
        view_matrix: List[float],
        proj_matrix: List[float],
        near: float,
        far: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, _, rgba, zbuffer, seg = self.bullet_client.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=self.bullet_client.ER_BULLET_HARDWARE_OPENGL,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        depth = self._zbuffer_to_depth(np.asarray(zbuffer).reshape(height, width), near, far)
        seg = np.asarray(seg, dtype=np.int32).reshape(height, width)
        return rgb, depth, seg

    def _save_object_masks(
        self,
        seg: np.ndarray,
        view_idx: int,
        output_dir: Path,
    ) -> Dict[str, str]:
        """
        Save per-object masks in the RGBA format expected by load_images_and_masks.py.

        load_mask_from_rgba() reads only the alpha channel and treats alpha > 0 as
        foreground. Therefore the saved mask image should be RGBA where:
          - foreground pixels: alpha = 255
          - background / no-mask pixels: alpha = 0 (transparent / null)

        The RGB channels are set to white for foreground and 0 for background so the
        PNG is also easy to inspect visually, but loading depends on alpha only.
        """
        object_ids = {
            "mug_tree": self.mug_tree,
            "static_cup": self.static_cup,
            "manipulated_cup": self.manipulated_cup_id,
        }
        saved = {}
        body_unique_ids = seg & ((1 << 24) - 1)

        for object_name, object_id in object_ids.items():
            mask_dir = output_dir / object_name
            mask_dir.mkdir(parents=True, exist_ok=True)

            mask = body_unique_ids == int(object_id)  # bool mask, same as loader returns
            rgba_mask = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba_mask[mask, :3] = 255    # visible foreground for manual inspection
            rgba_mask[mask, 3] = 255     # alpha > 0 => foreground in load_mask_from_rgba
            # background remains [0, 0, 0, 0], i.e. transparent / null

            # With mask_prompt!=None, loader accepts masks_dir/{image_name}.png,
            # where image_name matches images/{view_idx}.png.
            mask_file = mask_dir / f"{view_idx+1:01d}.png"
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
        camera_target=(0.4, 0.3, 0.1),
        camera_distance: float = 0.7,
        camera_pitch: float = -35.0,
        output_file: Optional[str] = None,
        process_res: Optional[int] = None,
    ) -> Dict[str, Any]:
        output_dir = Path(output_dir)
        image_dir = output_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)

        rgb_images: List[np.ndarray] = []
        depth_maps: List[np.ndarray] = []
        intrinsics: List[np.ndarray] = []
        extrinsics: List[np.ndarray] = []
        image_files: List[Path] = []
        mask_files: List[Dict[str, str]] = []

        for i, angle in enumerate(self.view_angles):
            view, proj, camera_intrinsic, extrinsic = self._build_camera_matrices(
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
            rgb, depth, seg = self._render_rgb_depth_mask(width, height, view, proj, near, far)

            image_file = image_dir / f"{i+1:01d}.png"
            Image.fromarray(rgb).save(image_file)

            rgb_images.append(rgb)
            depth_maps.append(depth)
            intrinsics.append(camera_intrinsic)
            extrinsics.append(extrinsic)
            image_files.append(image_file)
            mask_files.append(self._save_object_masks(seg, i, output_dir))

        rgb = np.stack(rgb_images, axis=0).astype(np.uint8)              # (N, H, W, 3)
        depth = np.stack(depth_maps, axis=0).astype(np.float32)          # (N, H, W)
        intrinsics = np.stack(intrinsics, axis=0).astype(np.float32)     # (N, 3, 3)
        extrinsics = np.stack(extrinsics, axis=0).astype(np.float32)     # (N, 4, 4)

        n = depth.shape[0]
        pointmaps = []
        pointmaps_sam3d = []
        for i in range(n):
            # Convert depth to pointmap (standard camera space, no coordinate transform)
            pm = depth_to_pointmap(depth[i], intrinsics[i])
            pointmaps.append(pm)
            pointmaps_sam3d.append(pointmap_to_sam3d_format(pm))

        pointmaps = np.stack(pointmaps, axis=0).astype(np.float32)              # (N, H, W, 3)
        pointmaps_sam3d = np.stack(pointmaps_sam3d, axis=0).astype(np.float32)  # (N, 3, H, W)
        
        """"Get scene level point cloud"""

        points_rgb = build_scene_level_points(pointmaps, rgb=rgb, extrinsics=extrinsics,
                                              max_camera_distance= 1.5)  # (M, 6) with XYZRGB
        print("Before downsample:", points_rgb.shape)
        # Downsample
        scene_level_points_down = downsample_points(
            points_rgb,
            voxel_size=0.005,   # 0.005 / 0.02 / 0.05
        )
        print("Scene-level points after downsample:", scene_level_points_down.shape)
        # 3. Save GLB
        scene_glb_file = output_dir / "scene.glb"
        convert_save_glb(scene_level_points_down, scene_glb_file)

        """Save meta information for MV-SAM3D"""
        if output_file is None:
            output_file = str(output_dir / "da3_output.npz") # adapt to MV-SAM3D format
        else:
            output_file = str(output_file)

        if process_res is None:
            process_res = int(width)

        # RGB saved at output_dir/images
        # Masks separately saved at output_dir/{object_name}
        # """Debug visualization view 0 for point cloud"""
        # visualize_point_cloud(pointmaps[0].reshape(-1,3))
        # ic(pointmaps.shape, pointmaps_sam3d.shape, extrinsics.shape, intrinsics.shape)
        # visualize_point_cloud(transform_pcd(pointmaps[0].reshape(-1,3), extrinsics[0]))
        convert_save_ply(pointmaps[0].reshape(-1,3), f"{output_dir}/view0_pointcloud.ply")

        np.savez(
            output_file,
            depth=depth,
            pointmaps=pointmaps,
            pointmaps_sam3d=pointmaps_sam3d,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            image_files=np.array([str(f) for f in image_files]),
            mask_files=np.array([json.dumps(m) for m in mask_files]),
            process_res=process_res,
            view_angles=self.view_angles.astype(np.float32),
        )

        return {
            "rgb": rgb,
            "depth": depth,
            "pointmaps": pointmaps,
            "pointmaps_sam3d": pointmaps_sam3d,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "image_files": [str(f) for f in image_files],
            "mask_files": mask_files,
            "output_file": output_file,
        }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="./mv_export")
    parser.add_argument("--num_views", type=int, default=6)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fov_y", type=float, default=60.0)
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--far", type=float, default=3.0)
    parser.add_argument("--gui", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()

    cid = p.connect(p.GUI if args.gui else p.DIRECT)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)
    p.setAdditionalSearchPath(pd.getDataPath())
    p.setTimeStep(1.0 / 240.0)
    p.setGravity(0, 0, -9.8)

    sim_env = MV_Sim(
        bullet_client=p,
        offset=(0.0, 0.0, 0.0),
        num_views=args.num_views,
    )
    observation_result = sim_env.collect_multi_view_observations(
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        fov_y=args.fov_y,
        near=args.near,
        far=args.far,
    )
    print(f"Saved multi-view observations to: {observation_result['output_file']}")
    
    # TODO: Save GT geometry and GT physical data
    # TODO: save GT geometry. Refer to old codes
    # TODO: save GT physical data
    # TODO: save GT input meshes pathes
    p.disconnect(cid)
