"""Annotate a grasp on an MV-SAM3D mesh in the Newton world frame.

``result.obj`` is not metrically scaled or posed.  This wrapper reads the
adjacent ``params.npz``, bakes the same transform used by PhysicsDR, and then
opens the existing manual grasp editor.

Example:
    python get_initial_sam3d_grasp.py /path/to/result.obj --out grasp_pose.yaml
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Mapping

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

try:
    from . import get_initial_grasp_guess as grasp_editor
except ImportError:  # Direct execution: python get_initial_sam3d_grasp.py ...
    import get_initial_grasp_guess as grasp_editor


SCRIPT_DIR = Path(__file__).resolve().parent
SAM3D_FRAME_CONVENTION = "sam3d_object_local_rx90_scaled"
SAM3D_LOCAL_AXIS_ROTATION = Rotation.from_euler(
    "x", 90.0, degrees=True
).as_matrix()

# Make the inherited editor independent of the caller's working directory.
grasp_editor.FRANKA_HAND_OPENED_MESH_PATH = str(
    SCRIPT_DIR / "objects/franka_hand/franka_hand_opened.obj"
)


def _vector(
    params: Mapping[str, np.ndarray], key: str, size: int, params_path: Path
) -> np.ndarray:
    if key not in params:
        raise KeyError(f"{params_path} does not contain {key!r}")
    value = np.asarray(params[key], dtype=np.float64).reshape(-1)
    if value.shape != (size,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{params_path}:{key} must contain {size} finite values")
    return value


def _string(params: Mapping[str, np.ndarray], key: str, params_path: Path) -> str:
    if key not in params:
        raise KeyError(f"{params_path} does not contain {key!r}")
    value = np.asarray(params[key])
    if value.size != 1:
        raise ValueError(f"{params_path}:{key} must contain one string")
    return str(value.reshape(()).item())


def load_baked_sam3d_mesh(
    mesh_path: str | Path, params_path: str | Path | None = None
) -> o3d.geometry.TriangleMesh:
    """Load ``result.obj`` and bake it into the Newton world frame."""
    mesh_path = Path(mesh_path).expanduser().resolve()
    params_path = (
        Path(params_path).expanduser().resolve()
        if params_path is not None
        else mesh_path.with_name("params.npz")
    )
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    if not params_path.is_file():
        raise FileNotFoundError(params_path)

    mesh = o3d.io.read_triangle_mesh(str(mesh_path), enable_post_processing=True)
    if mesh.is_empty():
        raise RuntimeError(f"Cannot read mesh: {mesh_path}")

    with np.load(params_path, allow_pickle=False) as params:
        scale = _vector(params, "scale", 3, params_path)
        translation = _vector(params, "translation", 3, params_path)
        rotation_wxyz = _vector(params, "rotation", 4, params_path)
        pose_frame = _string(params, "pose_frame", params_path)
        rotation_convention = _string(params, "rotation_convention", params_path)
        local_frame_convention = _string(
            params, "local_frame_convention", params_path
        )

    if np.any(scale <= 0.0):
        raise ValueError(f"{params_path}:scale must be positive")
    if pose_frame != "newton_world":
        raise ValueError(f"{params_path}:pose_frame must be 'newton_world'")
    if rotation_convention != "wxyz":
        raise ValueError(f"{params_path}:rotation_convention must be 'wxyz'")
    if local_frame_convention != SAM3D_FRAME_CONVENTION:
        raise ValueError(
            f"{params_path}:local_frame_convention must be "
            f"{SAM3D_FRAME_CONVENTION!r}"
        )

    quaternion_xyzw = rotation_wxyz[[1, 2, 3, 0]]
    if np.linalg.norm(quaternion_xyzw) == 0.0:
        raise ValueError(f"{params_path}:rotation must be nonzero")
    world_rotation = Rotation.from_quat(quaternion_xyzw).as_matrix()

    # Keep this identical to PhysicsDR.core:
    # local = (vertices * scale) @ Rx(90 deg).T
    # world = local @ R_world.T + translation
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    vertices = (vertices * scale) @ SAM3D_LOCAL_AXIS_ROTATION.T
    vertices = vertices @ world_rotation.T + translation
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    return mesh


class Sam3DGraspEditor(grasp_editor.PandaHandEditor):
    """Use the existing UI with a pre-baked, in-memory SAM3D mesh."""

    def __init__(self, *, baked_mesh: o3d.geometry.TriangleMesh, **kwargs) -> None:
        self._sam3d_mesh_path = Path(kwargs["mesh_path"]).expanduser().resolve()
        self._baked_mesh = baked_mesh
        super().__init__(**kwargs)

    def _load_mesh(self, path: str) -> o3d.geometry.TriangleMesh:
        if Path(path).expanduser().resolve() == self._sam3d_mesh_path:
            return copy.deepcopy(self._baked_mesh)
        return super()._load_mesh(path)

    def export_data(self) -> grasp_editor.ExportPose:
        data = super().export_data()
        data.reference_frame = "newton_world"
        return data

    def _print_help(self):
        result = super()._print_help()
        print("SAM3D mesh scale and pose are baked; T_mesh_hand is in newton_world.")
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual Panda grasp editor for an unbaked MV-SAM3D result.obj"
    )
    parser.add_argument("mesh", help="path to MV-SAM3D result.obj")
    parser.add_argument(
        "--params",
        default=None,
        help="params.npz path (default: next to the input mesh)",
    )
    parser.add_argument("--out", default="grasp_pose.yaml", help="output .yaml/.json")
    parser.add_argument("--x", type=float, default=None, help="initial Newton-world x")
    parser.add_argument("--y", type=float, default=None, help="initial Newton-world y")
    parser.add_argument("--z", type=float, default=None, help="initial Newton-world z")
    parser.add_argument("--roll", type=float, default=180.0, help="initial roll (deg)")
    parser.add_argument("--pitch", type=float, default=0.0, help="initial pitch (deg)")
    parser.add_argument("--yaw", type=float, default=0.0, help="initial yaw (deg)")
    parser.add_argument(
        "--opening", type=float, default=grasp_editor.DEFAULT_OPENING
    )
    parser.add_argument("--pregrasp-opening", type=float, default=0.06)
    parser.add_argument("--no-bbox", action="store_true")
    parser.add_argument("--frame-size", type=float, default=0.06)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mesh_path = Path(args.mesh).expanduser().resolve()
    params_path = (
        Path(args.params).expanduser().resolve()
        if args.params is not None
        else mesh_path.with_name("params.npz")
    )
    baked_mesh = load_baked_sam3d_mesh(mesh_path, params_path)

    if args.x is None or args.y is None or args.z is None:
        t0, rotation0 = grasp_editor.auto_init_from_bbox(baked_mesh)
        rpy0 = grasp_editor.rpy_from_matrix(rotation0)
        init_xyz = tuple(float(value) for value in t0)
        init_rpy_deg = tuple(float(np.rad2deg(value)) for value in rpy0)
    else:
        init_xyz = (args.x, args.y, args.z)
        init_rpy_deg = (args.roll, args.pitch, args.yaw)

    print(f"[sam3d] mesh={mesh_path}")
    print(f"[sam3d] params={params_path}")
    print("[sam3d] baked frame=newton_world")
    Sam3DGraspEditor(
        baked_mesh=baked_mesh,
        mesh_path=str(mesh_path),
        out_path=args.out,
        init_xyz=init_xyz,
        init_rpy_deg=init_rpy_deg,
        init_opening=args.opening,
        pregrasp_opening=args.pregrasp_opening,
        show_bbox=not args.no_bbox,
        frame_size=args.frame_size,
    ).run()


if __name__ == "__main__":
    main()
