"""FPSA-authored cup grasps, converted into the archive physics frame."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sim_newton_world.PhysicsDR.core import SAM3D_LOCAL_AXIS_ROTATION
from sim_newton_world.PhysicsDR.PoseTransfer.contacts import TopologyMesh, anchor_on_mesh


class GraspPlanningError(ValueError):
    """The annotated grasp or extraction path cannot be used."""


@dataclass(frozen=True)
class CupGrasp:
    path: Path
    local_tcp: np.ndarray
    source: str
    rim_offset_deg: float = 0.0
    mirrored: bool = False


PREGRASP_DISTANCE = 0.06


def _read_tcp(data, path):
    transform = np.asarray(data.get("T_mesh_hand_tcp", data.get("T_mesh_hand")), dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
        or np.linalg.det(transform[:3, :3]) < 0
    ):
        raise GraspPlanningError(f"Invalid grasp transform: {path}")
    return transform


def load_cup_grasp(cup, base=None):
    """Resolve the annotation beside this exact mesh, never another FPSA sample."""
    mesh = Path(cup.source_path)
    path = mesh.with_name(f"{mesh.stem}_grasp.yaml")
    if mesh.stem == "result":
        path = mesh.with_name("grasp_pose.yaml")
    if not path.is_file():
        raise GraspPlanningError(f"Missing grasp annotation: {path}")
    data = yaml.safe_load(path.read_text())
    transform = _read_tcp(data, path)
    frame = data.get("reference_frame", "mesh_local_frame")
    if frame == "mesh_local_frame":
        annotated_mesh = Path(data["mesh_path"])
        if not annotated_mesh.is_absolute():
            annotated_mesh = path.parent / annotated_mesh
        if annotated_mesh.resolve() != mesh.resolve():
            raise GraspPlanningError(f"Grasp annotation references a different mesh: {path}")
        source_path = data.get("source_grasp_path")
        if base is not None and source_path and not data.get("source_grasp_frame_converted"):
            source_path = Path(source_path)
            if not source_path.is_absolute():
                source_path = path.parent / source_path
            source = yaml.safe_load(source_path.read_text())
            if source.get("reference_frame") == "newton_world":
                local = _transfer_world_grasp(cup, base, _read_tcp(source, source_path))
                return CupGrasp(path.resolve(), local, "retransferred_world_calibration")
        # The archive scales raw OBJ coordinates and rotates them by Rx(90).
        # Project the transformed basis back to SO(3) for nonuniform scale.
        linear = SAM3D_LOCAL_AXIS_ROTATION @ np.diag(cup.scale)
        local = np.eye(4)
        local[:3, 3] = linear @ transform[:3, 3]
        u, _, vt = np.linalg.svd(linear @ transform[:3, :3])
        local[:3, :3] = u @ vt
    elif frame == "newton_world":
        local = np.linalg.inv(cup.nominal_pose) @ transform
    else:
        raise GraspPlanningError(f"Unsupported grasp reference frame {frame!r}: {path}")
    return CupGrasp(path.resolve(), local, "annotation")


def _transfer_world_grasp(cup, base, world_tcp):
    """Repair legacy FPSA outputs that anchored a world-space TCP on raw OBJ coordinates."""
    local_tcp = np.linalg.solve(base.nominal_pose, world_tcp)
    source_mesh = TopologyMesh.load(base.name, base.source_path, base.scale)
    target_mesh = TopologyMesh.load(cup.name, cup.source_path, cup.scale)
    source_mesh.assert_correspondence(target_mesh)
    anchor = anchor_on_mesh(
        source_mesh, np.eye(4), local_tcp[:3, 3], -local_tcp[:3, 2],
        patch_radius=0.012,
    )
    ids = np.unique(source_mesh.faces[list(anchor.patch_face_ids)])
    old = source_mesh.vertices[ids]
    new = target_mesh.vertices[ids]
    u, _, vt = np.linalg.svd((new - new.mean(0)).T @ (old - old.mean(0)))
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = u @ vt
    local_tcp[:3, :3] = rotation @ local_tcp[:3, :3]
    local_tcp[:3, 3] = target_mesh.point(anchor.face_id, anchor.barycentric) + rotation @ (
        local_tcp[:3, 3] - anchor.local_point
    )
    return local_tcp


def grasp_retreat_axis(world_tcp_rotation):
    # Panda +Z extends from the palm toward the fingertips.
    return -world_tcp_rotation[:, 2]


def exterior_rim_grasps(grasp, assets, poses):
    """Yield annotated, mirrored and rotated alternatives on the far half of the rim."""
    cup_pose = poses["manipulated_cup"]
    cup_vertices = np.asarray(assets["manipulated_cup"].mesh.vertices)
    x_min, x_max = cup_vertices[:, 0].min(), cup_vertices[:, 0].max()
    x_center = (x_min + x_max) / 2
    side_vertices = cup_vertices[np.abs(cup_vertices[:, 0] - x_center) >= 0.48 * (x_max - x_min)]
    rim_center = np.array([x_center, np.median(side_vertices[:, 1]), 0.0])

    static_vertices = np.asarray(assets["static_cup"].mesh.vertices)
    static_center = (static_vertices.min(axis=0) + static_vertices.max(axis=0)) / 2
    static_pose = poses["static_cup"]
    static_world = static_pose[:3, :3] @ static_center + static_pose[:3, 3]
    toward_static = (cup_pose[:3, :3].T @ (static_world - cup_pose[:3, 3]) - rim_center)[:2]

    reflection = np.diag([-1.0, 1.0, 1.0])
    mirrored_tcp = grasp.local_tcp.copy()
    mirrored_tcp[:3, 3] = rim_center + reflection @ (grasp.local_tcp[:3, 3] - rim_center)
    mirrored_tcp[:3, :3] = reflection @ grasp.local_tcp[:3, :3] @ reflection

    for angle in (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0):
        rim_rotation = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        for mirrored, tcp in ((False, grasp.local_tcp), (True, mirrored_tcp)):
            radial = rim_rotation @ (tcp[:3, 3] - rim_center)
            if radial[:2] @ toward_static > 1e-10:
                continue
            local = tcp.copy()
            local[:3, 3] = rim_center + radial
            local[:3, :3] = rim_rotation @ tcp[:3, :3]
            yield replace(grasp, local_tcp=local, rim_offset_deg=angle, mirrored=mirrored)


def clear_cup_grasp(grasp, assets, poses):
    """Choose a rim grasp on the half of the mouth away from the static cup."""
    cup_pose = poses["manipulated_cup"]
    obstacles = []
    for name in ("mug_tree", "static_cup"):
        pose = poses[name]
        vertices = np.asarray(assets[name].mesh.vertices)
        obstacles.append(vertices @ pose[:3, :3].T + pose[:3, 3])
    tree = cKDTree(np.concatenate(obstacles))

    # Approximate the Panda fingertip pads and palm capsule from the MJCF
    # in TCP coordinates. Sample the insertion ray and the closing sweep.
    centers, radii = [], []
    for depth in np.linspace(-PREGRASP_DISTANCE, 0, 9):
        for side in (-1, 1):
            offsets = (0.0475, 0.02, 0.0) if depth == 0 else (0.0475,)
            for offset in offsets:
                centers.append((0.0, side * offset, depth + 0.00365))
                radii.append(0.012)
        centers.append((0.0, 0.0, depth - 0.07))
        radii.append(0.04)
    centers = np.asarray(centers)

    best, best_clearance = None, -np.inf
    for candidate in exterior_rim_grasps(grasp, assets, poses):
        world_tcp = cup_pose @ candidate.local_tcp
        distance, _ = tree.query(centers @ world_tcp[:3, :3].T + world_tcp[:3, 3])
        clearance = float(np.min(distance - radii))
        if clearance >= -0.002:
            return candidate
        if clearance > best_clearance:
            best, best_clearance = candidate, clearance
    if best is None:
        raise GraspPlanningError("No exterior rim grasp faces away from the static cup")
    return best


def peg_extraction_axis(base, cup, cup_pose, rack, rack_pose):
    """Estimate the peg axis, signed from the rack toward the hanging cup."""
    reference = np.asarray(base.mesh.vertices)
    vertices = np.asarray(cup.mesh.vertices)
    if reference.shape != vertices.shape or not np.array_equal(base.mesh.indices, cup.mesh.indices):
        raise GraspPlanningError("Peg extraction planning requires topology correspondence")
    outward = cup_pose[:3, 3] - rack_pose[:3, 3]
    handle = vertices[reference[:, 1] > 0.01].mean(axis=0)
    handle_world = cup_pose[:3, 3] + cup_pose[:3, :3] @ handle
    rack_vertices = np.asarray(rack.mesh.vertices) @ rack_pose[:3, :3].T + rack_pose[:3, 3]
    nearby = rack_vertices[np.linalg.norm(rack_vertices - handle_world, axis=1) < 0.03]
    if len(nearby) < 6:
        raise GraspPlanningError("Cannot identify the supporting peg near the cup handle")
    _, axes = np.linalg.eigh(np.cov(nearby.T))
    extraction = axes[:, -1]
    if np.dot(extraction, outward) < 0:
        extraction *= -1
    return extraction
