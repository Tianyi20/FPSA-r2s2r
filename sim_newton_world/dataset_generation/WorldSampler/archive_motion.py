"""Plan the approach to a settled archive grasp using a swept hand envelope."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from .grasp_geometry import PREGRASP_DISTANCE, grasp_retreat_axis


_HAND_CENTERS = np.array(
    [[0, 0, -0.093], [0, 0, -0.061]]
    + [[0, side * lateral, depth] for side in (-1, 1)
       for lateral, depth in ((0.039, -0.072), (0.065, -0.067), (0.086, -0.062))]
    + [[0, side * 0.053, depth] for side in (-1, 1) for depth in (-0.033, -0.016, 0.002)]
)
_HAND_RADII = np.array([0.038, 0.035] + [0.028, 0.023, 0.016] * 2 + [0.013] * 6)
_FINGER_SIDES = np.repeat([-1, 1], 3)


class ApproachClearance:
    def __init__(self, assets, poses):
        points = []
        for name in ("mug_tree", "static_cup"):
            pose = poses[name]
            vertices = np.asarray(assets[name].mesh.vertices)
            points.append(vertices @ pose[:3, :3].T + pose[:3, 3])
        self.tree = cKDTree(np.concatenate(points))

    def sweep(self, start, end, start_quat, end_quat, start_opening, end_opening):
        rotations = Rotation.from_quat([start_quat, end_quat])
        angle = (rotations[0].inv() * rotations[1]).magnitude()
        steps = 1 + max(1, int(np.ceil(max(np.linalg.norm(end - start) / 0.008, angle / 0.12))))
        samples = np.linspace(0.0, 1.0, steps)
        bases = Slerp([0, 1], rotations)(samples).as_matrix()
        origins = start + samples[:, None] * (end - start)
        openings = start_opening + samples * (end_opening - start_opening)
        points = np.broadcast_to(_HAND_CENTERS, (steps, *_HAND_CENTERS.shape)).copy()
        points[:, -len(_FINGER_SIDES):, 1] += (openings[:, None] - 0.04) * _FINGER_SIDES
        centers = points @ bases.transpose(0, 2, 1) + origins[:, None, :]
        distances, _ = self.tree.query(centers)
        return float(np.min(distances - _HAND_RADII))


def plan_approach(clearance, home, home_quat, grasp, grasp_quat, opening):
    """Return transit, alignment and pregrasp waypoints, and their minimum clearance."""
    retreat = grasp_retreat_axis(Rotation.from_quat(grasp_quat).as_matrix())
    pregrasp = grasp + PREGRASP_DISTANCE * retreat
    lateral = np.array([-retreat[1], retreat[0], 0.0])
    insertion = clearance.sweep(pregrasp, grasp, grasp_quat, grasp_quat, opening, opening)
    closing = clearance.sweep(grasp, grasp, grasp_quat, grasp_quat, opening, 0.0)
    best, best_score = None, -np.inf
    for extra, offset in ((0.025, 0), (0.075, 0), (0.0, 0), (0.05, 0.05), (0.05, -0.05)):
        align = pregrasp + extra * retreat + offset * lateral
        for height in (0.34, 0.40):
            transit = align.copy()
            transit[2] = max(height, align[2] + 0.10)
            score = min(
                insertion,
                closing,
                clearance.sweep(home, transit, home_quat, grasp_quat, 0.04, opening),
                clearance.sweep(transit, align, grasp_quat, grasp_quat, opening, opening),
                clearance.sweep(align, pregrasp, grasp_quat, grasp_quat, opening, opening),
            )
            if score > best_score:
                best = np.array([transit, align, pregrasp])
                best_score = score
            if score >= 0.002:
                return best, best_score
    return best, best_score
