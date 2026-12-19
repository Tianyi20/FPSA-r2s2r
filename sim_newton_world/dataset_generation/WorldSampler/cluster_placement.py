"""Solve the rigid cluster transform from a grasp target that faces HOME."""

import numpy as np
from sim_newton_world.Archive_Loader import ArchiveLoader
from .grasp_geometry import GraspPlanningError, grasp_retreat_axis


def place_cluster(
    poses,
    rng,
    *,
    grasp_local_tcp,
    home_tcp_xy,
    grasp_anchor_xy,
    randomize,
    x_jitter,
    y_jitter,
):
    """Place the grasp at a sampled XY while preserving height and cluster geometry."""
    if grasp_anchor_xy is None:
        return poses, np.eye(4)

    grasp_xy = np.array(grasp_anchor_xy, dtype=float, copy=True)
    if grasp_xy.shape != (2,) or not np.isfinite(grasp_xy).all():
        raise ValueError("grasp_anchor_xy must contain two finite coordinates")
    if randomize:
        jitter = np.array([x_jitter, y_jitter], dtype=float)
        grasp_xy += rng.uniform(-jitter, jitter)

    source_tcp = poses["manipulated_cup"] @ grasp_local_tcp
    retreat_xy = grasp_retreat_axis(source_tcp[:3, :3])[:2]
    toward_home = home_tcp_xy - grasp_xy
    if np.linalg.norm(retreat_xy) < 1e-6 or np.linalg.norm(toward_home) < 1e-6:
        raise GraspPlanningError("Grasp and HOME must define nonzero horizontal approach rays")
    yaw = np.arctan2(toward_home[1], toward_home[0]) - np.arctan2(
        retreat_xy[1], retreat_xy[0]
    )
    pivot = source_tcp[:3, 3]
    translation = np.r_[grasp_xy - pivot[:2], 0.0]
    return ArchiveLoader.transform_cluster(poses, translation, yaw, pivot)
