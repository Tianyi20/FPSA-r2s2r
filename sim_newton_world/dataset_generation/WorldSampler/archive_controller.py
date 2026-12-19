"""CUDA waypoint controller for approach, body grasp, unhook and extraction."""

import warp as wp
from source_worlds.WorldSampler.Base_Simulation import PANDA_OPEN_POSITION


APPROACH_PHASES = ("home", "transit", "align", "pregrasp", "grasp", "close", "unhook", "extract")
APPROACH_DURATIONS = (0.05, 2.5, 2.0, 1.0, 1.5, 1.0, 0.75, 2.0)
GRASP_PHASE = APPROACH_PHASES.index("grasp")
CLOSE_PHASE = APPROACH_PHASES.index("close")


@wp.kernel(enable_backward=False)
def targets(
    phase: wp.array[wp.int32],
    phase_step: wp.array[wp.int32],
    durations: wp.array[wp.int32],
    positions: wp.array2d[wp.vec3],
    rotations: wp.array[wp.vec4],
    home_rot: wp.array[wp.vec4],
    pos_out: wp.array[wp.vec3],
    rot_out: wp.array[wp.vec4],
    fingers: wp.array2d[wp.float32],
    done: wp.array[wp.int32],
):
    w = wp.tid()
    if done[w] != 0:
        return
    i = phase[w]
    phase_step[w] += 1
    t = wp.min(float(phase_step[w]) / float(durations[i]), 1.0)
    t = t * t * (3.0 - 2.0 * t)
    start = positions[w, wp.max(i - 1, 0)]
    end = positions[w, i]
    pos_out[w] = start * (1.0 - t) + end * t
    r = rotations[w]
    h = home_rot[w]
    rot = wp.quat(r[0], r[1], r[2], r[3])
    if i == 0:
        rot = wp.quat(h[0], h[1], h[2], h[3])
    elif i == 1:
        rot = wp.quat_slerp(wp.quat(h[0], h[1], h[2], h[3]), rot, t)
    rot_out[w] = wp.vec4(rot[0], rot[1], rot[2], rot[3])
    opening = float(PANDA_OPEN_POSITION)
    if i >= CLOSE_PHASE:
        opening = 0.0
    fingers[w, 0] = opening
    fingers[w, 1] = opening
    if phase_step[w] >= durations[i]:
        if i < durations.shape[0] - 1:
            phase[w] = i + 1
            phase_step[w] = 0
        else:
            done[w] = 1
