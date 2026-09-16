from PickUpSim import PickUpSim
import pybullet as p
import os
from episode_writer import EpisodeWriter
import json
from pathlib import Path
from icecream import ic
import random
import pybullet_data as pd
import math
import time
import numpy as np
import cv2
cid = p.connect(p.DIRECT)
# p.configureDebugVisualizer(p.COV_ENABLE_Y_AXIS_UP,1)
p.setAdditionalSearchPath(pd.getDataPath())
timeStep=1./120.
p.setTimeStep(timeStep)
p.setGravity(0,0,-9.8)

Sim = PickUpSim(
    p,
    cid,
    use_egl=True,
    offset=[0, 0, 0],
    control_dt=timeStep,
    seed=97,
)

Sim.make_scene(
    env_mesh_path= "./data/background/repaired_table/tabletop.obj",
    manipulated_obj_path= "./data/objects/bracket/bracket_texture/bracket.obj",
    initial_grasp_path= "./data/objects/bracket/bracket_texture/bracket_grasp.yaml",
    if_FPSA = True,
    fpsa_aug_root = "./data/objects/bracket/fpsa_aug_outputs",
    fpsa_include_base = True,
    obj_pose_base = [0.55, 0.0, 0.1],
    obj_euler_base = [0.0, 0.0, 0.0],
    randomize_lighting= True,
    # outlier scene         
    randomize_outlscene  = True,
    outlscene_xyz_jit    = 0.015,
    outlscene_eul_jit    = 0.001,
    # plane height randomization
    randomize_plane_height = True,
    plane_height_jit = 0.002,
    randomize_objpose  = True,
    obj_x_jit    = 0.15,
    obj_y_jit    = 0.2,
    obj_z_eul_jit = np.pi,
    randomize_campose = True,
    cam_xyz_jit  = 0.004,
    cam_eul_jit  = 0.002,
    randomize_image_noise= True,
    randomize_object_color = True,
    object_color_mode = "bounded",  # "bounded" or "recolor"
    object_color_strength = 1.0,
    randomize_distractors= True,
    distractor_root= "/mnt/storage/GoogleScannedObjects",
    distractor_num_range= (0, 5),
    distractor_target_size_range= (0.06, 0.4),
    distractor_workspace = ((-0.2, 0.8), (-0.72, 0.42)),
    # at least 10 pixel of the target object
    distractor_min_target_mask_pixels= 10,
    )

Sim.enable_high_quality_rendering()

sim_step = 0
record_idx = 0
record_every_n_sim_steps = 12

try:
    while (not Sim.done):
        p.stepSimulation()
        Sim.step()
        sim_step += 1
        if sim_step % record_every_n_sim_steps == 0:
            start = time.time()

            # RGB = Sim.get_eye_in_hand_image()
            # RGB_agent = Sim.direct_get_agent_view()
            # result = Sim.get_agentview_image()
            # w, h, RGB_agent, depth, seg = result
            obs = Sim.collect_observation(direct= False)
            # cv2.imwrite("temp_fisheye.png", cv2.cvtColor(obs["robot0_eye_in_hand_image"], cv2.COLOR_RGB2BGR))
            cv2.imwrite("temp_agentview.png", cv2.cvtColor(obs["agentview_image"], cv2.COLOR_RGBA2BGRA))

            stop = time.time()
            print("renderImage %f" % (stop - start))

            record_idx += 1
            # print(obs["robot0_gripper_qpos"])
            print(record_idx)
            print(Sim.is_success())

        #Sim.collect_action()

except KeyboardInterrupt:
    print("Stopped by user")