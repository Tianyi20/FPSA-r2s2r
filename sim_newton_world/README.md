# Newton/MuJoCo migration

This folder contains the Newton replacements for the shared simulation layer,
visual domain randomization, `Sim_PickUp`, and `Sim_Assembly`. Gear, wrench,
and the other task simulators remain on PyBullet for now.

## Control architecture

`Sim_PickUp.py` follows `example_ik_cube_stacking.py`:

1. `set_pickup_target_pose_kernel` interpolates the state-machine pose and
   gripper targets on the Warp device.
2. Newton's analytic `IKSolver` maps the pose target to the seven Panda arm
   joint targets.
3. The two finger targets are copied into the same `Control.joint_target_q`.
4. `CollisionPipeline` and `SolverMuJoCo` advance the configured number of
   physics substeps per control frame.
5. `advance_pickup_task_kernel` advances only after both the state duration and
   the 1 mm / 0.5 degree convergence thresholds are satisfied.

The six reproduced states are `home`, `move_pregrasp`, `open_gripper`,
`move_grasp`, `close_gripper`, and `lift_object`.

`Sim_Assembly.py` adds the original nine-stage assembly schedule: `home`,
`move_pregrasp`, `open_gripper`, `move_grasp`, `close_gripper`, `lift_parent`,
`move_preassembly`, `assemble`, and `hold_assembled`. Both the parent and child
use hard sparse mesh SDFs. `AssemblySim` and `PickUpSim` each inherit
`BaseSimulation` directly; assembly owns its scene builder and does not import
or invoke pickup task code. The parent remains dynamic and is connected to the
gripper only through contact; there is no fixed or kinematic grasp path.

The square insertion target is treated as having four equivalent rotations
about its assembly axis; the controller locks the equivalent target requiring
the least post-grasp rotation. The three-second `assemble` state first removes
the residual pose error using the original expert interpolation. State names,
targets, and total durations remain identical to the PyBullet task. During
close and all post-grasp states, each finger retains the configured 0.01 m
target.

## Physical grasp tuning

The shared Panda is built only by `BaseSimulation`, so pickup and assembly use
the same robot model. Its finger settings remain at the pre-grasp-tuning values:
1,500 N/m drive stiffness, 600 N s/m damping, 3,000 N effort limit, 0.15 kg
armature, and lateral friction coefficient 20. No collision geometry is
resized, and the object keeps its authored mass and material properties.

The simulation uses only the model's physical contact parameters. It does not
inject gravity-compensation forces, a synthetic Panda TCP offset, or custom
torsional/rolling contact torques.

## Run

```bash
conda run -n newton python demo_newton.py

conda run -n newton python demo_newton.py \
  sim_newton_world/Config_Assembly.yaml
```

For a non-visual smoke test:

```bash
conda run -n newton python demo_newton.py \
  --headless --max-steps 10 --no-background --no-distractors
```

Collect 64 episodes in CUDA batches of 16 worlds (one process):

```bash
conda run -n newton python CUDA_collectdata_newton.py \
  sim_newton_world/Config_PickUp.yaml \
  --num-episodes 64 --batch-size 16

conda run -n newton python CUDA_collectdata_newton.py \
  sim_newton_world/Config_Assembly.yaml \
  --num-episodes 64 --batch-size 16
```

This migration is CUDA-only and defaults explicitly to `cuda:0`; it raises a
clear error instead of falling back to CPU.  Physics and analytic IK use CUDA
graph replay.  Episode collection intentionally uses one process so Newton,
Warp, MuJoCo, and `SensorCamera` share one CUDA context.  `--batch-size` is the
number of simultaneous Newton worlds; if the total is larger, the collector
runs consecutive CUDA batches. Physics and IK are launched as batches; camera
views also use a batched launch when their physical light configuration is
shared. Each world is still saved as its own legacy episode folder.
The collector overrides `sim_init.world_count` with the current batch size, so
that field does not need to be edited for data collection.

Each world receives its own episode seed.  Separate derived seeds drive the
Panda/skybox textures, initial end-effector pose, FPSA object choice, object
pose/color, reconstructed-scene pose, plane height, distractors, camera poses,
camera intrinsics, and per-camera image noise.  The derived seed table and the
selected FPSA object/grasp bundle are stored in each episode's
`episode_meta.json`.

## Rendering and randomization

Observations use Newton `SensorCamera`, so the renderer is Warp-based rather
than PyBullet EGL. The camera renderer and its batched image buffers are
initialized lazily on the first observation request; physics-only and ViewerGL
runs do not allocate them. The package migrates randomized object and camera
poses, camera intrinsics, lighting direction, robot and object colors, Google
Scanned Objects distractors, per-camera image noise, and FPSA object-bundle
selection. The wrist camera uses the original OpenCV fisheye calibration via
Newton's OpenCV fisheye ray generator.

Lighting is applied independently per world. Because Newton's `SensorCamera`
currently exposes one shared light rig, worlds with randomized lights are
rendered as separate views with their own direction and shadow configuration;
the single-launch batched path is retained when all light configurations are
identical. In that per-world lighting path, each view's pinhole/fisheye rays are
also generated directly from its sampled intrinsic matrix; no post-render
`warpPerspective` is applied. A small reusable GPU ray buffer avoids storing one
full ray image per world. The original PyBullet light color and ambient/diffuse ranges are
also sampled per world and applied as a linear-RGB illumination response before
camera sensor/noise randomization. `num_lights`, distance, and specular remain
metadata because the original PyBullet renderer also used one directional light
and Newton does not expose equivalent per-light controls.
PyBullet and Newton use opposite directional-light conventions, so the sampled
PyBullet-style `lightDirection` is negated when it is passed to Newton.
Newton's fixed ambient model is also darker than PyBullet's; the configurable
`sim_init.newton_light_exposure` linear-RGB multiplier has a class default of
`3.0` (the supplied pickup YAML explicitly overrides it).
The interactive `ViewerGL` window remains a diagnostic preview with one global
display light; collected observations come from `SensorCamera` and use the
per-world lighting path above.

GSO distractors are discovered from
`<distractor_root>/*/1/meshes/model.obj`. Their authored mesh, UVs, and texture
are visual-only; an oriented bounding box at the same scale is the only
collision geometry. A bounded mesh pool is shared across worlds so a 1k-world
scene does not upload hundreds of one-off textures. Placement and asset choice
still use each world's independent randomization seed.
For assembly scenes, placement additionally protects the child object's OBB
and the full parent-footprint corridor from the grasp location to the assembly
target. `DistractorDR.last_placement_stats` records rejection reasons for
placement diagnostics.

Panda visual links receive actual procedural image textures (checkers,
gradient, noise, or plain), not solid-color stand-ins.  The original MJCF
appearance is retained for 10% of episodes by default.  The reconstructed
background pose is randomized for calibration/reconstruction error, while an
independent invisible collision plane follows its sampled height plus a small
height perturbation.

Manipulated objects use their original triangle mesh directly.  Newton cooks a
sparse mesh SDF at `make_scene()` time and reuses its content-addressed cache on
later runs (`~/.cache/fpsa_newton/sdf` by default); no `_coacd.obj` file or
convex-hull decomposition is used.  The authored background remains
visual-only and keeps its original material.

For large interactive batches, all configured worlds continue to run on CUDA,
but `viewer_world_limit` controls how many are uploaded to ViewerGL (16 by
default). This visibility mask is applied before ViewerGL populates geometry,
which avoids exhausting GPU memory on a 1k-world model. `fpsa_asset_pool_size`
and `distractor_asset_pool_size` bound one-time SDF/texture loading without
making per-world seeds identical.

## PhysicsDR geometry dataset

Contact Pose Transfer 与 Geometry Sampling 统一位于 [`PhysicsDR/`](PhysicsDR/README.md)，配置位于 `PhysicsDR/configs/`。外层 `run_contact_pose_transfer.py`、`run_geometry_dataset.py`、`run_initial_archive.py` 继续作为运行入口。
