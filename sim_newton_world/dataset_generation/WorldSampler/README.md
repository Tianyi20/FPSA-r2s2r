# Archive cup extraction

This task replays `outputs/geometry_dataset/ExtractCupOnRack` without changing
archives or regenerating collision meshes. Each CUDA world loads one scene ID;
geometry signatures are checked, and density/contact/solver parameters come
from the archive's resolved physics snapshot. Robot initialization, IK, visual
randomization, cameras and rendering reuse `source_worlds/WorldSampler`.

`Archive_Loader.py` handles reusable archive replay. `Sim_Archive_PickUp.py`
implements this scene's extraction task. `grasp_geometry.py` reads each selected
FPSA mesh's sibling `<mesh_stem>_grasp.yaml`, preferring `T_mesh_hand_tcp`.
Mesh-local annotations receive the same scale and Rx(90°) coordinate
conversion as the mesh. Older FPSA annotations transferred directly from a
`newton_world` source are reanchored on the source cup and transferred to the
selected mesh using vertex correspondence. In both cases the controller then
applies the cup's settled world pose. The gripper uses binary open/close
commands (1/0), mapped to Panda actuator limits; YAML opening and finger-joint
fields are ignored. Missing annotations fail explicitly rather than
substituting another grasp.

Before solving the cluster transform, the planner projects the static cup's
center into the manipulated cup's rim plane. If the annotated rim grasp is on
the near side, it can mirror the TCP across the cup's local symmetry plane.
The planner checks fingertip and palm clearance against the rack and static cup,
trying angular offsets around the rim center on the far half only. It records
the mirror choice and angular offset as `grasp_mirrored` and `grasp_rim_offset_deg`.

## Placement and robot pose

Collection and source evaluation share `CUP_ON_RACK_JOINT_POSITIONS` from
`CupOnRackSim.py`, including joint 7 at `-1.3385` rad. The initial TCP is fixed,
with `randomize_initial_ee_pose` disabled. The controller uses whichever of
the annotated TCP rotation and its symmetric finger swap is closer to HOME.

`grasp_anchor_xy: [0.44, 0.0]` is the target grasp TCP position, not the rack
position. Placement samples up to ±2 cm per XY axis before solving the cluster
yaw so that the grasp's horizontal −Z ray points at the initial robot TCP.
It then translates the whole cluster to bring the grasp to that target XY, while
preserving object-relative poses, heights and grasp pitch. The exact anchor is
used when randomization is disabled. Set `grasp_anchor_xy: null` for untransformed
archive replay. Grasp waypoints still use the cup pose after physics settling.

## Approach and grasp transitions

After settling, the planner scores the gripper's swept volume against the rack
and static cup from HOME through transit, alignment, pregrasp, insertion and
closing. When necessary it tries other exterior rim grasps or backs off the TCP
by up to 8 mm along the approach ray. This is a sampled clearance estimate,
not a full-arm collision guarantee. Per-world metadata records the chosen
approach, estimated minimum clearance and any execution failure.

The state machine stops the approach at the reached TCP pose if the gripper
does not reach the grasp pose before closing. It also skips unhooking if both
fingers are not in contact with the cup after closing. Either condition marks
the world failed without interrupting the rest of the batch.

## Extraction

Extraction follows the peg rather than requiring world +X, since the yaw is
now fixed by the HOME-facing grasp. If `require_outward_extraction` is enabled,
the planner rejects placements that cannot also face +X and adds a 5 cm +X
carry after clearing the peg.

## Fixed acceptance criteria

During every frame of the final 0.5 s hold:

- Cup displacement relative to the rack is at least 10 cm; cup height exceeds 10 cm.
  With outward extraction enabled, the 10 cm displacement is measured along +X.
- Both finger pads have active solver contacts with the manipulated cup.
- The cup has no contact candidates with the rack or static cup.
- Rack translation is at most 2 cm and rotation at most 10 degrees.

A completed state machine alone is insufficient. The existing trajectory
quality gate must also pass: position/rotation steps ≤5 cm/10 degrees, tracking
errors ≤5 cm/10 degrees, quaternion norm error ≤0.05, and target visible in both
requested cameras initially. Thresholds are not adjusted per archive.

Use only episodes with `success: true` for successful demonstration training.
The collector also retains failed episodes for diagnosis.

## Run

From the repository root, using the `newton` conda environment:

```bash
conda run -n newton python -m unittest discover -s sim_newton_world/dataset_generation/tests -v
conda run -n newton python -m sim_newton_world.dataset_generation.WorldSampler.validate_archives \
  --scene-ids 0 1 2 3 6 20 100 500 --cluster-dr \
  --output outputs/archive_validation/validation.json
conda run -n newton python CUDA_collectdata_newton.py \
  sim_newton_world/dataset_generation/WorldSampler/Config_Archive_PickUp.yaml \
  --num-episodes 8 --batch-size 4 --base-dir outputs/archive_demonstrations/smoke/episodes
```

The validation module checks physics and motion, not cameras. The collector
checks both requested cameras and writes MP4s, lowdim observations/actions,
archive provenance, cluster transform, task metrics and trajectory quality.
Scene IDs map to episode IDs modulo the selected archive list, so resuming
preserves that mapping. Existing episode directories are skipped by default.
The full config currently requests 1,048 episodes, matching the actual archive
record count; omit `--num-episodes` for that run. No full-dataset success rate is
implied by a small validation batch.

## Validation

Historical exterior-body-grasp results do not validate the FPSA annotation
controller. Rerun the validation command above after changing grasp annotations
or control logic; successful parsing does not establish physical grasp success.
