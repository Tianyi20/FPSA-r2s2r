# Physics-constrained Real2Sim multi-view dataset

This directory contains the original PyBullet scene configurations from the Real2Sim dataset and a four-view collector compatible with WorldSampler, MV-SAM3D and SceneGraph-Generation.

## Collect

Run from the WorldSampler repository root with the `newton` Conda environment:

```bash
conda activate newton
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m source_worlds.physics_constrained_Real2Sim.MV_Sim_Collect --workers 6
```

The collector discovers all 21 Google and 22 YCB YAMLs and writes to `source_worlds/physics_constrained_Real2Sim/dataset/`. Each configured `scene.scene_dir` supplies the output scene name (the unnumbered `google_config.yaml` is `google1`). Completed scenes with `da3_output.npz` are skipped when resuming.

Asset roots default to `/mnt/storage/GoogleScannedObjects` and `/mnt/storage/ycb`. Use `--google-root` and `--ycb-root` for other installations. The Google root can contain the original `object/meshes/` layout or the Gazebo `object/1/meshes/` layout. The YCB assets are resolved using the original object JSONs and `.glb.orig` files.

To capture one scene, for example:

```bash
python -m source_worlds.physics_constrained_Real2Sim.MV_Sim_Collect \
  source_worlds/physics_constrained_Real2Sim/ycb_configs/ycb_config2.yaml
```

`--output-dir`, `--width` and `--height` allow a different destination or resolution. `--workers` controls parallel mesh preparation. The original collectors cache the generated OBJ and CoACD meshes next to their source assets, so the asset directories must be writable for first-time preparation.

## Collection workflow

1. Reuse the original Google/YCB loaders, mesh scales, center of mass, friction, initial poses and PyBullet ground plane. The render mesh is shrunk by 3 mm before CoACD collision decomposition, preserving the original pipeline parameters (threshold `0.03`, preprocess resolution `100`). Both original single-view collectors use gravity `-10 m/s²` and a 240 Hz timestep.
2. Step the simulation for 200 frames, then apply the YAML's linear and angular velocity limits over its configured consecutive-frame window. If contact solver jitter prevents the original velocity-window convergence within 2,000 steps, check the maximum translation and rotation drift over the same window against the configured velocity limits multiplied by the window duration. After the original 20,000-step budget, a scene may also pass the current ExtractCupOnRack velocity limits (0.005 m/s and 0.05 rad/s) over the full Real2Sim consecutive-frame window. A scene that fails these checks is reported as a failure. The original PyBullet solver, mass, friction, geometry and initial pose settings are used throughout.
3. Hold the settled state fixed while capturing azimuths 45°, 135°, 225° and 315°, with 35° elevation, 60° vertical FOV and a resolution of 1280 × 960, matching the ExtractCupOnRack orbit. The orbit centers on the settled objects' bounding box. Its radius starts from the scene YAML's distance (Google 1.2 m, YCB 0.8 m) and increases if needed for all four views to fit.
4. Render RGB, metric forward depth and per-instance segmentation from PyBullet. Reuse WorldSampler pointmap conversion and point-cloud export utilities.

## Output layout

```text
dataset/
├── google1/
│   ├── images/{1,2,3,4}.png
│   ├── <instance_name>/{1,2,3,4}.png
│   ├── da3_output.npz
│   ├── scene.glb
│   └── view0_pointcloud.ply
├── ...
└── ycb22/
```

Each object has an instance directory named after its source model with a one-based occurrence suffix, so repeated instances of the same model have distinct masks. Masks are RGBA PNGs with opaque white foreground and transparent black background. An occluded instance can produce an empty mask in a view.

`da3_output.npz` contains the WorldSampler fields:

| Field | Shape or value |
| --- | --- |
| `depth` | `(4, H, W)` float32, metres |
| `pointmaps` | `(4, H, W, 3)` float32, OpenCV camera XYZ |
| `pointmaps_sam3d` | `(4, 3, H, W)` float32 |
| `intrinsics` | `(4, 3, 3)` float32 |
| `extrinsics` | `(4, 4, 4)` float32, OpenCV camera-to-world |
| `extrinsics_convention` | `camera_to_world` |
| `scene_coordinate_system` | `world`, PyBullet Z-up world frame, supported by the MV-SAM3D WorldSampler loader |
| `image_files`, `mask_files` | PNG paths and per-view JSON instance-to-mask manifests |
| `process_res`, `view_angles` | Render width and `[45, 135, 225, 315]` |

`scene.glb` is the merged colored world-coordinate point cloud, downsampled at 5 mm. `view0_pointcloud.ply` is the first-view camera-coordinate point cloud.

## Collected dataset

The batch was completed with the `newton` environment and the original PyBullet solver settings.

| Collection | Scenes | RGB views | Instance masks |
| --- | ---: | ---: | ---: |
| Google | 21 | 84 | 460 |
| YCB | 22 | 88 | 520 |
| Total | 43 | 172 | 980 |

All 43 scene manifests, image dimensions, instance masks, metric depths, pointmap layouts, camera poses and point-cloud files passed validation. Every configured object appears in at least one view, and no rendered instance touches an image boundary.

The four scenes `google3`, `google4`, `ycb4` and `ycb5` reached the ExtractCupOnRack stability limits after the original Real2Sim tolerance was exceeded. Their maximum velocities during the accepted 100-frame window were:

| Scene | Linear (m/s) | Angular (rad/s) |
| --- | ---: | ---: |
| `google3` | 0.000955 | 0.012956 |
| `google4` | 0.000090 | 0.023534 |
| `ycb4` | 0.002401 | 0.044434 |
| `ycb5` | 0.000164 | 0.005351 |

## Downstream usage

With the MV-SAM3D environment activated and working directory set to `MV-SAM3D/`, the generated scene can be passed directly to the existing inference entry point:

```bash
SCENE=../source_worlds/physics_constrained_Real2Sim/dataset/ycb2
python run_inference_weighted.py \
  --input_path "$SCENE" \
  --mask_prompt all \
  --da3_output "$SCENE/da3_output.npz" \
  --run_pose_optimization \
  --pose_opt_optimize_scale
```

For scene graph generation, use the generated scene's RGB images, instance masks, point cloud and subsequent MV-SAM3D object reconstructions as input to the existing SceneGraph-Generation workflow.
