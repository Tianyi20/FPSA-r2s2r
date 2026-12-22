# YCB-Video multi-view captures

These five real RGB-D scenes use the same input layout as the multi-view captures
in `source_worlds/WorldSampler`. Each capture packages four recorded camera views
at the native 640 × 480 resolution and uses the BOP visible instance masks.

| Capture | BOP source | Original frame IDs in capture order | Instances |
| --- | --- | --- | --- |
| `ycbv_000038` | `train_real/000038` | 2018, 1879, 2599, 3363 | 6 |
| `ycbv_000017` | `train_real/000017` | 1642, 1495, 1300, 574 | 4 |
| `ycbv_000048` | `test/000048` | 1024, 1, 1649, 2090 | 5 |
| `ycbv_000073` | `train_real/000073` | 89, 508, 397, 370 | 4 |
| `ycbv_000023` | `train_real/000023` | 346, 808, 164, 1528 | 5 |

The selected frames balance viewing angle, object visibility, and measured depth.
The cameras cover the available arcs in the recordings. All four `000048`
frames are in the BOP19 test subset.

## Regenerate the captures

From the repository root, using the WorldSampler `newton` environment.

```bash
conda activate newton
python source_worlds/YCB-V/MV_Capture.py
```

The default source and frame lists are in `scenes.json`. Use `--scene 38` for a
single scene and `--dataset-root` to point at another copy of the BOP dataset.
Use `--output-dir` with a fresh directory to regenerate existing captures.

## Output layout

```text
dataset/ycbv_000038/
├── images/{1,2,3,4}.png
├── <ycb_instance>/{1,2,3,4}.png
├── da3_output.npz
├── scene.glb
├── view0_pointcloud.ply
└── capture.json
```

- `da3_output.npz` has metric camera-forward `depth`, OpenCV camera-space XYZ as
  `pointmaps` in NHWC and `pointmaps_sam3d` in NCHW, camera intrinsics,
  camera-to-world extrinsics, relative PNG paths, and the original frame IDs.
  Missing sensor depth is stored as NaN.
- `scene.glb` is the merged color point cloud downsampled at 5 mm in a metric
  Z-up scene frame with the fitted tabletop at Z=0. `view0_pointcloud.ply`
  holds the valid points from the first view in its camera frame.
- `capture.json` records the frame mapping, raw BOP camera poses, per-view
  rigid corrections, tabletop fit, and reference-frame BOP object poses.
  The corrections use consensus across static objects to remove common pose
  drift between views. The same correction is applied to the entire view.
  Reference model paths are relative to the BOP dataset root. Convert the
  BOP PLY coordinates from millimetres to metres before applying
  `model_to_world`.

## MV-SAM3D input

Each capture is self-contained. From the MV-SAM3D checkout, point the existing
WorldSampler inference command at the capture directory once it is available on
the inference host.

```bash
SCENE=/path/to/YCB-V/dataset/ycbv_000038
python run_inference_weighted.py \
  --input_path "$SCENE" \
  --mask_prompt all \
  --da3_output "$SCENE/da3_output.npz" \
  --seed 43 \
  --run_pose_optimization
```
