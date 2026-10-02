# FPSA reshaping randomizers

There are two batch entry points:

- `grasp_randomizer.py` reshapes assembly, bracket, and gear objects and transfers
  their initial grasp pose.
- `tool_randomizer.py` handles the wrench tool-use convention: it transfers the
  wrench frame, resets the output mesh to that frame, and writes `wrench_to_tcp_T`.

Shared config parsing, linspace sampling, multiprocessing, solver overrides, and
manifest writing live in `src.py`.

## Sampling

Every primitive is sampled with `numpy.linspace` over its configured `range`.
Every chain uses the full Cartesian product of its stages. A two-stage
ARAP + slippage chain with `N` points per stage therefore creates exactly
`N * N` samples, so every value from the first stage is paired with every value
from the second stage.

`linspace_points_per_stage` may be one integer or a per-label mapping:

```yaml
sampler:
  labels: [chain_y_and_slippage]
  linspace_points_per_stage: 5
```

```yaml
sampler:
  labels: [x_stretch, y_stretch]
  linspace_points_per_stage:
    x_stretch: 120
    y_stretch: 80
```

## Commands


```
cd FPSA-r2s2r
export PYTHONPATH="$PWD:$PYTHONPATH"
```

Generate grasp-based objects:

```shell
python FPSA/grasp_randomizer.py \
  --meta FPSA/configs/assembly/assembly_meta.yaml
```

Gear:
```shell
python FPSA/grasp_randomizer.py \
  --meta FPSA/configs/gear/gear_meta.yaml
```


Generate wrench tool-of-use objects:

```shell
python FPSA/tool_randomizer.py \
  --meta FPSA/configs/wrench/wrench_meta.yaml
```

Gear alone overrides the fixed-point weight in its config:

```yaml
solver:
  vertex_solve_params:
    bc_weight: 1.0e+7
```

Assembly, bracket, and wrench intentionally retain the `ShapeAugmentor` default.
