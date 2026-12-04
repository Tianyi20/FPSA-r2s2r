# PhysicsDR

运行入口保留在 `sim_newton_world/run_*.py`。所有 PhysicsDR YAML 位于 [`configs/`](configs/)。Initial Archive 的 QD、objective、validation 和 compression 算法保持不变。

- [PoseTransfer 接口与独立回归](PoseTransfer/README.md)
- [GeometrySampling 批量生成与配置](GeometrySampling/README.md)
- [重构测试与性能报告](REFACTOR_REPORT.md)


The main idea of our paper:

We consider physically consistent world reconstruction from sparse multi-view observations for Real2Sim2Real manipulation. We assume a static tabletop scene composed of multiple rigid objects, where objects exhibit inter-object relations such as support, leaning, containment, and contact. The robot is equipped with few eye-on-base RGB-D cameras and a wrist
fisheye RGB camera with known camera intrinsics and extrinsics. Given $K$ RGB-D images and corresponding instance masks, $ \mathcal{O}=\{(I_k,S_k)\}_{k=1}^{K},
$ a multi-view reconstruction model provides initial object meshes and poses
$\widehat{\mathcal W} = \{(\widehat{M}_i,\widehat{T}_i)\}_{i=1}^{N},$    
together with a scene graph $\mathcal{G}$ describing inter-object relations. 

Because observations are sparse and reconstruction errors are present, $\widehat{\mathcal W}$ represents only one hypothesis of the underlying physical scene. Our goal is therefore not to recover a single digital twin, but to construct a finite archive of world hypotheses $\mathbb{W} = \{\mathcal{W}^{m}\}_{m=1}^{M} $, where
$
\mathcal{W}^{m}
=
\{(M_i^{m},T_i^{m},c_i^{m},f_i^{m})\}_{i=1}^{N},
$
covering uncertainty in object geometry $M_i$, pose $T_i$, center of mass $c_i$, and friction $f_i$.
To make the problem tractable, we use the scene graph $\mathcal{G}$ to organize objects into physically coupled groups
$
\{\mathcal{C}_l\}_{l=1}^{L},
$
where each $\mathcal{C}_l$ denotes an individual object or a group of strongly coupled objects. Rather than enumerating the Cartesian product of object-level hypotheses, we perform graph-guided Monte Carlo sampling over these groups:
$
    \mathcal{W}_{\mathcal{C}_l}^{m}
    \sim
    p\!\left(
        \mathcal{W}_{\mathcal{C}_l}
        \mid
        \mathcal{O},
        \mathcal{G}
    \right).
$
Each hypothesis samples geometry through shape reshaping, together with pose and physical parameters, and is evaluated by physical consistency and stability. Under a finite sampling budget, we employ quality-diversity optimization to retain hypotheses that jointly achieve high physical quality and broad coverage of reconstruction uncertainty. Visual domain randomization is further applied for policy learning, enabling zero-shot transfer to the real scene without real-world fine-tuning.



\subsection{Physics World Sampling}

Before we randomize each object's geometry with our graph-guided Monte Carlo sampling, we have to find an initial guess that removes all interpenetration and floating artifacts. Because we have to ensure the contact is stable enough to find the support point, support normal, local curvature for further graph-guided transition with geomtries reshaping. For the initial hypotheses sampling, geometry and friction stay fixed while poses and center of mass are sampled. We also use the scene graph for guidance and Quality-Diversity optimization to allocate the finite sampling budget.



## Initial archive design

The initial archive is constructed before geometry reshaping. Geometry and
friction are fixed; each active object samples an object-local pose perturbation
and local center-of-mass offset. `IdentityGeometryProvider` is the extension
point for the later reshaping stage.

### Newton-world poses with object-local geometry

Physics loads each canonical `result.obj`, not the pose-baked
`mesh_World_frame/object_world.obj`. `params.npz` directly supplies `scale`,
Newton-world `translation`, and Newton-world `rotation` in `wxyz` order. The
loader requires `pose_frame: newton_world` so a raw camera-frame pose cannot be
silently interpreted as a world pose.

Visual appearance comes only from the canonical OBJ/MTL asset. If the OBJ has
valid UVs and its MTL resolves a diffuse texture, Newton renders that texture;
otherwise it uses one neutral gray fallback for every object. Object ids never
select a semantic render color. CoACD parts use stable, automatically generated
debug colors and are visible only when collision-proxy rendering is enabled.

For scale $s_i$, world translation $t_i$, and world quaternion $q_i$, the local
physics vertices and nominal pose are

$$
V_i^{\mathrm{local}}=
R_x(90^\circ)\operatorname{diag}(s_i)V_i^{\mathrm{result}},
$$

$$R_i^0=R(q_i),\qquad t_i^0=t_i.$$

This reconstruction matches the provided world-frame OBJ vertices to numerical
precision. Scale and the fixed axis correction are baked into local geometry;
nominal rotation and translation remain in the rigid-body transform.

Each QD pose variable is a local rigid transform around a stage reference pose

$$
\Delta T_i=
\begin{bmatrix}
\exp([\delta\theta_i]_\times)&\delta t_i\\
0&1
\end{bmatrix},
\qquad
T_i^{\mathrm{sample}}=T_i^{\mathrm{ref},l}\Delta T_i.
$$

Right multiplication makes both translation and rotation follow that object's
local axes. Stage 1 uses the SAM3D pose directly,
$T_i^{\mathrm{ref},1}=T_i^0$. Later stages derive their reference poses from
the previous stage's best feasible settled elite, as described below. The
SAM3D poses stored in each asset remain immutable.

### Scene-graph factorization

Sampling follows `scene_graph_artifacts/optimization_plan.json`. For
ExtractCupOnRack the graph produces two ordered optimization units:

1. Optimize `mug_tree` conditioned on `Plane`.
2. Jointly optimize `manipulated_cup` and `static_cup` conditioned on
   `mug_tree`.

PhysicsDR derives the mesh-object registry, stage order, conditioned objects,
and joint-unit contact allowances from this one file. Contacts between objects
inside a joint unit are allowed but are not required terminal contacts. It does
not read `object_inventory.json`, `scene_graph_vlm.json`, or
`scene_graph_vlm_raw.json`; those are generation-stage evidence and diagnostic
artifacts, not runtime sources of truth.

The stages keep separate CMA-ME archives but their reference frames are
sequential. Stage 1 simulates a dynamic mug tree against the plane. After it
finishes, let $T_P^\star$ be the settled pose of the highest-quality feasible
elite for parent $P$, and let $T_P^0$ be its SAM3D pose. The Stage 2 reference
transport is

$$
A=T_P^\star(T_P^0)^{-1}.
$$

Stage 2 fixes the mug tree at $T_P^{\mathrm{ref},2}=T_P^\star$ as a kinematic
collision body and transports each optimized child's SAM3D pose into the same
frame:

$$
T_C^{\mathrm{ref},2}=A T_C^0,
\qquad
T_C^{\mathrm{sample},2}=T_C^{\mathrm{ref},2}\Delta T_C.
$$

The Stage 2 codec, diversity descriptor, search bounds, and physics-feedback
encode/decode loop all use these exact reference poses. Thus a settled feedback
seed is replayed in the same parent, gravity, and ground context in which it was
generated.

For a unit containing $n$ objects, the default pose-only solution is
$6n$-dimensional:

$$
x_i=(\delta t_i,\delta\theta_i).
$$

Every component is expressed in the object's local frame. Stage 1 is 6D and
Stage 2 is 12D. Setting `search.optimize_com_offset` adds the three-dimensional
COM offset $\Delta c_i$ for each object. Lateral, rolling, and torsional
friction are shared by objects and ground and configured under `shape`.

### Collision geometry representation

`coacd_convex_decomposition` produces a cached
`result_coacd.obj` from `result.obj`. Every component is transformed into the
same local frame and attached to one rigid body. Since the proxy is canonical,
changing nominal pose parameters does not rerun CoACD. Collision proxies are
hidden unless `render_collision_proxies` is enabled.

`SolverMuJoCo` owns collision detection and contact generation through
MuJoCo Warp. There is no secondary Newton collision pipeline. Validation reads
MuJoCo's native contacts and maps all convex-part contacts back to their
logical object. Collision shapes have zero density, so the number of convex
parts cannot change body mass.

### Quality objective

QD quality retains the normalized motion cost and adds final-pose drift for
the objects in the current stage's optimization unit. For simulation duration
$T$,

$$
J_{\mathrm{motion}}=
\frac{1}{|\mathcal C_l|}\sum_{i\in\mathcal C_l}
\frac{1}{T}\int_0^T
\left[
\frac{\lVert\mathbf v_{i,\mathrm{COM}}(t)\rVert_2}{v_i^\star}
+
\lambda_R
\frac{\lVert\boldsymbol\omega_i(t)\rVert_2}{\omega_i^\star}
\right]dt.
$$

$v_i^\star$ and $\omega_i^\star$ are configurable characteristic linear
and angular velocity scales. The implementation integrates velocity magnitudes
at every physics substep with
the trapezoidal rule and divides by the actual simulated duration. It must not
integrate velocity vectors first, because motion in opposite directions would
cancel. Final-pose drift is

$$
L_{\mathrm{drift}}=
\frac{1}{|\mathcal C_l|}\sum_{i\in\mathcal C_l}\left[
\left(\frac{\lVert\mathbf p_i^f-\mathbf p_i^s\rVert}{s_p}\right)^2
+\lambda_d
\left(\frac{d_{SO(3)}(R_i^f,R_i^s)}{s_R}\right)^2
\right],
$$

where $\mathcal C_l$ is exactly `StagePlan.unit`; conditioned kinematic objects
do not contribute drift. The default scales are $s_p=0.02$ m and $s_R=10$
degrees. Both costs are means over the optimized objects, so changing the size
of a joint optimization unit does not automatically rescale quality. Maximum
penetration is reduced on the GPU only over
`objective.initial_penetration_window`; the default hard constraint therefore
covers the first 0.1 s rather than MuJoCo's later soft-contact settling. Contacts
involving a dynamic object are included, while fixed--fixed contacts are
ignored. Required and forbidden contacts are sampled over the final
`objective.terminal_contact_window`, also 0.1 s by default. Since pyribs
maximizes quality, the reported objective is

$$
Q(x)=
\begin{cases}
0, & P_{\max}>P_{\mathrm{limit}},\\
\dfrac{1}{1+J_{\mathrm{motion}}+\lambda_{\mathrm{drift}}L_{\mathrm{drift}}},
& \text{otherwise}.
\end{cases}
$$

Penetration is a hard constraint and is not added as a continuous loss.

### Diversity descriptor

Diversity is computed from pre-simulation sampled poses. Conditioned kinematic
objects, COM, and settled poses are not measures. For each descriptor object,

$$
\Delta T_{descriptor}=
(T_i^{\mathrm{ref},l})^{-1}T_i^{\mathrm{sample}}
$$

provides local pose coordinates normalized by that object's search bounds.
The configured `translation` and `rotation` axis lists select which coordinates
are retained. The default configuration is translation-only:

```yaml
diversity:
  translation: [x, y, z]
  rotation: []
```

For a single-object stage, the configured axes are used as-is. For a joint-node
stage, object poses are coupled after contact, so only the first object in the
optimization unit is used as a deterministic representative. Joint-node
diversity is always that object's normalized xyz translation, giving a 3D
descriptor regardless of the configured axes.

Thus the descriptor dimensionality is

$$
D_{measure}=\begin{cases}
D_{configured}, & N_{optimized}=1,\\
3, & N_{optimized}>1.
\end{cases}
$$

With the default configuration, both Stage 1 and Stage 2 have a 3D descriptor.
Rotation remains in the optimization solution and physics objective; it only
does not select the QD cell.

Each stage independently monitors the sum of its top-$K$ archive objectives
after `scheduler.tell()`. Early stopping is allowed only after `min_iterations`
and once the archive contains at least $K$ elites. An improvement resets
patience only when the sum increases by at least `min_delta`; otherwise the
stage stops after `patience` consecutive rounds. This changes only the number
of CMA-ME iterations executed and does not alter archive insertion, descriptor
calculation, stage composition, or physics validation.

### Per-iteration hypothesis replay visualization

QD evaluation does not attach a renderer unless the existing `--render` debug
flag is explicitly supplied. After each `scheduler.tell()`, the independent
`HypothesisReplayVisualizer` can select a small replay batch from either the
updated archive or the current iteration's `PhysicsFeedbackEmitter.ask()`
candidates:

```yaml
visualization:
  enabled: true
  source: archive_top_elites  # archive_top_elites | physics_feedback_ask
  top_k: 10
  headless: true
  video_fps: 30
  save_video: true
  archive_heatmaps: true
```

`archive_top_elites` selects the highest-objective current archive records.
`physics_feedback_ask` ranks only the candidates emitted by physics-feedback
emitters in the current iteration by their just-computed objective. The replay
starts again from each selected sampled pose, uses a separate Newton batch and
the same mesh, solver, and body construction as evaluation, and never feeds
its state back into the scheduler, archive, feedback manager, or validation.

One ViewerGL instance lays out the selected worlds in a square grid. Frames are
sampled over the complete settling rollout, captured at `video_fps`, and saved
under the run output directory:

```text
visualization/
├── stage_1/
│   ├── archive_heatmaps.png
│   ├── iteration_0001.mp4
│   └── ...
└── stage_2/
    ├── archive_heatmaps.png
    ├── iteration_0001.mp4
    └── ...
```

Set `visualization.archive_heatmaps: true` to add one three-panel archive image
per stage. Since pyribs' `grid_archive_heatmap` accepts at most two measure
dimensions, the panels show XY, XZ, and YZ projections of the 3D archive. The
omitted axis is marginalized by retaining the maximum elite objective in each
projected cell. Empty cells are gray, and all panels use the fixed objective
range `[0, 1]`.

### PCA quality landscapes

`QD_Sampling.save()` can also analyze the complete `candidate_ledger.jsonl`
after all sampling and validation state has been persisted. Set
`visualization.quality_landscape: true` to generate Plotly 3D surfaces and
matching 2D heatmaps under the same `visualization/stage_*/` directories. Each
stage gets translation, rotation, and joint-pose visualizations; every
two-object stage also gets a relative-pose visualization. HTML surfaces and PNG
surfaces/heatmaps use a common quality range of `[0, 1]`.

Every `<feature>_heatmap.png` transforms the complete raw candidate ledger with
the same PCA model as its corresponding 3D surface, then inserts the resulting
PC1/PC2 coordinates and hard objectives directly into a native 2D
`GridArchive`. Pyribs' `grid_archive_heatmap` displays the best sampled hard
objective in each occupied cell. The heatmap has no Gaussian smoothing,
feasibility-density mask, or additional XY/XZ/YZ projection; empty cells remain
empty.

Pose solution coordinates are already divided by their configured search
bounds. A single PCA model is fitted per stage and feature type over every
candidate, then saved as `<feature>_pca.npz` with its mean, components, and
explained variance. `pca_metadata.json` records feature order and explained
variance ratios so later iteration subsets can be transformed by the same
model.

Gaussian-kernel regression is applied only to feasible candidates to form the
quality mountains. Before smoothing, the raw PCA samples are binned on the
visualization grid. A cell containing sampled zero-objective candidates and no
feasible candidate is locked to exact objective zero, so neighboring feasible
kernels cannot turn a known nonlinear failure cell into a continuous slope.
When both feasible and infeasible high-dimensional candidates collapse into the
same PCA cell, GridArchive semantics apply and the feasible candidate wins that
cell. Zero-valued regions use a low-saturation slate-blue color, and cells below
`landscape_min_density` are omitted rather than extrapolated.

An existing saved run can be processed without rerunning physics:

```bash
python sim_newton_world/PhysicsDR/quality_landscape.py \
  outputs/initial_archive/ExtractCupOnRack
```

### Physics validation boundary

Physics validation is a separate post-hoc pass. It never changes QD quality,
measures, emitter ranking, archive insertion, restart behavior, or candidate
generation. The raw QD archive is preserved exactly as produced by CMA-ME.

After QD completes, the top 64 elites from each stage are composed. Stage 2 was
optimized around the best Stage 1 parent reference $T_P^{\mathrm{ref},2}$, but
validation pairs it with every selected Stage 1 parent elite
$T_P^{m,\mathrm{settled}}$. This is the second coordinate-conversion layer:

$$
B^m=T_P^{m,\mathrm{settled}}
(T_P^{\mathrm{ref},2})^{-1},
\qquad
T_C^{\mathrm{val},m}=B^m T_C^{2,\mathrm{settled}}.
$$

Together, the two layers are

$$
\underbrace{T_P^\star(T_P^0)^{-1}}_{\text{SAM3D to Stage 2 reference}},
\qquad
\underbrace{T_P^{m,\mathrm{settled}}(T_P^\star)^{-1}}_{\text{Stage 2 reference to validation elite}}.
$$

For the Stage 1 elite that supplied the Stage 2 reference, the second transform
is identity. For every other elite it preserves the settled Stage 2 child-parent
configuration while moving it into that elite's world pose.

The resulting Cartesian product contains at most 4096 hypotheses. Validation
replays all three objects as dynamic bodies for the configured validation
duration by calling the same `evaluate()` path used by QD. Motion and drift use
the final stage's optimized objects, matching the Stage 2 objective, while
contact constraints cover the complete three-object scene. A composite is
retained when its validation quality is at least
`validation.quality_threshold`. Validation never feeds results back into
CMA-ME.

### Relative-pose archive compression

After the validated archive is saved, `run_initial_archive.py` runs a separate
CPU-only farthest-point sampling pass when `archive_compression.enabled` is
true. This pass reads `validated_initial_archive.json`; it does not change QD,
repeat physics validation, or modify any original archive artifact.

The compression graph is derived from the same `optimization_plan.json`. For
every optimization node it includes every non-plane parent-to-child relative
pose and every object pair inside a joint node. `Plane -> root` is always
excluded, so a common global transform of all scene objects does not change
the distance. For ExtractCupOnRack the three edges are
`mug_tree -> manipulated_cup`, `mug_tree -> static_cup`, and
`manipulated_cup -> static_cup`.

For edge $e=(i,j)$, the feature is $T_e=T_i^{-1}T_j$. The distance between two
worlds is

$$
D(\mathcal W_a,\mathcal W_b)=
\sqrt{\frac{1}{|\mathcal E|}\sum_{e\in\mathcal E}
\left(
\frac{\|t_e^a-t_e^b\|^2}{\sigma_t^2}+
\frac{d_{SO(3)}(R_e^a,R_e^b)^2}{\sigma_r^2}
\right)}.
$$

FPS starts from the highest validation-quality world. Distance ties prefer
higher quality and then lower `composite_id`. `size_budget` is a hard upper
bound; sampling stops earlier when the maximum nearest-representative distance
of every unselected world is at most the dimensionless `distance_threshold`.
Set the threshold to `null` to disable early stopping. A plan with no
non-plane relative-pose edges retains only the highest-quality hypothesis.

The default configuration is:

```yaml
archive_compression:
  enabled: true
  size_budget: 1024
  distance_threshold: 0.05
  translation_scale: 0.02
  rotation_scale_deg: 15.0
  visualization:
    enabled: true
    figure_dpi: 180
```

`--no-validation` skips compression because its input would not be an
independently physics-validated archive. `--no-visualization` still performs
compression but suppresses its PCA figure.

### Outputs

Each run writes both raw QD archives, the candidate ledger, a composite ledger,
`stage_references.json`, the independent validation report, and all validated
composite hypotheses. `stage_references.json` records each stage's reference
poses and the previous-stage record that supplied them.
Candidate records include motion cost, drift cost, per-object position and
rotation drift, per-object drift terms, and maximum initial-window penetration.
Validation records contain the reused full-world quality and its component
costs rather than a separate metric suite.
The mesh manifest records scale, Newton-world translation and rotation,
nominal world transform, frame conventions, and the world-OBJ reconstruction
error when that oracle is available.

Compression adds three downstream-only artifacts:

- `compressed_initial_archive.json`: the unchanged validated records in FPS
  selection order;
- `archive_compression_report.json`: settings, derived edges, stopping reason,
  coverage history, selected ranks, and nearest-representative assignments;
- `visualization/archive_compression_pca.png`: all validated worlds and FPS
  selections projected from normalized relative-pose features, together with
  the FPS coverage-radius curve. PCA is visualization-only and never affects
  sampling.

### Running

The default configuration uses canonical `result.obj` geometry and the direct
Newton-world poses in `params.npz`. All mesh, search-bound, shape, solver, objective, QD, and
validation parameters are exposed in `Config_InitialArchive.yaml`; rendering
is controlled by the command-line runner.

Run in the Newton Conda environment:

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/run_initial_archive.py
```

Use `--render` to display batched hypothesis simulations, or
`--no-validation` when debugging QD alone. The latter does not change raw QD
behavior; it only skips the independent final validation pass. The
`--no-capture-output` option is important for live progress: without it,
Conda may buffer the preprocessing and per-iteration messages until the run
finishes.

`--render --render-collision-proxies` hides the original visual mesh and shows
the convex collision parts for debugging.

### Inspecting a saved hypothesis archive

Use the archive viewer to inspect completed optimization results without
rerunning QD. It joins the composite ledger with validation metrics, prints the
slot-to-composite mapping, and lays out the selected worlds in a grid.

For the common single-scene case, this smaller entry point reads one row
directly from `validated_initial_archive.json`. It opens the exact archived
pose for `composite_id=1477`, runs the physics rollout, and shows MuJoCo
contact points and forces by default:

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/visualize_initial_archive_seed.py
```

To inspect another composite, only pass its ID:

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/visualize_initial_archive_seed.py \
  --composite-id 1477
```

The rollout resets every three seconds. Use `--no-loop` to let it continue;
use `--no-rollout` for a static archived pose or `--no-mujoco-contacts` to hide
the contact debug visualization:

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/visualize_initial_archive_seed.py \
  --composite-id 1477 --no-rollout --no-mujoco-contacts
```

Despite the convenience script's historical `seed` name, `1477` is the
top-level `composite_id` in `validated_initial_archive.json`. It is not a
random seed and is not `stage_1_record_id` or `stage_2_record_id`. Use
`--print-only` to verify the selected IDs and validation metrics without
loading Newton/CUDA.

For filtering or comparing many scenes, use the full archive viewer below:

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/view_initial_archive.py \
  --archive outputs/initial_archive/ExtractCupOnRack \
  --status failed --sort max_penetration --descending --count 16
```

Useful debug views include:

```bash
# Only hypotheses rejected by the shared quality threshold.
conda run --no-capture-output -n newton \
  python sim_newton_world/view_initial_archive.py \
  --status failed --failure-reason quality_below_threshold

# Inspect exact composite IDs and render CoACD proxies.
conda run --no-capture-output -n newton \
  python sim_newton_world/view_initial_archive.py \
  --ids 303,1071,2863,3695 --collision-proxies

# Browser-based viewer; open http://localhost:8080.
conda run --no-capture-output -n newton \
  python sim_newton_world/view_initial_archive.py --backend viser

# Query and print a page without loading Newton/CUDA meshes.
python sim_newton_world/view_initial_archive.py --list --status passed
```

## Geometry-aware multi-contact pose transfer

`run_contact_pose_transfer.py` replays a validated initial-archive composite,
records MuJoCo Warp native contacts during a stable window, and projects only
those observed contacts to the topology-preserving FPSA meshes.  It clusters
duplicate manifold samples, retaining force, impulse, and persistence.  The
stored surface correspondence is `(face_id, barycentric)` plus a connected
local face patch.

For the active subgraph `Plane -> mug_tree -> manipulated_cup`, the optimizer
first fixes the plane and solves the rack, then fixes the rack and solves the
cup.  It creates local hypotheses from contact subsets, patch relocation, and
weak contact-Jacobian directions.  Collision filtering and SE(3)
deduplication run before one batched GPU physics validation.  Settled poses are
reported as drift diagnostics only and are never used to repair a candidate.

The default experiment interprets `1477` as `composite_id=1477`.  This matters:
`candidate_ledger.jsonl` also has `record_id=1477`, but that is an infeasible
stage-1 sample rather than the validated composite.

```bash
conda run --no-capture-output -n newton \
  python sim_newton_world/run_contact_pose_transfer.py

# Run just the source/source correspondence and optimizer identity test.
conda run --no-capture-output -n newton \
  python sim_newton_world/run_contact_pose_transfer.py --identity-only

# Select a different FPSA geometry pair without QD or a broad pose search.
conda run --no-capture-output -n newton \
  python sim_newton_world/run_contact_pose_transfer.py \
  --mug-tree-sample 2 --cup-sample 17 --hypotheses 16
```

Outputs are written below `outputs/contact_pose_transfer/ExtractCupOnRack`:

- `source_contact_diagnostic.json`: native samples, clustered contacts,
  forces/impulses/persistence, and FPSA surface anchors;
- `<geometry-pair>/candidates.json`: optimizer losses, relocation, collision,
  initial candidate poses, and physics drift/pass data;
- `<geometry-pair>/metrics.json`: gap/normal/relocation summaries,
  Success@K, valid-pose count, and optimization/physics runtimes;
- `report.json`: compact cross-pair summary.

The viewer starts a looped physics replay by default. Use `--paused` to start
paused, `--static` to inspect only the optimized initial poses, and the
viewer's Play/Pause, Step, and Reset controls for close inspection.
