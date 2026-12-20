# PhysicsDR

PhysicsDR 从重建网格、物体位姿与 SceneGraph 生成并验证世界假设。运行入口位于
`sim_newton_world/run_*.py`，配置集中在 [`configs/`](configs/)。

```text
result.obj + params.npz + optimization_plan.json
→ Initial Archive：分阶段 QD 位姿采样 → 完整场景验证 → FPS 压缩
→ Geometry Dataset：FPSA 几何抽样 → Pose Transfer → Bootstrap / DGE
→ 完整场景验证 → 按几何组合增量 FPS → 导出与可选静态渲染
```

- 本页：Initial Archive 的坐标系、评分、验证、压缩与查看方式。
- [PoseTransfer](PoseTransfer/README.md)：共享求解器和单组几何实验；独立实验不执行 DGE。
- [GeometrySampling](GeometrySampling/README.md)：多组几何的自适应采样、阶段缓存和数据集导出。
- [最终场景渲染](../scene_visualization/README.md)：读取导出文件后独立调用 Blender。
- [历史重构报告](REFACTOR_REPORT.md)：记录当时的测试与性能，不作为当前默认参数来源。

以下命令从仓库根目录、已安装项目依赖的 Python 环境执行。物理采样需要 CUDA；
配置中的数据路径相对仓库根目录解析。先准备 `meshes.reconstruction_dir` 指向的
重建资产和 `scene_graph.optimization_plan_path`；几何随机化还需 FPSA manifests。
代码中省略字段时的缺省值与仓库 YAML 中显式设置的值可能不同，实际运行以加载后的
配置及 CLI 覆盖为准。

## Initial archive design

The initial archive is constructed before geometry reshaping. Geometry and
friction are fixed; each active object samples an object-local pose perturbation.
COM offsets are optimized only when `search.optimize_com_offset: true`; the
supplied YAML leaves this disabled. `IdentityGeometryProvider` is the extension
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

When a matching world-frame OBJ is available, the loader records the maximum
vertex reconstruction error in `mesh_manifest.json`; the world OBJ is not the
physics input. Scale and the fixed axis correction are baked into local geometry;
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

Select the initialization source in the Initial Archive YAML:

```yaml
meshes:
  pose_source: optimized  # raw (default) or optimized
```

`raw` loads the Newton-world pose from `params.npz`. `optimized` loads the
per-object `pose_optimization/optimized_params.npz` and converts its SAM3D
camera pose using `camera_to_world` in `params.npz`. The optimized scale is
applied to both the original mesh and its collision proxies. The manifest
records the selected parameter file. Missing optimized pose files cause an
explicit error. The CLI argument `--pose-source raw|optimized` overrides YAML.

### Scene-graph factorization

Sampling follows `scene_graph_artifacts/optimization_plan.json`. For
ExtractCupOnRack the graph produces two ordered optimization units:

1. Optimize `mug_tree` conditioned on `Plane`.
2. Jointly optimize `manipulated_cup` and `static_cup` conditioned on
   `mug_tree`.

PhysicsDR derives the mesh-object registry, stage order, and conditioned objects
from the optimization plan. Any number of ordered stages is supported. A stage
may reference conditioning objects optimized in any earlier stage. Independent
stages use their original world reference. When `scene_graph.relations_path` is
provided, the object-level graph determines required and allowed contacts:
stack, lean, hanging, and strong touch relations are required; other listed
relations are allowed. This avoids requiring all joint-unit members to touch
every conditioning object. Plans without a relations file retain their original
unit-level contact rules.

The Initial Archive YAML can override the graph contact policy, which applies
both during stage sampling and full-scene validation:

```yaml
scene_graph:
  touch_policy: required  # strong (default), required, or allowed
  required_contact_pairs:
    - [spoon, top_bowl]
```

`strong` requires only strongly coupled touch edges, `required` requires every
touch edge, and `allowed` makes touch edges optional. Other mandatory support
relations still contribute their own requirements. Explicit pairs must exist
in the object-level relation graph and are promoted to required contacts (for
example a containment relation). A missing required terminal contact forces
quality to zero.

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
0, & \text{infeasible or non-finite},\\
\dfrac{1}{1+J_{\mathrm{motion}}+\lambda_{\mathrm{drift}}L_{\mathrm{drift}}},
& \text{otherwise}.
\end{cases}
$$

Feasibility requires finite initial penetration within the configured limit,
all required terminal contacts, and no forbidden terminal contact. Contact
confirmation uses consecutive substep samples to reject one-frame jitter.
These contact gates apply during QD evaluation as well as final validation;
they are not only post-hoc filters. Non-finite quality is also set to zero.
Penetration and contact failures are hard constraints, not continuous losses.

### Physics feedback seed priority and refinement

Each QD iteration produces physics diagnostics for every evaluated world.
Even when the hard-constrained quality $Q(x)=0$, these diagnostics provide a
ranking for selecting promising seeds for the next physics-feedback emitter
iteration.

For a candidate $x$, define:

| Quantity | Definition |
| --- | --- |
| $M(x)$ | Number of required contact pairs missing during the terminal contact window |
| $F(x)$ | Number of forbidden contact pairs confirmed during the terminal contact window |
| $p(x)$ | Maximum penetration measured during the initial penetration window, in metres |
| $p_{\max}$ | Configured hard penetration limit, `objective.max_penetration` |
| $E_p(x)$ | Penetration excess $\max(0,p(x)-p_{\max})$ |
| $C(x)$ | $J_{\mathrm{motion}}(x)+\lambda_{\mathrm{drift}}L_{\mathrm{drift}}(x)$, the same continuous cost used by the physics quality |

Contact counts refer to object pairs, using the same contact-confirmation
logic as the hard constraints above. The penetration excess is zero whenever
the candidate satisfies the configured penetration limit.

The **feedback priority** $P(x)$ is

$$
P(x)=
\begin{cases}
1+Q(x), & Q(x)>0,\\
-\left[2.5M(x)+1.5F(x)+300E_p(x)
+0.03\min(C(x),50)\right], & Q(x)=0.
\end{cases}
$$

$P(x)$ is maximized. Every positive-quality candidate receives priority
above 1, while zero-quality candidates receive priority at or below 0. Among
zero-quality candidates, the four penalties are additive, allowing a candidate
with some constraint violations to outrank one with more severe violations.
The coefficients are fixed in `QD_Sampling._collect_physics_feedback()`.

| Penalty | Weight | Interpretation |
| --- | ---: | --- |
| Missing required contact | 2.5 | One missing required pair adds 2.5 to the loss |
| Forbidden contact | 1.5 | One confirmed forbidden pair adds 1.5 |
| Excess penetration | 300 per metre | Every additional millimetre beyond the limit adds 0.3 |
| Motion and drift | 0.03 | Each unit of continuous cost adds 0.03, capped at 1.5 |

For example, with a 2 mm penetration limit and continuous cost $C=0.4$:

| Candidate | Missing pairs | Forbidden pairs | Maximum penetration | Quality $Q$ | Priority $P$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 1 mm | 0.714 | 1.714 |
| B | 0 | 0 | 3 mm | 0 | -0.312 |
| C | 0 | 1 | 2 mm | 0 | -1.512 |
| D | 1 | 0 | 1 mm | 0 | -2.512 |
| E | 1 | 1 | 4 mm | 0 | -4.612 |

The resulting feedback allocation order is A, B, C, D, E. These priorities
are used exclusively by the physics-feedback seed pool. The scheduler and
GridArchive receive the original $Q(x)$ and every proposed candidate is
evaluated against the complete physics constraints.

#### Feedback pool and emitter allocation

1. After each rollout, encode both the sampled pose and the settled pose into
   the current stage's normalized solution coordinates. For the settled pose,
   replace only the optimized objects' poses and preserve the conditioned
   objects' poses. Both entries inherit the priority and quality of the
   evaluated rollout and are evaluated again when proposed.
2. Discard candidates with non-finite quality, non-finite priority, or invalid
   pose encodings.
   The shared `PhysicsFeedbackManager` replaces its pool with candidates
   from the latest iteration, sorts them by descending priority, and removes
   exactly duplicate solution vectors while keeping the highest-ranked entry.
3. Each `PhysicsFeedbackEmitter` requests up to 16 ranked seeds from the shared
   pool, with each direct seed allocated at most once across emitters in that
   iteration. Its batch of 32 proposals contains these direct replays and
   one mutation per allocated seed. If fewer than 16 direct seeds are
   available, it fills the remaining proposals by mutating randomly selected
   pool entries. With an empty pool, it samples uniformly within the nominal
   search bounds.

#### Local refinement

Let $z$ be a selected normalized seed and let $\sigma_0$ be the configured
`qd.physics_feedback.sigma`. A mutation samples Gaussian perturbation
$\epsilon\sim\mathcal N(0,\sigma^2 I)$ and proposes $z'=z+\epsilon$.

- For $Q>0$, the initial mutation scale is $\sigma=\sigma_0$.
- For $Q=0$, the initial scale is $\sigma=k\sigma_0$, with $k$ chosen
  uniformly from $\{1,3,6,12\}$. This mixes fine adjustments and larger local
  moves to establish missing contacts or break unwanted ones.
- For $Q=0$ in a joint optimization unit, each mutation attempt has a 65%
  probability of choosing one object uniformly and perturbing only its six
  pose parameters. The other objects retain their seed coordinates. The
  remaining 35% of attempts perturb the entire joint solution.

Direct replay and mutation candidates must satisfy the normalized proposal
bounds, including any configured `qd.physics_feedback.bound_slack`.
Out-of-bounds proposals are rejected. Each mutation tries up to 128 samples
per scale (up to six scale levels), increasing the scale after unsuccessful
attempts to reach the admissible region. If all attempts fail, the emitter
falls back to uniform sampling within the nominal bounds.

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
and once the archive contains at least $K$ elites **and** its best objective is
strictly greater than `qd.early_stop.min_best_quality` (0.8 in the supplied YAML).
An improvement resets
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

After QD completes, composition uses each selected elite's sampled pose.
For a Stage 1 parent elite $m$ and a Stage 2 child elite $n$, the parent
reference used during the child's optimization is the settled reference
$T_P^{\mathrm{ref},2}$. The transport into the selected sampled parent frame is

$$
B^m=T_P^{m,\mathrm{sampled}}(T_P^{\mathrm{ref},2})^{-1},
\qquad
T_C^{\mathrm{val}}=B^m T_C^{n,\mathrm{sampled}}.
$$

For arbitrary stage counts, composition visits the stages in optimization
order and transports each unit relative to its first non-plane conditioning
object, if present. The objects of a joint optimization unit always form one
node and contribute one coupled elite pose.

#### Grouped validation and compression

Set `validation.composition_strategy: grouped` to incrementally merge nodes in
optimization order. Each original node contributes its top
`validation.top_k_per_stage` elites (10 in the KitchenStack configuration).
The first two nodes form a Cartesian product of their sampled elites. Replay
every combination as a dynamic partial scene and retain only hypotheses with
quality at least `validation.quality_threshold`.

Compress the passed hypotheses with farthest-point sampling (FPS), reusing the
translation and rotation scales and distance threshold in
`archive_compression`. The intermediate compression budget is the smaller of
`archive_compression.size_budget` and `validation.top_k_per_stage`. The
relative-pose graph includes the prefix's parent-child and joint-unit edges,
with an additional world-frame pose for each active object. This preserves
absolute placement relevant to future interactions and ground contacts.

The compressed prefix then acts as one node, and its retained sampled
configurations are combined with the next node's sampled elites. The process
continues in optimization order until the complete scene has been validated.
For example, five nodes with $K=10$ have at most four products of $10\times10$
candidates each, instead of a single product of $10^5$ candidates. The
intermediate stages use the same physics duration, quality threshold, and
penetration and contact conditions, restricted to the objects present in that
prefix. All active objects are dynamic and contribute to intermediate quality.
Poses saved by intermediate validation are the input poses that passed the
rollout, preserving the sampled-pose convention for the next merge.

The complete scene's validation uses all original contact constraints and
the configured `validation.objective_all_objects` objective selection. Final
archive compression is performed by the normal downstream compression step.
If no hypothesis passes an intermediate merge, the grouped pipeline stops
and records that failed merge.

For `validation.composition_strategy: cartesian`, all stages form one flat
Cartesian product of sampled elites. If that product exceeds
`validation.max_composites`, the best-elite combination and a seeded subset
are selected. The grouped strategy evaluates each two-node product in full.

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

Each run writes one raw QD archive per stage, the candidate ledger, a composite ledger,
`stage_references.json`, the independent validation report, and all validated
composite hypotheses. `stage_references.json` records each stage's reference
poses and the conditioning record that supplied the transport frame. Composite
records include `stage_record_ids` in plan order. With grouped validation,
`physics_validation.json` also stores each merge's input counts, validation
records, and retained representatives under `groups`.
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
validation parameters are exposed in [`configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml`](configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml).
`visualization` controls replay videos, archive heatmaps and quality landscapes;
`scene_visualization` controls final Blender rendering. The supplied YAML enables
replay/analysis and disables final Blender rendering.

Run with the project Python environment:

```bash
python sim_newton_world/run_initial_archive.py --config sim_newton_world/PhysicsDR/configs/worldSampler/BookshelfStack/Config_InitialArchive.yaml
```

The YAML `output` selects the archive directory; `--output` overrides it.

Use `--no-visualization` to disable replay videos, heatmaps, landscapes and
compression/Blender figures. `--batch-size` overrides the **per-emitter** candidate
count, not total worlds or validation batch size. Each QD iteration evaluates the
entire population in one parallel GPU rollout. Tune `qd.single_object_emitters`
and `qd.multi_object_emitters` to the available GPU memory and the heaviest stage
in each category. `--duration` changes QD rollout duration; final validation uses
`validation.duration` (10 s in the supplied YAML).

Use `--render` to display batched hypothesis simulations, or
`--no-validation` when debugging QD alone. The latter does not change raw QD
behavior; it only skips the independent final validation pass. When using `conda run`, add `--no-capture-output` to see live progress.

`--render --render-collision-proxies` hides the original visual mesh and shows
the convex collision parts for debugging.

### Inspecting a saved hypothesis archive

Use the archive viewer to inspect completed optimization results without
rerunning QD. It joins the composite ledger with validation metrics, prints the
slot-to-composite mapping, and lays out the selected worlds in a grid.

For the common single-scene case, this smaller entry point reads one row
directly from `validated_initial_archive.json`. It opens the exact archived
pose for the default `composite_id=1477` (which must exist in your archive), runs the physics rollout, and shows MuJoCo
contact points and forces by default:

```bash
python sim_newton_world/visualize_initial_archive_seed.py
```

To inspect another composite, only pass its ID:

```bash
python sim_newton_world/visualize_initial_archive_seed.py \
  --composite-id 1477
```

The rollout resets every three seconds. Use `--no-loop` to let it continue;
use `--no-rollout` for a static archived pose or `--no-mujoco-contacts` to hide
the contact debug visualization:

```bash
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
python sim_newton_world/view_initial_archive.py \
  --archive outputs/initial_archive/ExtractCupOnRack \
  --status failed --sort max_penetration --descending --count 16
```

Useful debug views include:

```bash
# Only hypotheses rejected by the shared quality threshold.
python sim_newton_world/view_initial_archive.py \
  --status failed --failure-reason quality_below_threshold

# Inspect exact composite IDs and render CoACD proxies.
python sim_newton_world/view_initial_archive.py \
  --ids 303,1071,2863,3695 --collision-proxies

# Browser-based viewer; open http://localhost:8080.
python sim_newton_world/view_initial_archive.py --backend viser

# Query and print a page without loading Newton/CUDA meshes.
python sim_newton_world/view_initial_archive.py --list --status passed
```

## Geometry-aware contact pose transfer

独立实验现在按 `Plane → mug_tree → [manipulated_cup, static_cup]` 处理场景；
两只杯子联合优化，即使 static cup 使用 identity geometry。完整配置、输入文件、
CLI、输出和 identity 实验注意事项见 [PoseTransfer README](PoseTransfer/README.md)。
批量几何采样及 DGE 见 [GeometrySampling README](GeometrySampling/README.md)。
