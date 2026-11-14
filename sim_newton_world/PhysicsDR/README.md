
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

Each QD pose variable is a local rigid transform

$$
\Delta T_i=
\begin{bmatrix}
\exp([\delta\theta_i]_\times)&\delta t_i\\
0&1
\end{bmatrix},
\qquad
T_i^{\mathrm{sample}}=T_i^0\Delta T_i.
$$

Right multiplication makes both translation and rotation follow that object's
local axes. There is no parent-relative pose conversion: every object uses
$T_i^{\mathrm{sample}}=T_i^0\Delta T_i$ independently.

### Scene-graph factorization

Sampling follows `scene_graph_artifacts/optimization_plan.json`. For
ExtractCupOnRack the graph produces two ordered optimization units:

1. Optimize `mug_tree` conditioned on `Plane`.
2. Jointly optimize `manipulated_cup` and `static_cup` conditioned on
   `mug_tree`.

The stages maintain independent CMA-ME archives. Stage 1 simulates a dynamic
mug tree against the plane. Stage 2 simulates both dynamic cups while the mug
tree remains at its nominal world pose as a kinematic collision body. It does
not inherit a Stage 1 elite during optimization. When stage elites are combined,
the cups are transported by the selected mug-tree transform from its nominal
pose to its settled Stage 1 pose, as defined in the validation section below.

For a unit containing $n$ objects, the default pose-only solution is
$6n$-dimensional:

$$
x_i=(\delta t_i,\delta\theta_i).
$$

Every component is expressed in the object's local frame. Stage 1 is 6D and
Stage 2 is 12D. Setting `search.optimize_com_offset` adds the three-dimensional
COM offset $\Delta c_i$ for each object. Lateral, rolling, and torsional
friction are fixed for both objects and ground at `1.2`, `1e-5`, and `5e-4`
respectively.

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
\sum_i \frac{1}{T}\int_0^T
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
\sum_{i\in\mathcal C_l}\left[
\left(\frac{\lVert\mathbf p_i^f-\mathbf p_i^s\rVert}{s_p}\right)^2
+\lambda_d
\left(\frac{d_{SO(3)}(R_i^f,R_i^s)}{s_R}\right)^2
\right],
$$

where $\mathcal C_l$ is exactly `StagePlan.unit`; conditioned kinematic objects
do not contribute drift. The default scales are $s_p=0.02$ m and $s_R=10$
degrees. Maximum penetration is reduced on the GPU from contacts at every
MuJoCo-Warp solver step, so the hard constraint covers the complete rollout
without a separate collision pass or temporary physics batch. Contacts
involving a dynamic object are included, while fixed--fixed contacts are
ignored. Since pyribs maximizes quality, the reported objective is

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
(T_i^0)^{-1}T_i^{\mathrm{sample}}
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
│   ├── iteration_0001.mp4
│   └── ...
└── stage_2/
    ├── iteration_0001.mp4
    └── ...
```

### Physics validation boundary

Physics validation is a separate post-hoc pass. It never changes QD quality,
measures, emitter ranking, archive insertion, restart behavior, or candidate
generation. The raw QD archive is preserved exactly as produced by CMA-ME.

After QD completes, the top 64 elites from each independent stage are composed.
For a settled Stage 2 cup,

$$
T_{tree\rightarrow cup}^{(2)}=(T_{tree}^{0})^{-1}
T_{cup,\mathrm{settled}}^{(2)},
\qquad
T_{cup}^{val}=T_{tree,\mathrm{settled}}^{(1)}
T_{tree\rightarrow cup}^{(2)}.
$$

The resulting Cartesian product contains at most 4096 hypotheses. Validation
replays all three objects as dynamic bodies for the configured validation
duration by calling the same `evaluate()` path used by QD. The same motion,
drift, full-rollout penetration gate, and quality definition therefore apply;
there is no second set of stability metrics or relation-contact filters. A
composite is retained when its full-world quality is at least
`validation.quality_threshold`. Validation never feeds results back into
CMA-ME.

### Outputs

Each run writes both raw QD archives, the candidate ledger, a composite ledger,
the independent validation report, and all validated composite hypotheses.
Candidate records include motion cost, drift cost, per-object position and
rotation drift, per-object drift terms, and maximum full-rollout penetration.
Validation records contain the reused full-world quality and its component
costs rather than a separate metric suite.
The mesh manifest records scale, Newton-world translation and rotation,
nominal world transform, frame conventions, and the world-OBJ reconstruction
error when that oracle is available.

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
slot-to-composite mapping, and lays out the selected worlds in a grid:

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

The viewer starts a looped physics replay by default. Use `--paused` to start
paused, `--static` to inspect only the optimized initial poses, and the
viewer's Play/Pause, Step, and Reset controls for close inspection.


[objective_motion] cost(shape=2048, finite=2048/2048, range=[0.237985,28.0152], p50=3.10191, p90=13.7577) 

mean_linear_m_s(shape=2048x2, finite=4096/4096, range=[0.00131538,0.481674], p50=0.0343463, p90=0.18141) 

mean_angular_rad_s(shape=2048x2, finite=4096/4096, range=[0.00783552,5.87221], p50=0.355897, p90=2.15084) 

linear_term(shape=2048x2, finite=4096/4096, range=[0.0263075,9.63347], p50=0.686926, p90=3.6282) 

angular_term(shape=2048x2, finite=4096/4096, range=[0.015671,11.7444], p50=0.711794, p90=4.30168)


[objective_pose_drift] cost(shape=2048, finite=2048/2048, range=[0.0037061,331.978], p50=3.08237, p90=74.192) 

position_m(shape=2048x2, finite=4096/4096, range=[9.18895e-05,0.216185], p50=0.0113414, p90=0.0708522) 

rotation_deg(shape=2048x2, finite=4096/4096, range=[0.102993,139.585], p50=8.16382, p90=47.2558) term(shape=2048x2, finite=4096/4096, range=[0.000127185,302.927], p50=1.03297, p90=38.0812)


明确并统一 QD / Validation penetration 策略

现在有 penetration 的两种执行策略、多套 CUDA Graph callback

修改任务：

让两个阶段统一使用 rollout penetration。以删除 evaluate() 中用于区分前段、后段 penetration 检测的大量逻辑，减少 CUDA Graph 的执行分支。

evaluate 和 最终 validation 都使用全部 rollout 时候的 max penetration 

修改就是删除 QD 中的 penetration_steps=10。
