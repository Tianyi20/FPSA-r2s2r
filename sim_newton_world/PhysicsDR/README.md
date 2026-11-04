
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

Before we randomize each object's geometry with our graph-guided Monte Carlo sampling, we have to find an initial guess that removes all interpenetration and floating artifacts. Because we have to ensure the contact is stable enough to find the support point, support normal, local curvature for further graph-guided transition with geomtries reshaping. For the initial hypotheses sampling, we do not involve objects' geometries randomization. We only consider poses, center of mass, and friction. For such hypotheses sampling, we also use scene-graph to guide and prevent numerical explosion. To save sampling budegt, we also apply Quality and Diversity Optimization.



## Initial archive design

The initial archive is constructed before geometry reshaping. Geometry is fixed
to the reconstructed mesh, while each active object samples pose, center of
mass, and friction. A no-op `IdentityGeometryProvider` implements the current
geometry interface so shape reshaping can be added later without changing the
QD loop or archive format.

### Scene-graph factorization

Sampling follows `scene_graph_artifacts/optimization_plan.json`. For
ExtractCupOnRack the graph produces two ordered optimization units:

1. Optimize `mug_tree` conditioned on `Plane`.
2. Jointly optimize `manipulated_cup` and `static_cup` conditioned on
   `mug_tree`.

For a unit containing $n$ objects, its pose block is $6n$-dimensional and
its complete solution block is $10n$-dimensional:

$$
x_i=(\Delta t_i,\Delta r_i,\Delta c_i,\log\mu_i),
$$


where translation, SO(3) rotation-vector, local COM offset, and friction have
dimensions 3, 3, 3, and 1. Parent hypotheses are inherited from the previous
graph stage instead of optimizing the Cartesian product of all objects.

The world-frame reconstructed meshes first have to be centered around an
object pivot. Their vertices already contain the reconstructed world pose, so
applying body rotations directly to the original vertices would incorrectly
rotate them around the world origin.

### Collision geometry representation

Mesh source and collision representation are configured independently. The
source can be the reconstructed world-frame OBJ or the pose-optimized mesh;
the collision representation can be `coacd` or `sdf`. The default initial
archive uses CoACD.

In CoACD mode, `coacd_convex_decomposition` produces a cached
`*_coacd.obj`. Every convex component is loaded as a separate Newton convex
shape, but all components remain attached to the same rigid body. Convex
parts therefore do not add pose variables or change the scene-graph/QD
factorization. The original reconstructed mesh remains the visual geometry;
collision proxies are hidden unless `render_collision_proxies` is enabled.

In SDF mode, the original mesh is used as one SDF collision shape and the
existing Newton SDF cache settings apply. Both modes use the same canonical
mass, inertia, and COM computed from the reconstructed mesh. Collision shapes
have zero density so changing the number of convex parts cannot change body
mass; sampled COM offsets are applied once at the rigid-body level.

The two modes share the Newton collision pipeline and SolverMuJoCo. Only the
collision geometry changes. Contact records from all CoACD parts are mapped
back to their logical object before post-hoc physics validation.

### Quality objective

QD quality uses motion only. It does not contain penetration, floating,
contact, or stability constraints. For simulation duration $T$,

$$
J_{\mathrm{motion}}=
\sum_i w_i\frac{1}{T}\int_0^T
\left[
\frac{\lVert\mathbf v_{i,\mathrm{COM}}(t)\rVert_2}{v_i^\star}
+
\lambda_R
\frac{\lVert\boldsymbol\omega_i(t)\rVert_2}{\omega_i^\star}
\right]dt.
$$

$v_i^\star$ and $\omega_i^\star$ are configurable characteristic linear
and angular velocity scales. The implementation integrates velocity
magnitudes at every physics substep with the trapezoidal rule and divides by
the actual simulated duration. It must not integrate velocity vectors first,
because motion in opposite directions would cancel. Since pyribs maximizes
quality, the reported objective is

$$
Q(x)=\frac{1}{1+J_{\mathrm{motion}}(x)}.
$$

### Diversity descriptor

Diversity is computed exclusively from pre-simulation sampled poses. COM,
friction, and settled poses are not measures. The descriptor is configurable
as a list of relative-pose entries, with six dimensions per entry: normalized
translation followed by a normalized SO(3) rotation vector.

The initial ExtractCupOnRack implementation uses only

$$
T^{\mathrm{sampled}}_{\mathrm{mug\_tree}\rightarrow
\mathrm{manipulated\_cup}}\in\mathbb R^6.
$$

Although both cups are jointly optimized with a 12D pose block, the archive
does not concatenate both cups, the rack, or all three object poses into an
18D measure by default. A `CVTArchive`, `EvolutionStrategyEmitter`, and
`Scheduler` implement CMA-ME.

### Physics validation boundary

Physics validation is a separate post-hoc pass. It never changes QD quality,
measures, emitter ranking, archive insertion, restart behavior, or candidate
generation. The raw QD archive is preserved exactly as produced by CMA-ME.

After QD completes, archive elites are replayed from their settled poses and
checked for penetration, tail velocity, pose drift, and required scene-graph
contact persistence. Only hypotheses that pass this independent validation are
written to the validated initial archive used by later geometry reshaping.

### Outputs

Each run writes the raw QD archive and candidate ledger for every graph stage,
the independent validation report, and the validated final hypotheses. Every
hypothesis records sampled and settled poses, COM offsets, friction,
per-object normalized linear/angular velocity integrals, total motion cost,
quality, diversity measures, and its parent hypothesis ID.

### Running

The default configuration uses the unoptimized reconstructed
`mesh_World_frame/object_world.obj` files. All mesh, search-bound, shape,
solver, objective, QD, and validation parameters are exposed in
`Config_InitialArchive.yaml`; rendering is controlled by the command-line
runner.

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

Use `--collision-representation sdf` to run the SDF baseline. With CoACD,
`--render --render-collision-proxies` hides the original visual mesh and shows
the convex collision parts for debugging.
