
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

### SAM3D object-local assets

Physics loads each canonical `result.obj`, not the pose-baked
`mesh_World_frame/object_world.obj`. The selected pose parameters come from
`params.npz` for `meshes.source: reconstructed`, or
`pose_optimization/optimized_params.npz` for `pose_optimized`. The first
camera-to-world matrix is loaded from `da3_output.npz` by default.

For raw SAM3D scale $s_i$, translation $t_i$, and a `wxyz` quaternion $q_i$,
the local physics vertices and nominal Newton-world pose are

$$
V_i^{\mathrm{local}}=
R_x(90^\circ)\operatorname{diag}(s_i)V_i^{\mathrm{result}},
$$

$$
R_i^0=R_{c2w}F R(q_i)^\top,
\qquad
t_i^0=R_{c2w}F t_i+t_{c2w},
\qquad
F=\operatorname{diag}(-1,-1,1).
$$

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

Right multiplication makes both translation and rotation follow the SAM3D
object-local axes. For a scene-graph child, the equivalent expression is

$$
T_{child}^{\mathrm{sample}}=
T_{parent}^{\mathrm{sample}}
T_{parent\rightarrow child}^{0}\Delta T_{child}.
$$

### Scene-graph factorization

Sampling follows `scene_graph_artifacts/optimization_plan.json`. For
ExtractCupOnRack the graph produces two ordered optimization units:

1. Optimize `mug_tree` conditioned on `Plane`.
2. Jointly optimize `manipulated_cup` and `static_cup` conditioned on
   `mug_tree`.

The stages maintain independent CMA-ME archives. Stage 1 simulates a dynamic
mug tree against the plane. Stage 2 simulates both dynamic cups while the mug
tree remains at its SAM3D nominal pose as a kinematic collision body. It does
not inherit a Stage 1 elite.

For a unit containing $n$ objects, the complete solution is $9n$-dimensional:

$$
x_i=(\delta t_i,\delta\theta_i,\Delta c_i),
$$

where every component is expressed in the object's local frame. Stage 1 is 9D
and Stage 2 is 18D. Lateral, rolling, and torsional friction are fixed for both
objects and ground at `1.2`, `1e-5`, and `5e-4` respectively.

### Collision geometry representation

The collision representation can be `coacd` or `sdf`; CoACD is the default.
Both representations use the scaled and axis-corrected canonical local frame.

In CoACD mode, `coacd_convex_decomposition` produces a cached
`result_coacd.obj` from `result.obj`. Every component is transformed into the
same local frame and attached to one rigid body. Since the proxy is canonical,
changing nominal pose parameters does not rerun CoACD. Collision proxies are
hidden unless `render_collision_proxies` is enabled.

In SDF mode, the transformed canonical mesh is one SDF collision shape. Both
modes use mass, inertia, and COM from that same local mesh. Collision shapes
have zero density, so the number of convex parts cannot change body mass.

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

Diversity is computed exclusively from pre-simulation sampled poses. COM and
settled poses are not measures. For each configured relative-pose entry,

$$
\Delta T_{descriptor}=
(T_{parent\rightarrow child}^{0})^{-1}
T_{parent\rightarrow child}^{\mathrm{sample}}
$$

provides normalized local translation and an SO(3) rotation vector.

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
replays all three objects as dynamic bodies and checks penetration, tail
velocity, pose drift, finite state, and required scene-graph contact
persistence. It never feeds results back into CMA-ME. Every passing composite
is retained for later geometry reshaping.

### Outputs

Each run writes both raw QD archives, the candidate ledger, a composite ledger,
the independent validation report, and all validated composite hypotheses.
The mesh manifest records raw SAM3D parameters, scale, camera pose/index,
nominal world transform, frame convention, and the world-OBJ reconstruction
error when that oracle is available.

### Running

The default configuration uses canonical `result.obj` geometry and unoptimized
`params.npz` poses. All mesh, search-bound, shape, solver, objective, QD, and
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

Use `--collision-representation sdf` to run the SDF baseline. With CoACD,
`--render --render-collision-proxies` hides the original visual mesh and shows
the convex collision parts for debugging.
