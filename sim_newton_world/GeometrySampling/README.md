# Geometry dataset sampling

`GeometrySampling` builds a geometry-randomized dataset from a compressed
initial archive.  It is driven by the configured SceneGraph and FPSA manifests;
the controller itself does not contain CupOnRack object names.

Every Joint Node member is optimized simultaneously with six variables per
object: two cups use a 12-dimensional solve and DGE codec. Parent Node poses
stay fixed during this stage. A member without an FPSA manifest keeps its
identity mesh but its pose is still optimized against the changed parent.

The full-scene source contact cache (v3) includes inter-node and intra-node
observations. All persistent inter-node anchors are mandatory. Parent-only and
parent-plus-intra-node subsets are generated proactively within one shared
hypothesis budget. Every moving/fixed pair and unordered moving/moving pair participates in
collision loss regardless of the selected subset. Bootstrap and final physics
validation simulate the other node members too; peer contact is allowed but
is neither required nor forbidden.

Checkpoints use version 3 with `pose_optimization: joint_6dof_per_object`.
Older single-target checkpoints require a new output directory.

Production run:

```bash
conda run -n newton18_ab python -m sim_newton_world.run_geometry_dataset \
  --config sim_newton_world/PhysicsDR/Config_GeometryDataset.yaml
```

Resume from the last completed geometry epoch:

```bash
conda run -n newton18_ab python -m sim_newton_world.run_geometry_dataset --resume
```

Small GPU integration run:

```bash
conda run -n newton18_ab python -m sim_newton_world.run_geometry_dataset \
  --smoke --output /tmp/worldsampler_geometry_smoke
```

The bootstrap gate accepts only positive physics objectives.  Empty or
zero-objective seed pools never fall back to uniform exploration.  DGE keeps a
branch-local historical positive pool and reuses a fixed mixed-geometry batch
topology across its rounds.

With `dataset_generation.visualization.enabled: true`, every optimizer output,
bootstrap evaluation, active DGE round, and final full-scene validation gets a
directory containing `hypotheses.json`, a tiled `hypotheses.png`, and (for
physics phases) a tiled `rollout.mp4`.  Rollout videos are deferred until the
end of the geometry epoch and use an isolated read-only evaluator, so they do
not evict the sampling evaluator's DGE topology cache.  Resume skips MP4 files
that are already complete and reconciles all events through
`visualization/visualization_manifest.jsonl`.

The output directory contains:

- `scenes.jsonl`: final 10-second-validated unique scenes and lineage;
- `geometry_manifest.json`: the exact FPSA catalog snapshot;
- `coverage_report.json`: success/exhaustion evidence per geometry;
- `failures.jsonl`: optimizer, bootstrap, DGE, and final-gate failures;
- `epoch_metrics.jsonl`: batch sizes, topology builds, cache hits, and timing;
- `source_contact_cache.json`: reusable contact anchors for archive seeds;
- `checkpoint.json`: deterministic epoch-boundary resume state.
- `visualization/`: exact hypothesis inputs, grids, rollout MP4s, and manifest.
