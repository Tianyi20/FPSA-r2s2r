# SceneGraph-Codex

Multi-view physical scene-graph reasoning via the locally authenticated Codex
CLI. This implementation reuses the RGB/mask preparation, inventory/relation
prompts, schemas, joint-node construction, graph contraction, physics ordering,
and visualization from SceneGraph-Generation.

## Run with Codex

On the local WorldSampler machine, open a terminal and prepare the environment:

```bash
cd /home/iadc/WorldSampler/SceneGraph-Codex
python -m pip install -e .
codex login status
```

The Codex CLI must be installed and authenticated. The command uses its
configured model and reasoning effort, and calls the configured model service.
If the login status reports that the CLI is unauthenticated, run `codex login`
and complete the sign-in flow.

### Run one scene

```bash
python infer.py \
    --config configs/WorldSampler/bookshelf_stack.json \
    --backend codex
```

Choose the config for the desired scene:

| Scene | Config under `configs/WorldSampler/` |
| --- | --- |
| ExtractCupOnRack | `extract_cup_on_rack.json` |
| KitchenStack | `kitchen_stack.json` |
| BookshelfStack | `bookshelf_stack.json` |
| BulbAssembly | `bulb_assembly.json` |
| LaptopSupport | `laptop_support.json` |

The command runs both VLM stages, validates the physical dependencies, constructs
joint nodes, computes the optimization order, and renders both visualizations.
Use `--model-id` to explicitly select an available Codex model. Codex CLI
does not expose an equivalent to Qwen's `--max-new-tokens` option.

### Run from a Codex chat

In a Codex chat opened in the WorldSampler repository, send:

> Run SceneGraph-Codex for configs/WorldSampler/bookshelf_stack.json and show the
> physical dependencies and optimization order.

### Run all five scenes

From `/home/iadc/WorldSampler/SceneGraph-Codex`:

```bash
for scene in extract_cup_on_rack kitchen_stack bookshelf_stack bulb_assembly laptop_support; do
    python infer.py --config "configs/WorldSampler/${scene}.json" --backend codex || break
done
```

Each scene writes to its own dataset directory. Rerunning a scene replaces its
previous Codex outputs.

### Inference inputs

The config supplies the object registry and local dataset directory. Each
object receives its RGB-preserving highlighted views for inventory inference.
The final relation call receives the paired original RGB/colored segmentation
images, their labels, and the inventory. The adapter asks Codex to use only
these inputs and return the existing structured JSON schema. It makes each
call in an ephemeral CLI session with a temporary working directory and a
read-only sandbox.

## Qwen comparison

The original Qwen model, tokenizer and server dataset paths remain in the
same config files. Install the optional Qwen dependency in an environment that
supports vLLM, then run:

```bash
python -m pip install -e '.[qwen]'
VLLM_WORKER_MULTIPROC_METHOD=spawn python infer.py \
    --config configs/WorldSampler/bookshelf_stack.json \
    --backend qwen --max-new-tokens 1024
```

Use `--dataset-dir /path/to/dataset` to override a dataset path for either
backend. For same-input comparisons, use the same captures and object registry
with both backends.

## Results

Each run writes the following under its dataset directory, using the backend
name (`codex` or `qwen`):

- `scene_graph_codex.json` (or `scene_graph_qwen.json`)
- `scene_graph_artifacts_codex/` (or `scene_graph_artifacts_qwen/`)
  - generated RGB-preserving object highlights and colored segmentations
  - `object_inventory.json`
  - `scene_graph_vlm_raw.json`, `scene_graph_vlm.json`, `normalizations.json`
  - `optimization_plan.json`
  - `visualizations/physical_dependency/`
  - `visualizations/optimization_order/`

Optimization ordering is computed from the validated physical dependencies
by the deterministic graph algorithm. Independent parents supporting the same
object form a joint optimization unit with it. Upstream supporters can be
optimized separately first. When a supported object also touches an independently
ground-supported object, a touch of confidence 0.40 or higher is treated as a
potential second constraint for grouping. The saved physical relation remains
an undirected touch. For ordinary contacts between non-root objects, every touch
with confidence at least 0.65 participates in joint-node construction. The VLM's
`joint_optimization_candidate` and `coupling_strength` fields are descriptive
metadata for these grouping decisions. Touch edges are processed in descending
confidence order. Two groups can merge when their combined size is at most six
and every cross-group pair has a qualifying touch (cross-touch density 1.0).
The optimization diagrams display the resulting
dependency branches, with step numbers indicating the computed execution order.

After changing the joint-node or ordering logic, regenerate the optimization
plan and visualizations using the saved physical scene graph:

```bash
python infer.py --config configs/WorldSampler/bookshelf_stack.json \
    --backend codex --recompute-optimization
```

This command loads the existing graph and inference metadata and updates the
derived optimization outputs.

The five configs under `configs/WorldSampler` point to the corresponding
datasets in the local WorldSampler checkout for Codex.

## Tests

```bash
python -m pytest -q
```
