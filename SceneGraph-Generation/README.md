# SceneGraph-Generation

Multi-view physical scene-graph inference for WorldSampler, followed by
joint-node-aware physics optimization ordering.

The current deployment uses a 4-bit W4A16/AWQ build of
`Qwen3-VL-30B-A3B-Instruct`. It occupies about 18.25 GiB of GPU memory in vLLM
and runs on the server's single A100 40 GB GPU.

## Pipeline

For every RGB view under `images/`, the pipeline loads the same-named binary
mask from each object directory and combines all instances into one flat-color
segmentation image. Instance RGB labels remain consistent across views.

Both VLM stages receive paired inputs:

1. Original RGB image.
2. One colored segmentation image containing all objects in that view.

Following the Tetris3D prompting structure, the first stage constructs an
object inventory tied to exact segmentation RGB labels. The second stage uses
the inventory and the same RGB/segmentation pairs to infer `stack`, `lean`,
`contain`, `hanging`, and `touch` relations with confidence scores.

The segmentation colors provide identity and visible extent only. They are not
the real object colors. Depth, point clouds, meshes, simulator state, and
human-authored appearance descriptions are not used.

After VLM inference, the pipeline runs three separate components:

- `construct_joint_nodes(scene_graph)`: groups multi-support configurations and
  relevant touch constraints.
- `contract_graph(scene_graph, joint_nodes)`: contracts joint groups while
  preserving internal and external physical dependencies.
- `compute_physics_optimization_order(contracted_graph)`: computes a
  confidence-weighted optimization order over singleton and joint nodes.

## Current installation on `render1`

The tested deployment is installed at the following paths:

| Item | Path |
| --- | --- |
| Repository | `/home/render1/tianyi/FPSA-r2s2r` |
| Scene-graph code | `/home/render1/tianyi/FPSA-r2s2r/SceneGraph-Generation` |
| Conda environment | `/home/render1/anaconda3/envs/scenegraph-vllm` |
| Quantized Qwen model | `/home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16` |
| Fixed tokenizer | `/home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16-tokenizer-fixed` |
| Demo dataset | `/home/render1/tianyi/FPSA-r2s2r/source_worlds/WorldSampler/dataset/ExtractCupOnRack` |

Tested package versions:

```text
Python       3.12.16
torch        2.9.1+cu128
vLLM         0.15.1
transformers 4.57.6
Pillow       13.0.0
pydantic     2.14.2
```

## Environment installation

On the server:

```bash
ssh -p 10101 render1@10.120.16.130
cd /home/render1/tianyi/FPSA-r2s2r/SceneGraph-Generation

source /home/render1/anaconda3/etc/profile.d/conda.sh
conda create -n scenegraph-vllm python=3.12 -y
conda activate scenegraph-vllm

python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pip install "Pillow>=12"
```

`pyproject.toml` pins vLLM to `0.15.1`. Installing the project therefore pulls
the matching vLLM stack; the versions listed above describe the deployment that
has been tested on this server.

## Model installation

The deployed weights come from the Hugging Face repository
`cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit` and are stored locally under the
W4A16 directory name used by the config.

### Recommended: download locally, then upload

The server network can be slow. Downloading on the local machine and uploading
through SSH is usually more reliable:

```bash
python -m pip install "huggingface_hub[cli]"

hf download cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit \
  --local-dir ./Qwen3-VL-30B-A3B-Instruct-W4A16

ssh -p 10101 render1@10.120.16.130 \
  "mkdir -p /home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16"

rsync -av --info=progress2 -e "ssh -p 10101" \
  ./Qwen3-VL-30B-A3B-Instruct-W4A16/ \
  render1@10.120.16.130:/home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16/
```

`scp -P 10101 -r ...` can be used instead of `rsync`, but `rsync` is easier to
resume after an interrupted transfer.

### Alternative: download directly on the server

```bash
conda activate scenegraph-vllm
hf download cyankiwi/Qwen3-VL-30B-A3B-Instruct-AWQ-4bit \
  --local-dir /home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16
```

### Create the fixed tokenizer directory

The separate tokenizer directory enables `fix_mistral_regex`, avoiding the
tokenizer-regex issue reported by Transformers for these weights:

```bash
conda activate scenegraph-vllm
python - <<'PY'
from transformers import AutoTokenizer

model_path = "/home/render1/models/Qwen3-VL-30B-A3B-Instruct-W4A16"
tokenizer_path = model_path + "-tokenizer-fixed"

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    fix_mistral_regex=True,
)
tokenizer.save_pretrained(tokenizer_path)
print(tokenizer_path)
PY
```

The model and tokenizer paths are selected in
`configs/extract_cup_on_rack.json`.

## Dataset layout

For each RGB filename, every configured object must have a corresponding mask
with the same filename:

```text
ExtractCupOnRack/
├── images/
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   └── 4.png
├── manipulated_cup/
│   └── 1.png ... 4.png
├── mug_tree/
│   └── 1.png ... 4.png
└── static_cup/
    └── 1.png ... 4.png
```

Masks may be RGBA images with an alpha foreground or grayscale binary masks.
The config contains only the object IDs and does not contain category, color,
material, or shape descriptions. Four views produce eight VLM images: four RGB
images plus four generated colored segmentation images.

## Reproduce `ExtractCupOnRack`

```bash
ssh -p 10101 render1@10.120.16.130
source /home/render1/anaconda3/etc/profile.d/conda.sh
conda activate scenegraph-vllm
cd /home/render1/tianyi/FPSA-r2s2r/SceneGraph-Generation

VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python infer.py \
  --config configs/WorldSampler/extract_cup_on_rack.json \
  --max-new-tokens 1024
```

The final scene graph is written to:

```text
/home/render1/tianyi/FPSA-r2s2r/source_worlds/WorldSampler/dataset/ExtractCupOnRack/scene_graph.json
```

Intermediate outputs are written under `scene_graph_artifacts/`:

```text
colored_segmentations/  # one combined instance map per RGB view
object_inventory.json
scene_graph_vlm_raw.json
scene_graph_vlm.json
normalizations.json
optimization_plan.json
visualizations/
├── physical_dependency/  # mask-grounded relations + embedded dependency graph
└── optimization_order/   # mask-grounded steps + embedded graph with JOINT units
```

Each visualization keeps the original RGB dimensions. Translucent instance masks,
object labels, and thick arrows are attached to the actual objects. A compact graph
is embedded into the corner with the least mask overlap, preferring the bottom-right
corner when multiple positions are equally clear. One image of each type is generated
for every input view.

The current demo result contains the following optimization units:

```text
[mug_tree]
[manipulated_cup, static_cup]
```

The two cups form a joint node because the inferred graph contains a relevant
`touch` relation between them.

## Tests

```bash
source /home/render1/anaconda3/etc/profile.d/conda.sh
conda activate scenegraph-vllm
cd /home/render1/tianyi/FPSA-r2s2r/SceneGraph-Generation
python -m pytest -q
```
