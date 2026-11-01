# Function-Preserving Data Generation for Zero-Shot Real-to-Sim-to-Real Manipulation

conda 环境: 全部使用 newton conda 环境运行 程序


/home/iadc/WorldSampler/sim_newton_world/source_worlds/ contains the simulation source dataset for our evaluation. We aim to use three datasets for our evaluation.

1. Our new created dataset. (Can evaluate reconstruction quality; Can evaluate uncertainty generalization) Path: sim_newton_world/source_worlds/WorldSampler
2. physics_constrained_Real2Sim (Can evaluate reconstruction quality)
3. Tetris3D: 3D Scene Generation with Objects That Fit Together (Can evaluate reconstruction quality)

Because the physics_constrained_Real2Sim and Tetris3D only focus on real2sim, they do not have robotics task setting. For our own dataset, we not only create a scene with multiple objects but also design a task evaluation with a franka panda robot. 

TODO： Build on own scene. 我们之前用 pybullet 仿真器搭建了一个 cup on rack 的场景的 simulation 和 gym 环境下面的 evaluation, 我们用上自己的 egl patchs 重新构建一下 (之前是 cpu 渲染的环境)，然后 输出的格式. 有点类似于在 我们 sim_world 这个文件夹 里面的 任务 变成有复杂 contacts 的multiple objects 任务，然后再 封装 一个 MV_Sim_Collect 作为 multiple camera views 一层。



\section{Problem Definition}

We consider physically consistent world reconstruction from sparse multi-view observations for Real2Sim2Real manipulation. We assume a static tabletop scene composed of multiple rigid objects, where objects exhibit inter-object relations such as support, leaning, containment, and contact. The robot is equipped with few eye-on-base RGB-D cameras and a wrist
fisheye RGB camera with known camera intrinsics and extrinsics. Given $K$ RGB-D images and corresponding instance masks, $ \mathcal{O}=\{(I_k,S_k)\}_{k=1}^{K},
$ a multi-view reconstruction model provides initial object meshes and poses
$\widehat{\mathcal W} = \{(\widehat{M}_i,\widehat{T}_i)\}_{i=1}^{N},$    
together with a scene graph $\mathcal{G}$ describing inter-object relations. 

Because observations are sparse and reconstruction errors are present, $\widehat{\mathcal W}$ represents only one hypothesis of the underlying physical scene. Our goal is therefore not to recover a single digital twin, but to construct a finite set of world hypotheses $\mathbb{W} = \{\mathcal{W}^{m}\}_{m=1}^{M} $, where
$
\mathcal{W}^{m}
=
\{(M_i^{m},T_i^{m},c_i^{m},f_i^{m})\}_{i=1}^{N},
$
covering uncertainty in object geometry $M_i$, pose $T_i$, center of mass $c_i$, and friction $f_i$.
% From a Bayesian perspective, $\mathbb{W}$ is a finite Monte Carlo approximation to the physically feasible support of $p(\mathcal{W}\mid\mathcal{O},\mathcal{G})$. 
To make problem tractable, we use the scene graph $\mathcal{G}$ to organize objects into physically coupled groups and factorize Monte Carlo sampling as
$
p(\mathcal{W}\mid\mathcal{O},\mathcal{G})
=
\prod_{l=1}^{L}
p\!\left(
    \mathcal{W}_{\mathcal{C}_l}
    \mid
    \mathcal{O},
    \mathcal{G},
    \mathcal{W}_{\mathcal{C}_{<l}}
\right),
$
where $\mathcal{C}_l$ denotes an object or a physically coupled object group. Each hypothesis samples geometry through shape reshaping, together with pose and physical parameters, and is evaluated by physical stability. Under a finite sampling budget, we employ quality-diversity optimization to retain hypotheses that jointly maximize stability and coverage of reconstruction uncertainty. Visual domain randomization is further applied for policy learning, enabling zero-shot transfer to the real scene without real-world fine-tuning.



## Tested configuration

The release has been tested on Linux x86-64 with Python 3.9, an NVIDIA GeForce RTX 5080 (16 GB), CUDA 12.8, PyTorch 2.8.0, and PyBullet 3.2.7. The prebuilt slippage-reshaping wheel is specific to CPython 3.9 on Linux x86-64. Other platforms can build that binding from source.

GPU rendering requires a working host NVIDIA driver and EGL/OpenGL installation. The CUDA toolkit and NVIDIA driver are not bundled with this repository.

## Installation

Clone the repository with its submodules:

```bash
git clone --recurse-submodules https://github.com/FPSA-r2s2r/FPSA-r2s2r.git
cd FPSA-r2s2r
```

If the repository was cloned without submodules:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

Create the tested Python environment and install the CUDA 12.8 PyTorch wheels:

```bash
conda create -n PhyDomain python=3.9 -y
conda activate PhyDomain

conda install cuda -c nvidia/label/cuda-12.8.0
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the project dependencies. `DP_requirements.txt` includes `requirements.txt`; use only the first command if you need FPSA and simulation without policy training.

```bash
# FPSA, asset generation, and simulation only
python -m pip install -r requirements.txt

# Additional dependencies for data conversion and Diffusion Policy training
python -m pip install -r DP_requirements.txt
```

### Build the patched PyBullet EGL renderer

The local [pybullet-egl-patch](pybullet-egl-patch/README.md) fixes dynamic texture replacement in PyBullet's EGL renderer. Building it requires Git, GNU Make, a C++ compiler, and a working EGL/OpenGL driver.

```bash
conda activate PhyDomain
cd pybullet-egl-patch
./scripts/build_plugin.sh --python "$(which python)"
python -m pip install -e .
cd ..
```

The build runs the renderer smoke tests automatically. Because the plugin exchanges private Bullet C++ objects with `pybullet.so`, rebuild it in the environment that will run the simulations.

### Install the slippage-preserving reshaping binding

The submodule includes a prebuilt CPython 3.9/Linux x86-64 wheel:

```bash
python -m pip install --force-reinstall --no-deps \
  FPSA/slippage-preserving-reshaping/slippage_reshaping_wheel_packager/dist/slippage_reshaping-0.1.0-cp39-cp39-linux_x86_64.whl
```

To rebuild the binding and wheel on Linux (Optional):

```bash
python -m pip install pybind11 build wheel setuptools
cmake -S . -B build_py -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(which python)"
cmake --build build_py --target slippage_reshaping_cpp -j$(nproc)
bash slippage_reshaping_wheel_packager/prepare_and_build_wheel.sh
```

Set the repository root on `PYTHONPATH` before running the examples:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Task and configuration lookup

| Task | FPSA asset config | Simulation config | Policy task config | Cameras | Training workspace |
|---|---|---|---|---|---|
| Pick-up | [`bracket_meta.yaml`](FPSA/configs/bracket/bracket_meta.yaml) | [`Config_PickUp.yaml`](sim_world/Config_PickUp.yaml) | [`FPSA_PickUp.yaml`](diffusion_policy/config/task/FPSA_PickUp.yaml) | eye-on-base | [`FPSA_AgentOnly_workspace.yaml`](diffusion_policy/config/FPSA_AgentOnly_workspace.yaml) |
| Screw fastening | [`wrench_meta.yaml`](FPSA/configs/wrench/wrench_meta.yaml) | [`Config_Wrench.yaml`](sim_world/Config_Wrench.yaml) | [`FPSA_Wrench.yaml`](diffusion_policy/config/task/FPSA_Wrench.yaml) | eye-on-base + wrist | [`FPSA_FishEye_workspace.yaml`](diffusion_policy/config/FPSA_FishEye_workspace.yaml) |
| Assembly | [`assembly_meta.yaml`](FPSA/configs/assembly/assembly_meta.yaml) | [`Config_Assembly.yaml`](sim_world/Config_Assembly.yaml) | [`FPSA_Assembly.yaml`](diffusion_policy/config/task/FPSA_Assembly.yaml) | eye-on-base + wrist | [`FPSA_FishEye_workspace.yaml`](diffusion_policy/config/FPSA_FishEye_workspace.yaml) |
| Gear extraction | [`gear_meta.yaml`](FPSA/configs/gear/gear_meta.yaml) | [`Config_Gear.yaml`](sim_world/Config_Gear.yaml) | [`FPSA_Gear.yaml`](diffusion_policy/config/task/FPSA_Gear.yaml) | eye-on-base + wrist | [`FPSA_FishEye_workspace.yaml`](diffusion_policy/config/FPSA_FishEye_workspace.yaml) |

## End-to-end usage

### 1. Generate function-preserving assets

The grasp-based randomizer transfers the initial grasp and collision proxy:

```bash
python FPSA/grasp_randomizer.py \
  --meta FPSA/configs/assembly/assembly_meta.yaml
```

The tool randomizer transfers the wrench frame, resets the output mesh to that frame, and writes the wrench-to-TCP transform:

```bash
python FPSA/tool_randomizer.py \
  --meta FPSA/configs/wrench/wrench_meta.yaml
```

See [FPSA/README.md](FPSA/README.md) for all supplied configurations, output files, sampling semantics, and custom-object instructions.

Visualize the augmented objects through MeshLab or our script:

```
python visualize_augmented_objects.py   --root ./data/objects/wrench/fpsa_aug_outputs   --samples-per-label 7
```

![pic](pictures/augmented_wrench_overview.png)


### 2. Configure and preview a simulation task

Each `sim_world/Config_*.yaml` file contains the asset paths, randomization ranges, collection settings, and output directory for one task. Before collection:

1. Change `mp_collect.output_root` to a writable location.
2. Change `make_scene.distractor_root` to your Google Scanned Objects directory ([GSO dataset](https://huggingface.co/datasets/suvadityamuk/google-scanned-objects)), or set `make_scene.randomize_distractors: false`.
3. Reduce `mp_collect.num_processes` if GPU memory is limited. The supplied value of 10 was tested with 16 GB VRAM.

Run a single-process GPU-rendered preview:

```bash
python demo.py sim_world/Config_Gear.yaml
```

The running pictures is saved online at [temp_agentview](temp_agentview.png) and [temp_fisheye](temp_fisheye.png).

![pic](temp_agentview.png)

### 3. Generate synthetic demonstrations

The paper uses 3,000 synthetic episodes per task:

```bash
python MP_collectdata.py sim_world/Config_Assembly.yaml \
  --num-episodes 3000 \
  --num-processes 10
```

Collection settings can be overridden on the command line. Use `--resume` to continue the most recent run under the configured `output_root`; incomplete episode directories are detected and regenerated. The collector periodically restarts workers according to `mp_collect.restart_every` to bound long-running renderer memory growth.

Visualize the generated scenes through any media player or our script:

```
python visualize_scenes.py --root /path/to/collection/run --episodes 4 --frames 6 --camera both
```

![pic](pictures/scene_atlas.png)

### 4. Convert episodes to a Diffusion Policy replay buffer

```bash
python MP_replaydata.py \
  --data_root /mnt/storage/FPSA_data/task_pickup/20261022_165350 \
  --out_path ./data/DP_data/PickUp/FPSA_Assembly.zarr \
  --use_eye_in_hand \
  --num_workers 1
```

python MP_replaydata.py \
  --data_root /mnt/storage/FPSA_data/task_assembly/20261029_133638 \
  --out_path ./data/DP_data/Assembly/FPSA_Asssembly.zarr \
  --use_eye_in_hand \
  --num_workers 20


`data_root` must be the run directory that contains `episodes/`. Use `--no-use_eye_in_hand` for the pick-up task. Video decoding is memory-intensive; start with one worker and increase gradually if sufficient RAM is available.

### 5. Train a policy

We use Diffusion Policy as a deliberately simple, data-driven test bed. Unlike pretrained policies such as π0 or π0.5, it introduces no large-scale vision-language-action prior, so its behavior more directly reflects the demonstrations on which it is trained. Our data generation method is policy-agnostic, and we expect stronger pretrained policies to benefit from the same data as well, although that evaluation is beyond the present scope.

Update `dataset_path` in the selected file under [`diffusion_policy/config/task/`](diffusion_policy/config/task/) so it points to the converted Zarr dataset. Then choose the workspace that matches the observation setup:

```bash
# Eye-on-base camera only (default task: FPSA_PickUp)
python train.py --config-name=FPSA_AgentOnly_workspace

# Eye-on-base and wrist cameras (select a task explicitly)
python train.py --config-name=FPSA_FishEye_workspace task=FPSA_Assembly
python train.py --config-name=FPSA_FishEye_workspace task=FPSA_Wrench
python train.py --config-name=FPSA_FishEye_workspace task=FPSA_Gear
python train.py --config-name=FPSA_FishEye_workspace task=FPSA_GearHorizon
```

Training outputs and checkpoints are written under `data/outputs/`. The provided workspaces use Weights & Biases online logging; append `logging.mode=offline` if an online account is unavailable. Batch size, rollout environment count, and dataloader workers are tuned for the tested 16 GB system and may need to be reduced on smaller machines.

Training includes online simulation validation through the configured environment runner, using held-out seeds that are separate from training-data generation. The Gym-compatible task environments are in [`sim_world/Env_*.py`](sim_world/), and their training-loop runners are in [`diffusion_policy/env_runner/FPSA_*_runner.py`](diffusion_policy/env_runner/).

### 6. Real-world deployment

Real-robot deployment uses [Polymetis](https://github.com/facebookresearch/polymetis). Configure robot and camera addresses in [`franka_standalone/config.py`](franka_standalone/config.py) and follow the two-machine setup in [`franka_standalone/README.md`](franka_standalone/README.md) before running a deployment script.

```bash
python franka_deploy_wristCam.py \
  -c /path/to/latest.ckpt \
  -o ./data/real_deploy \
  --camera_setup both
```

Use `python franka_deploy_wristCam.py --help` for all runtime options and safety controls. Deployment is hardware-specific: recalibrate camera intrinsics/extrinsics, verify the workspace transform, and validate motions at low speed before operating a physical robot.

## Reproducing the paper setup

- All policies in the paper are trained exclusively on 3,000 synthetic episodes per task.
- Policy observations are 224 × 224 RGB images plus end-effector position and quaternion orientation.
- Simulation comparisons use 50 held-out environments generated from seeds excluded from training-data generation.
- Pick-up uses the eye-on-base camera; the contact-rich tasks additionally use the wrist fisheye camera.

Exact asset paths and randomization settings are defined in the checked-in YAML files rather than duplicated in this README.

## Tests

Run the CPU-compatible dataset, policy, workspace, and environment-runner regression tests with:

```bash
python tests/test_fpsa_memory.py
```

The PyBullet EGL plugin has its own texture-replacement and Panda URDF smoke tests; they run automatically during `build_plugin.sh` and can also be invoked from [`pybullet-egl-patch`](pybullet-egl-patch/README.md#tests).

## Citation

If this repository is useful in your research, please cite:

```bibtex
@article{xiang2026function,
  title   = {Function-Preserving Data Generation for Zero-Shot Real-to-Sim-to-Real Manipulation},
  author  = {Xiang, Tianyi and Xie, Xupeng and Cao, Jiahang and Luo, Andrew F. and Li, Haoang and Ma, Jun},
  journal = {arXiv preprint arXiv:2609.18293},
  year    = {2026}
}
```

