# PhysicsDR 重构与跨 geometry 采样报告

## 实现范围

按最新简化要求实现科研采样流程。单独 PoseTransfer 不插入 DGE；dataset 使用 parent transfer → bootstrap → DGE → child joint transfer → bootstrap → DGE → full-scene final validation。共享最新版 Warp optimizer，保留 hierarchical transfer、12 DoF child joint optimization、contact modes、gates 和碰撞判定公式。

已删除 Dataset checkpoint/resume、版本检查、RNG 恢复、磁盘 contact cache、资产内容指纹检查、动态显存预测/扩容/任务恢复，以及对应测试。运行结束才进行全局质量优先去重和 dataset 导出。没有固定 output 数量，没有候选循环填充。

**数值验收限制：功能和映射测试通过，但不能声称所有 rollout 数值满足严格 `rtol=1e-5, atol=1e-6`。未修改的原版重复运行也超出该容差。下面分别报告候选/gates 一致性、物理结果波动与性能，没有放宽容差。**

## 实际目录

```text
sim_newton_world/
├── run_contact_pose_transfer.py
├── run_geometry_dataset.py
├── run_initial_archive.py
└── PhysicsDR/
    ├── archive_compression.py
    ├── configs/
    │   ├── Config_InitialArchive.yaml
    │   ├── Config_PoseTransferShared.yaml
    │   ├── Config_ContactPoseTransfer.yaml
    │   ├── Config_GeometryDataset.yaml
    │   └── Config_PostTransferSweep.yaml
    ├── PoseTransfer/
    │   ├── __init__.py, README.md
    │   ├── engine.py, config.py, contact_cache.py, pipeline.py
    │   ├── contacts.py, contact_trace.py, fpsa_geometry.py
    │   ├── optimizer.py, joint_optimizer.py
    │   ├── gpu_matching.py, gpu_optimizer.py, batch_collision.py
    │   └── profiling.py, visualization.py
    ├── GeometrySampling/
    │   ├── __init__.py, README.md
    │   ├── catalog.py, config.py, models.py
    │   ├── scheduler.py, feedback.py, selection.py
    │   └── pipeline.py, visualization.py
    ├── batch_scheduler.py
    ├── simulation.py, core.py, QD_Sampling.py
    ├── PhysicsFeedbackEmitter.py, PhysicsFeedbackManager.py
    ├── HypothesisReplayVisualizer.py, archive_heatmaps.py, quality_landscape.py
    └── tests/
        ├── 原有 PhysicsDR / Initial Archive / compression 测试
        ├── test_geometry_pipeline.py
        └── benchmark_geometry_pipeline.py
```

### 迁移、保留和删除清单

| 文件/模块 | 处理 |
|---|---|
| 外层 `PoseTransfer/*` | 全部迁入 `PhysicsDR/PoseTransfer/`，旧目录移除 |
| 外层 `GeometrySampling/*` | 迁入 `PhysicsDR/GeometrySampling/`，旧目录移除 |
| `GeometrySampling/contact_cache.py` | 移入 PoseTransfer，改为运行内缓存，共用 source clustering/anchors |
| 原有四个 PhysicsDR YAML | 移入 `configs/`，增加共享 contacts/optimizer YAML |
| `optimizer.py` | 删除 CPU optimizer、SciPy least-squares、旧 CPU seed/refinement 路径及无调用 helper；保留 targets、patch、proxy、gate、diagnostics 和 Warp 入口 |
| `joint_optimizer.py` | 保留 joint candidate、共享测量、GPU admission/入口；删除独立 CPU optimizer |
| `GeometrySampling/pipeline.py` | 删除独立 optimizer orchestration、checkpoint/resume、增量导出；直接调用 Engine，DGE 在本文件中执行 |
| 临时 `GeometrySampling/refinement.py` | 已合并回 pipeline，删除单用途 mixin/file |
| `scheduler.py` | 保留 FPS、coverage、尝试 tiers、阶段分组；移除恢复与重复 pose 距离公式 |
| `feedback.py` | 保留旧 positive seed pool、seed replay、扰动与 top-k 早停机制 |
| `selection.py` | 调用 archive compression 的相对 pose metric，按完整 identity 全局质量优先去重 |
| `batch_scheduler.py` | 固定容量的薄 rollout adapter，round-robin 混合 geometry、恢复输入顺序和基础统计；没有预测/扩容/重试框架 |
| visualization | 保留可选诊断，默认关闭 dataset visualization；仅保存有界样本，不恢复旧 manifest |
| tests | 删除 CPU optimizer 路径、序列化恢复及 checkpoint 测试；少量独立 NumPy 数值参考仅保留在测试中 |
| `core.py`、`simulation.py`、QD/Initial Archive feedback、`archive_compression.py` | 算法文件保持原样；复用现有 Newton topology cache 和 relative-pose metric |
| outer CLI / README / test imports | 更新为新路径；移除 CPU backend CLI 和 dataset `--resume` |

## 接口与配置

详见 [PoseTransfer README](PoseTransfer/README.md) 和 [GeometrySampling README](GeometrySampling/README.md)。

`PoseTransferEngine` 提供 `prepare_sources`、`load_geometries`、`stage_request`、`generate_stage`、`generate`、`validate`、`close`/context manager。`run_experiment()` 只适配配置、产物与可视化。Dataset 不再调用独立 optimizer。

共享 YAML → 实验显式 contacts/optimizer 覆盖 → CLI；仅一级 YAML 引用，引用相对当前 YAML，数据路径相对 repository。两个入口均保存完整 resolved config。`Config_PostTransferSweep.yaml` 只保留与共享值不同的实验覆盖。

默认 generation capacity 128；parent/child/final rollout capacity 各 128；阶段汇集最多 8 组 geometry。generation 预算与 simulation capacity 分开，一个 pairing 可跨多个 rollout batches。OOM 明确报错，不恢复任务。

DGE 默认每 context 每轮 32 个 proposals、1–5 轮；pool size 只限制后续提案种子。settled poses 只用于提案，不继承为最终结果。所有有正样本池的已提交 contexts 都完成 DGE，删除原先会丢弃 positive contexts 的第二层 refinement 截断。最终候选均从自己的初始 pose 做完整场景验证。

严格 `objective > 0.9` 后，按完整 geometry identity 分组，按 quality 降序/稳定 candidate ID 去重。相对 SE(3) 阈值默认 0.05，平移尺度 0.02 m，旋转尺度 15°；跨 source 合并记录 `merged_source_ids`，不同 sample identity 不相互合并。

lineage 仅包括 source composite、geometry identity、parent hypothesis ID、generation method、DGE round 和当前 hypothesis ID。generation ID 使用原始 optimizer candidate ID，不使用过滤后排名。

## GPU 批处理证据

测试环境：RTX 5080，16303 MiB，driver 580.178.04；`newton18_ab`，Newton 1.8.0、Warp 1.17.0、PyTorch 2.8.0+cu128、MuJoCo Warp 3.17.0。

- descriptor matching 按兼容 descriptor dimensions 合批，rigid fitting 拼接兼容 contact counts，保持原评分/拟合公式。
- generation collision 和局部 refinement 在请求阶段边界汇集，每行使用自己的 geometry。
- simulation 按阶段的固定 simulated/kinematic/objective/contact/duration 约束执行；不同 mesh、不同 CoACD part 数量可以混合。没有假定任意 body/joint 布局都兼容。
- Newton 原有 topology cache、input/slot permutation 和动态状态重置继续复用。
- 测试覆盖不同 collision-part 数量、world 乱序、cache reuse、mixed collision、mixed refinement 与单独执行的对照。小型 correctness fixture 使用原定 `rtol=1e-5, atol=1e-6`。
- DGE 测试验证 active worlds 从 8 变为 4，已早停 context 不再占 slot。固定容量 adapter 测试验证 7 个真实输入分成 3/3/1 后正确恢复原顺序。
- 运行内 cache 测试覆盖增添 source 不使已有 source 失效，以及 source pose、contact 参数、geometry 改变时失效。

heterogeneous batches 按实际行数构建，末批不伪造候选；目标/contact 数组 padding 使用有效权重 masks，homogeneous collision adapter 只返回真实行。DGE seed replay 是真实 proposal，有独立 ID。

## 回归结果

指定 standalone 命令已执行成功，生成报告、contact 图、hypothesis 图与 rollout，visualization errors 为空：

```bash
conda run -n newton18_ab python -m sim_newton_world.run_contact_pose_transfer \
  --config sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_ContactPoseTransfer.yaml \
  --composite-id 1477 --mug-tree-sample 2 --cup-sample 10 \
  --output outputs/pose_transfer_debug/seed_1477_tree_2_cup_10
```

新采样 source contacts 的原版基线：224 个候选、13 个 standalone validation 通过、best 0.90793295。指定命令最终运行结果为 225 / 15 / 0.95205904。因为重新执行 native source rollout，二者不是固定输入的逐候选比较。

为区分 source sampling 与算法改动，另外使用原版 `source_contact_diagnostic.json` 冻结 contact trace：

| 对照 | raw hypotheses | gates 后候选 | standalone 通过 | best objective |
|---|---:|---:|---:|---:|
| 原版 | 256 | 224 | 13 | 0.90794204 |
| 原版重复运行 | 256 | 224 | 13 | 0.90794102 |
| 简化后的新版（首次冻结输入测试） | 256 | 224 | 13 | 0.90793808 |
| 最终版本再次运行 | 256 | 224 | 13 | 0.90794061 |

首次冻结输入对照中，新版全部 candidate poses 满足约定容差。最终版本再次运行时，raw candidate 232 超出 pose 容差；该候选在两边都未通过 contact gate，原版自身重复运行也在该候选上超差。最终版本通过 gates 的候选 poses 均满足容差，contact gates 无翻转，最终通过的 candidate ID 集合相同。rollout quality 的最大绝对差为原版重复 `8.8434e-4`、新版 `8.8474e-4`；分别有 157/156 个 quality 超出原定相对/绝对容差；最终版本再次运行的最大差为 `8.9195e-4`，155 个超差。**因此严格逐数值 rollout 等价未通过，不能写成“所有回归数值一致”。**

生产配置完整回归：共享 256 hypotheses，32 DGE proposals，1–5 轮，1 秒 bootstrap，10 秒 final validation，固定 128 worlds，关闭可视化，显式遍历小集合。

| 指标 | source 192 × 4 combinations | sources 192/2510 × 4 combinations |
|---|---:|---:|
| total wall time (s) | 92.432 | 120.192 |
| final validation hypotheses | 994 | 1265 |
| quality > 0.9 / dedup 前 | 135 | 163 |
| outputs / dedup 后 | 105 | 128 |
| hypotheses/s | 10.754 | 10.525 |
| outputs/s | 1.136 | 1.065 |
| quality > 0.9 通过率 | 13.58% | 12.89% |
| GPU memory 观测峰值 | 3.26 GiB | 4.10 GiB |
| source 成功覆盖 | 1/1 | 2/2 |
| tree/cup 样本成功覆盖 | 2/2、2/2 | 2/2、2/2 |
| geometry combination 成功覆盖 | 4/4 | 4/4 |
| generation / simulation 最大 geometry 数 | 4 / 4 | 4 / 4 |
| padding candidates | 0 | 0 |

| Stage runtime (s) | 单 source | 多 source |
|---|---:|---:|
| source_preparation | 4.786 | 5.870 |
| geometry_loading | 0.607 | 0.612 |
| hypothesis_generation | 12.056 | 20.508 |
| bootstrap | 12.176 | 14.443 |
| dge | 2.716 | 3.880 |
| final_validation | 58.389 | 72.996 |
| deduplication | 0.110 | 0.166 |
| export | 0.013 | 0.016 |

bootstrap / DGE / final-validation 正 objective 比例分别为单 source 95.61% / 97.92% / 99.50%，多 source 85.50% / 97.40% / 97.79%。这里的正 objective 比例与严格 >0.9 的最终质量通过率不同。实际 slot utilization 两次均为 100%；分别运行 2097 和 2842 个真实 simulation slots。

产物位于 [`final_single`](../../outputs/geometry_dataset/final_single) 与 [`final_multi`](../../outputs/geometry_dataset/final_multi)。已额外检查所有 scene ID 唯一、objective 有限且严格 >0.9、required contacts 均满足、无 forbidden contact。

最终测试命令：

```bash
conda run -n newton18_ab python -m unittest discover -s sim_newton_world/PhysicsDR/tests
```

**158 项测试通过（18.940 s）**，包括 Initial Archive、compression、异构缓存/映射、GPU joint refinement、DGE、adaptive positive-context admission、质量/多样性、cache 复用。静态未定义变量/未使用 imports 检查以及 `git diff --check` 通过。


adaptive 缩小预算集成测试使用 sources `[192,2510]`、trees `[1,2]`、cups `[5,10]`、32 hypotheses、8 DGE proposals、最多 2 轮、1 秒 final validation。修复截断后输出 61 个解，两个 source、所有 object samples 和全部四个 geometry combinations 均成功覆盖。全局 pairing budget 为 1 时，完成 1 个 parent pairing，输出 0 解并明确 `budget_exhausted`；没有 checkpoint 文件。

运行结束产物：`scenes.jsonl`、`failures.jsonl`、`geometry_manifest.json`、`run_config.json`、`coverage_report.json`、`metrics.json`。debug profiling 可额外记录 batch/epoch/GPU profile；没有完整 generation/DGE 历史持久化。

## 性能对照

可复现脚本：[tests/benchmark_geometry_pipeline.py](tests/benchmark_geometry_pipeline.py)。

```bash
conda run -n newton18_ab python -m sim_newton_world.PhysicsDR.tests.benchmark_geometry_pipeline
```

两路径使用同一个长期 Engine、同一份 prepared source contacts 和 parent pool：source 192，trees `[1,2]`，cups `[5,10]`，32 hypotheses/combination，DGE 8 proposals、1–2 轮，bootstrap/final 均 1 秒，关闭可视化。对照范围是 child generation → bootstrap → DGE → final validation → global selection，不含共享 source/parent preparation。每路径先清空运行内 GPU/topology caches 做一次冷 cache 测量，再做三次预热测量。

这里的“冷 cache”不是首次安装环境的 CUDA 编译冷启动；完整生产预算新进程耗时另见 dataset 表。不能把这个缩小预算的加速比直接推断为完整生产预算的加速比。

| 指标 | 逐 geometry | 混合 geometry |
|---|---:|---:|
| 冷 cache wall time | 36.886 s | 13.736 s |
| 三次预热 wall time 中位数 | 33.823 s | 12.138 s |
| generation 中位数 | 16.154 s | 4.430 s |
| bootstrap 中位数 | 6.037 s | 2.230 s |
| DGE 中位数 | 5.397 s | 1.657 s |
| final validation 中位数 | 5.910 s | 3.745 s |
| 最终验证 hypotheses/s 中位数 | 4.317 | 12.029 |
| outputs/s 中位数 | 1.360 | 3.707 |
| 单批最多 geometry 数（generation / simulation） | 1 / 1 | 4 / 4 |
| 有效 / 实际分配 simulation slots | 303 / 303 | 303 / 303 |
| padding candidates | 0 | 0 |
| 阶段边界观察到的整设备占用峰值中位数 | 4.14 GiB | 4.06 GiB |
| 最终验证候选数 | 146 | 146 |
| 质量过滤后候选 | 53–54 | 53 |
| dedup 后 outputs | 45–46 | 45 |

此配置的预热 wall-time 加速约 **2.79×**，outputs/s 约 **2.73×**。各 phase 单独取中位数，不应相加代替 total 中位数。

100% utilization 是有效 slots / 实际构建 slots，并非 GPU SM utilization 或配置上限填充率。GPU memory 是包含 Newton/Warp 的整设备已用显存阶段边界观测，不是精确瞬时峰值。

### 性能与数值差异的界限

重复串行运行自身也产生 45–46 个 outputs；混合批为 45。另一轮逐候选诊断两路径均输出 46，但 bootstrap 后进入 final validation 的候选为 147/148。原生接触与浮点优化影响候选排序和 DGE seed selection，因此不承诺不同 batch layouts 下逐 pose/DGE proposal 完全一致。

按 geometry 和 pose 对齐 generation 候选后，该诊断没有发现 `>0.9` 的质量边界翻转；但若干 pose 仍超出严格浮点容差。已将 generation ID 从过滤后排名改为原始 optimizer ID，避免排序变化伪装成 identity/state 映射错误。小型 heterogeneous slot、collision、refinement、rollout 正确性测试通过；完整科研样本的严格数值等价仍是上述明确限制。

## 验证产物位置

- [最终单 source dataset](../../outputs/geometry_dataset/final_single/metrics.json)
- [最终多 source dataset](../../outputs/geometry_dataset/final_multi/metrics.json)
- [adaptive coverage](../../outputs/geometry_dataset/adaptive/coverage_report.json)
- [budget exhausted](../../outputs/geometry_dataset/budget_exhausted/coverage_report.json)
- [串行/混合批性能原始结果](../../outputs/geometry_dataset/benchmark/benchmark.json)
- [指定 standalone 报告](../../outputs/pose_transfer_debug/seed_1477_tree_2_cup_10/report.json)
- [最终冻结输入报告](../../outputs/pose_transfer_debug/frozen_final/report.json)
- [测试与集成运行日志](../../outputs/physicsdr_refactor_validation/)
