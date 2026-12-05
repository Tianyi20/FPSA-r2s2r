# Geometry Dataset Sampling

使用唯一的 Adaptive Sampling 流程生成物理验证通过的数据集：

```text
compressed archive + FPSA manifests
→ 频次加权 Geometry 抽样 + 顺序循环 composite
→ 按 SceneGraph 顺序执行 Pose Transfer / Bootstrap / DGE
→ full-scene final validation
→ 增量质量优先去重 → 检查 Dataset 数量
```

## 运行与输入选择

```bash
python -m sim_newton_world.run_geometry_dataset \
  --target-num-scenes 1000 --no-visualization \
  --output outputs/geometry_dataset/production
```

```yaml
sampling:
  target_num_scenes: 1000
  test_mode: false
  composite_ids: null
  sample_ids: {}
```

生产模式忽略 ID 筛选，使用 compressed archive 中全部有效 composite 和 manifests 中全部有效 samples。每轮完整验证并去重后检查数量：达到 target 或组合耗尽时停止，保留最后一批全部结果，允许超过 target。

测试模式忽略 target，应用 YAML 筛选，运行到输入组合耗尽。例如：

```yaml
sampling:
  test_mode: true
  composite_ids: [192, 2510]
  sample_ids:
    mug_tree: [1, 2]
    manipulated_cup: [5, 10]
```

未指定或为 null 的维度使用全部有效输入，允许所有筛选为空；显式空 ID 列表及未知 ID 报错。对象名称完全来自 SceneGraph 和 manifests。

```bash
python -m sim_newton_world.run_geometry_dataset \
  --config path/to/test.yaml --test-mode --composite-ids 192 \
  --smoke --no-visualization --output outputs/geometry_dataset/smoke
```

`--test-mode` / `--no-test-mode`、`--target-num-scenes` 和 `--composite-ids` 覆盖 YAML；对象 sample IDs 只在 YAML 设置。`--smoke` 缩小计算预算及仿真时长，不修改输入选择或停止条件，不能代替生产质量验证。使用已安装 Newton/Warp 等依赖的 Python 环境。

## 采样与阶段缓存

每个对象的 Geometry 按 `1 / (1 + count)` 加权随机抽取，count 来自当前去重后的 Dataset。Composite 按 archive 中的有效记录顺序循环；测试指定 composite IDs 时按指定顺序循环。随机种子由 `dataset_generation.seed` 控制。

`attempted_combinations` 记录 source composite 和全部可变对象的 Geometry identity，成功及失败组合均不重复执行。每轮最多做 `10 × batch_size` 次随机提议，未填满时使用保留游标的惰性组合遍历补齐，保证接近耗尽时也能结束。

控制器直接循环 SceneGraph stages，支持单阶段、多阶段、每阶段多个对象及没有可变 Geometry 的阶段。没有 manifest 的对象使用 identity Geometry。`stage_cache` 记录成功分支或失败标记，按 source、stage、父分支和该阶段实际使用的 Geometry 配置复用；失败前缀直接跳过后续阶段。缓存仅在本次运行使用，不支持 checkpoint/resume。

阶段仍复用共享 `PoseTransferEngine`、Bootstrap、DGE 和物理评价。中间阶段保留现有最佳分支；末阶段候选必须重新通过完整场景验证。settled poses 只作为 DGE seed，继承分数不代替最终验证。

## 批处理与质量参数

```yaml
dataset_generation:
  batch:
    max_geometries_per_normal_epoch: 20
    max_geometries_per_joint_epoch: 10
    max_normal_worlds: 5120
    max_joint_worlds: 2560
    final_max_worlds: 2560
```

`len(stage.unit) == 1` 使用 normal 配置，多对象 Joint Stage 使用 joint 配置。外层完整组合 batch 上限取当前计划各阶段 Geometry 上限的最大值，各阶段再按自己的上限分批：例如一轮 20 个组合在单物体阶段最多一起执行，在 Joint Stage 拆成最多 10 个的批次。world 上限控制真实物理 rollout 的分块，不丢弃候选。

- `optimizer.hypothesis_count`：共享 generation 预算；`optimizer.gpu_batch_size` 控制生成/碰撞/优化容量。
- `dge`：沿用 positive seed pool、扰动、top-k 和早停。空正池失败，不回退随机位姿搜索。
- `quality_threshold`：最终 objective 严格大于阈值，默认 0.9，同时满足 required / forbidden contacts 条件。
- `coverage`：仅保留现有去重距离参数 `dedup_distance_threshold`、`translation_scale`、`rotation_scale_deg`，默认 0.05、0.02 m、15°；不执行独立覆盖阶段。
- visualization 由配置或 `--no-visualization` 控制；`debug_profiling: true` 额外输出 batch/epoch/GPU 诊断。
- `visualization.every_dge_round` 同时控制 Bootstrap（DGE iteration 0）和后续 DGE 轮次，视频和 JSON 统一保存在各 Stage 的 `dge` 目录。最终验证视频由 `final_validation` 独立控制，不再使用 `rollouts` 总开关。只录最终验证视频时设置 `final_validation: true`、`every_dge_round: false`。
- `visualization.transferred_anchors` 独立控制源/FPSA anchor、patch、法线对照图和 JSON，复用独立 Pose Transfer 的绘图函数；位于各 Stage 的 `anchors` 目录，具体路径见可视化 manifest。`hypotheses: false` 不会关闭 anchor 图，命中阶段缓存时不重复绘制。

每批将已有 Dataset 与新通过场景合并，按完整 Geometry identity 分组，沿用质量降序、稳定 ID 破同分和相对位姿距离去重。不同 Geometry identity 不相互去重；同 Geometry 可跨 composite 合并，保留累积 `merged_source_ids`。

## 产物

结束后写出 `scenes.jsonl`、`failures.jsonl`、`geometry_manifest.json`、`run_config.json`、`coverage_report.json` 和 `metrics.json`。

报告记录 test mode、有效 target（测试模式为 null）、实际数量、已尝试/总组合数、缓存命中及各对象 Geometry 在最终 Dataset 中的次数。`status` 为 `target_reached` 或 `combinations_exhausted`。组合计数包含 source composite 维度，失败组合计入已尝试数量。

scene 保留 source composite、FPSA sample IDs、Geometry identity、poses、objective、physics validation、父 hypothesis ID、generation method、DGE round 和合并来源。文件名 `coverage_report.json` 保持兼容，不再包含对象角色特定的覆盖状态。
