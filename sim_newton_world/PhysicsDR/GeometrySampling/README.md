# Geometry Dataset Sampling

使用唯一的 Adaptive Sampling 流程生成物理验证通过的数据集：

```text
compressed archive + FPSA manifests
→ 频次加权 Geometry 抽样 + 顺序循环 composite
→ 按 SceneGraph 顺序执行 Pose Transfer / Bootstrap / DGE
→ full-scene final validation
→ 按完整几何组合增量 FPS 压缩 → 检查 Dataset 数量
```

## 运行与输入选择

从仓库根目录、已安装 Newton/Warp 等依赖的 Python 环境运行。默认配置为
[`Config_GeometryDataset.yaml`](../configs/worldSampler/ExtractCupOnRack/Config_GeometryDataset.yaml)，通过
`pose_transfer_config` 合并 [`Config_PoseTransferShared.yaml`](../configs/worldSampler/ExtractCupOnRack/Config_PoseTransferShared.yaml)。
`initial_archive` 必须指向 `compressed_initial_archive.json`；先完成
[Initial Archive](../README.md) 的验证和压缩。还需准备 `physics_config`
引用的重建资产、SceneGraph 及 `geometry.manifests` 中的 FPSA 文件。

```bash
python -m sim_newton_world.run_geometry_dataset \
  --target-num-scenes 1000 --no-visualization \
  --output outputs/geometry_dataset/production
```

下面是当前仓库 YAML 的生产采样参数，不是字段省略时的代码缺省值：

```yaml
sampling:
  target_num_scenes: 1000
  batch_size: 100  # 每轮完整组合数；独立于 Stage 内的求解小批上限
  uniform_sampling_ratio: 0.9  # 90% 均匀 + 10% 逆频次，范围 [0, 1]
  test_mode: false
```

当前 YAML 还保存了测试用 `composite_ids: [192, 2510]`、`sample_ids.mug_tree: [8, 9]` 和 `sample_ids.manipulated_cup: [5, 10]`；只有启用测试模式才应用，ID 必须存在于实际输入。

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

未指定或为 null 的维度使用全部有效输入，`sample_ids: {}` 表示不筛选；显式空 ID 列表及未知 ID 报错。对象名称完全来自 SceneGraph 和 manifests。

```bash
python -m sim_newton_world.run_geometry_dataset \
  --config sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_GeometryDataset.yaml \
  --test-mode --composite-ids 192 \
  --smoke --no-visualization --output outputs/geometry_dataset/smoke
```

`--test-mode` / `--no-test-mode`、`--target-num-scenes` 和 `--composite-ids` 覆盖 YAML；对象 sample IDs 只在 YAML 设置。`--smoke` 缩小计算预算及仿真时长，不修改输入选择或停止条件，不能代替生产质量验证。使用已安装 Newton/Warp 等依赖的 Python 环境。

## 采样与阶段缓存

每个对象独立抽样：`weight = 1 / (1 + count)`，`weighted_prob = weight / sum(weight)`，`prob = uniform_sampling_ratio / K + (1 - uniform_sampling_ratio) * weighted_prob`。count 来自当前去重后的 Dataset，K 为该对象的有效 Geometry 数量。当前 YAML 为 90% 均匀 + 10% 逆频次；省略字段时才使用代码缺省的 80% / 20%。比率 0 为纯逆频次，1 为纯均匀。Composite 按 archive 中的有效记录顺序循环；测试指定 composite IDs 时按指定顺序循环。随机种子由 `dataset_generation.seed` 控制。

每批日志输出每个对象的采样总次数、不同 ID 数及各 ID 次数；批末输出 `new_qualified`（本批最终验证合格数）、`new_retained`（本批产出经 FPS 保留数）和 `dataset`（累计保留数）。

`sampling.batch_size`（当前 YAML 为 100，代码缺省为 500）限制每轮抽取的完整组合数；每轮完成最终验证、FPS 压缩、诊断输出和静态渲染输入保存后检查目标。Blender 渲染在全部采样结束后执行。Stage 内的 support / complex 小批上限只控制求解分块，不改变外层采样数量。`--smoke` 将外层采样上限也缩小为 2。

`attempted_combinations` 记录 source composite 和全部可变对象的 Geometry identity，成功及失败组合均不重复执行。每轮最多做 `10 × sampling.batch_size` 次随机提议，未填满时使用保留游标的惰性组合遍历补齐，保证接近耗尽时也能结束。

控制器直接循环 SceneGraph stages，支持单阶段、多阶段、每阶段多个对象及没有可变 Geometry 的阶段。没有 manifest 的对象使用 identity Geometry。`stage_cache` 记录成功分支或失败标记，按 source、stage、父分支和该阶段实际使用的 Geometry 配置复用；失败前缀直接跳过后续阶段。缓存仅在本次运行使用，不支持 checkpoint/resume。

阶段仍复用共享 `PoseTransferEngine`、Bootstrap、DGE 和物理评价。中间阶段保留现有最佳分支；末阶段候选必须重新通过完整场景验证。settled poses 只作为 DGE seed，继承分数不代替最终验证。

## 批处理与质量参数

当前 YAML 的批处理参数：

```yaml
dataset_generation:
  batch:
    max_geometries_per_support_epoch: 500
    max_geometries_per_complex_epoch: 20
    stage_max_worlds: 2560
    final_max_worlds: 1024
```

按实际求解复杂度分批：可走平面支撑 shortcut 的请求每批最多 500 个，成功时每个请求只生成 1 个 hypothesis；当前 YAML 的复杂接触上限为 20 个请求，单物体复杂接触及 shortcut 碰撞失败后的回退也使用该上限。共享 YAML 的 `optimizer.hypothesis_count` 为 128，20 个复杂请求的总初始预算为 2560 个假设，实际生成、过滤和去重后可能更少。`optimizer.gpu_batch_size` 为 256，控制内部 GPU 容量；复杂根阶段同样使用复杂接触预算。

外层完整组合 batch 只由 `sampling.batch_size` 决定，与 support / complex 两个生成上限独立。省略 batch 字段时，代码缺省 complex 上限为 10、final 上限为 2560；它们不是当前 YAML 的运行值。`stage_max_worlds` 独立限制 Bootstrap/DGE 物理 rollout 的环境数，`final_max_worlds` 限制最终验证，不丢弃候选。

- `optimizer.hypothesis_count`：共享 generation 预算；`optimizer.gpu_batch_size` 控制生成/碰撞/优化容量。
- `dge`：Bootstrap 仅用正质量 rollout 的有效结束位姿初始化 seed pool；每轮用最新有效结束位姿替换，整轮无有效反馈时保留上一轮种子。历史最佳结果独立保存。Gaussian 扰动由 `translation_sigma`（默认 0.0005 m）和 `rotation_sigma_deg`（默认 0.45°）控制，无累计位姿边界、拒绝采样或裁剪。保留 top-k 和早停；空初始正池失败，不回退随机位姿搜索。
- `quality_threshold`：最终 objective 严格大于阈值，默认 0.9，同时满足 required / forbidden contacts 条件。
- `coverage`：每个完整 Geometry identity 组合独立执行 FPS，当前 YAML 的 `max_scenes_per_geometry` 为 8、`dedup_distance_threshold` 为 1.5；省略字段时的代码缺省值才是 5、0.5。后者是覆盖半径停止阈值，距离归一化尺度 `translation_scale`、`rotation_scale_deg` 默认为 0.02 m、15°；不执行独立覆盖阶段。
- visualization 由配置或 `--no-visualization` 控制；`debug_profiling: true` 额外输出 batch/epoch/GPU 诊断。
- `visualization.every_dge_round` 同时控制 Bootstrap（DGE iteration 0）和后续 DGE 轮次，视频和 JSON 统一保存在各 Stage 的 `dge` 目录。最终验证视频由 `final_validation` 独立控制，不再使用 `rollouts` 总开关。只录最终验证视频时设置 `final_validation: true`、`every_dge_round: false`。
- `visualization.transferred_anchors` 独立控制源/FPSA anchor、patch、法线对照图和 JSON，复用独立 Pose Transfer 的绘图函数；位于各 Stage 的 `anchors` 目录，具体路径见可视化 manifest。`hypotheses: false` 不会关闭 anchor 图，命中阶段缓存时不重复绘制。
- `visualization.hypotheses` 输出通过生成门槛的候选图；某个组合全部失败时，在 `optimizer_rejected` 中显示穿透最小的候选（最多 `hypothesis_top_k` 个），仅用于调试，不进入 Bootstrap。控制台和 `failures.jsonl` 记录原始数量及各门槛的拒绝数量，拒绝数量可能重叠。

最终 Dataset 的静态检查使用独立的顶层 `scene_visualization`。当前 Geometry Dataset YAML 启用了 `visualize_configurations` 和 `visualize_sampling`，但关闭了 `dataset_generation.visualization.enabled`（候选图/rollout 诊断）。因此直接使用该 YAML 会在采样结束后调用 Blender；无需渲染时使用 `--no-visualization`，或分别关闭对应开关。只有省略配置时静态渲染的代码缺省才是关闭。开启后每批去重完成只保存本批新产出且经 FPS 保留的 scenes 到 `scene_visualization/batch_XXXX/render_input.json`。CLI 等全部采样和 Dataset Export 完成、物理采样子进程完全退出后，再统一启动 Blender 渲染，输出目录不变；各批 Gallery 相互独立，不重复渲染前批保留场景。独立入口可直接读取已有导出并渲染完整 Dataset，无需重新采样；参见 [独立入口、配置和 Gallery 说明](../../scene_visualization/README.md)。

每批将已有 Dataset 与新通过场景合并，按完整 Geometry identity 分组，直接复用 `PhysicsDR/archive_compression.py` 中 Initial Archive 使用的 FPS 和 Relative SE(3) Distance。先选质量最高的场景，随后选离已选集合最远的场景；等距按质量和稳定场景排序破同分。同 source 的不同场景可独立参加选择，不同 Geometry identity 不相互压缩。所有输入的累积 `merged_source_ids` 及自身来源合并到最近代表。

每组达到数量上限，或所有候选到最近代表的最大距离（Coverage Radius）不超过阈值时停止。上限不是配额，允许少于配置上限；达到上限时也允许半径超过阈值。候选池仅包含上批保留场景和本批新合格场景，不保留全部历史位姿。因此压缩结果和实际覆盖半径针对当前增量候选池，不保证与全部历史一次性 FPS 相同。达到每组上限可能使 Dataset target 不可达，此时仍在组合耗尽时停止。

## 产物

结束后写出 `scenes.jsonl`、`failures.jsonl`、`geometry_manifest.json`、`visual_assets.json`、`run_config.json`、`coverage_report.json` 和 `metrics.json`。

`coverage_report.json` 的 `geometry_compression` 记录 `algorithm: fps`、`candidate_scope: previous_survivors_plus_new` 和各组 `geometry_keys`、`input_count`、`selected_count`、`coverage_radius`、`termination_reason`。统计对应最近一次压缩输入，不表示历史累计覆盖半径。

报告记录 test mode、有效 target（测试模式为 null）、实际数量、已尝试/总组合数、缓存命中及各对象 Geometry 在最终 Dataset 中的次数。`status` 为 `target_reached` 或 `combinations_exhausted`。组合计数包含 source composite 维度，失败组合计入已尝试数量。

scene 保留 source composite、FPSA sample IDs、Geometry identity、poses、objective、physics validation、父 hypothesis ID、generation method、DGE round 和合并来源。文件名 `coverage_report.json` 保持兼容，不再包含对象角色特定的覆盖状态。
