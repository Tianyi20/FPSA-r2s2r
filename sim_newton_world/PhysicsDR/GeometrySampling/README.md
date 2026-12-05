# Geometry Dataset Sampling

科研采样主流程直接调用共享 `PoseTransferEngine`：

```text
compressed archive + FPSA manifests → source contacts / assets
→ mixed-geometry parent transfer → bootstrap → DGE
→ mixed-geometry child joint transfer → bootstrap → DGE
→ full-scene final validation → objective > 0.9
→ global quality-aware diversity selection → dataset + coverage report
```

Dataset 严格使用 compressed archive。当前文件不含 1477；回归使用 192 和 2510。单独 PoseTransfer 可使用未压缩 archive 中的 1477。

## 运行

```bash
python -m sim_newton_world.run_geometry_dataset \
  --composite-ids 192,2510 --mug-tree-samples 1,2 --cup-samples 5,10 \
  --strategy exhaustive --no-visualization \
  --output outputs/geometry_dataset/regression
```

生产默认 `adaptive`：FPS/尝试 tiers 优先覆盖尚未成功的 object samples，直到样本均成功或尝试预算耗尽。组合覆盖单独统计；不要求穷举，不要求固定输出数量。`sampling.max_pairings` 可设置全局尝试上限。`--strategy exhaustive` 仅用于小集合回归。`--smoke` 只缩小计算预算及仿真时长，不截断样本；请用 ID 参数明确选择小集合，不能代替生产质量验证。

使用当前 `python` 环境运行，需已安装 Newton/Warp 等依赖，不限制 Conda 环境名称。

## 配置

输入数量从 compressed archive 和 geometry manifests 自动识别，没有固定数量要求。`sampling` 统一控制样本选择，CLI 的 ID 参数覆盖对应 YAML 设置：

```yaml
sampling:
  strategy: adaptive
  composite_ids: [192, 2510]  # null 或省略：使用全部有效 seeds
  sample_ids:
    mug_tree: [1, 2]
    manipulated_cup: [5, 10]  # 某对象省略或设为 null：使用该对象全部有效 samples
  max_pairings: null
```

使用全部输入时，设置 `composite_ids: null` 和 `sample_ids: {}`。所选 ID 必须存在于有效输入中；不要求 archive 或 manifest 恰好具有某个总数量。

[`../configs/Config_GeometryDataset.yaml`](../configs/Config_GeometryDataset.yaml) 引用共享 contacts/optimizer，独立管理 manifests、source/sample IDs、策略、DGE、质量、多样性与输出。

- `optimizer.hypothesis_count`：共享 generation 预算；没有第二份 hypotheses-per-pairing 参数。
- `optimizer.gpu_batch_size`：固定 generation/collision/refinement capacity，默认 128。
- `batch.max_geometries_per_epoch`：阶段汇集的 geometry 数，默认 8。
- `batch.stage_1_max_worlds` / `stage_2_max_worlds` / `final_max_worlds`：固定 rollout capacity，默认 128；不限制一个 pairing 的候选总数。
- `dge.proposals_per_round`：每 context 每轮真实提案数，默认 32。沿用旧 positive seed pool、seed replay、扰动、top-k 与早停；默认至少 1、最多 5 轮。空正池失败，不回退随机搜索。
- `quality_threshold`：严格大于 0.9，并满足 required contacts / forbidden contacts 条件。
- `coverage.dedup_distance_threshold`、`translation_scale`、`rotation_scale_deg`：默认 0.05、0.02 m、15°，复用 Initial Archive compression 的非 Plane 相对 SE(3) 边与距离。
- visualization 由配置控制，也可用 `--no-visualization` 关闭；启用时只保存有界的可视化样本。`debug_profiling: true` 额外输出逐 batch/epoch 诊断。

## 批处理与候选管理

不同 FPSA mesh 和 collision-part 数量使用同一 Newton batch；body/joint 布局及物理约束须兼容。每个 slot 保留独立 geometry/state，结果恢复输入顺序。DGE 每轮汇集所有 active contexts，已早停 context 不占用后续有效 slots。固定 capacity 不自动扩容；内存不足时明确报错并提示减小配置。

source contacts、geometry assets、parent hypotheses 和 Newton topology 仅在当前运行复用。parent pool 以 source/tree 分支复用于不同 cup samples。settled poses 只作为 DGE seed；继承分数不会被当成最终验证结果。

保留活跃候选、positive pool、parent pool、所有有资格最终验证的候选及质量通过候选。不保存完整候选历史，不支持 checkpoint/resume 或 RNG 持久化。

运行结束后，按完整 geometry identity 分组，objective 降序、稳定 ID 破同分，使用相对 pose 距离全局去重。高分解优先；同 geometry 可跨 composite 合并，记录 `merged_source_ids`；不同 sample identity 永不相互去重。没有最终数量截断。

## 产物和文件

运行结束一次性写出：`scenes.jsonl`、`failures.jsonl`、`geometry_manifest.json`、完整 `run_config.json`、`coverage_report.json`、`metrics.json`。scene 包含 source composite、FPSA sample IDs、geometry identity、poses、objective、physics validation、parent hypothesis ID、generation method、DGE round、合并 source IDs。

- `catalog.py`：manifest、样本 identity 和 asset loading。
- `scheduler.py`：adaptive coverage/FPS/阶段任务分组。
- `feedback.py`：旧 DGE positive pool 与 emitter。
- `selection.py`：全局质量优先 diversity/dedup。
- `pipeline.py`：stage-wise orchestration、DGE、最终验证与一次性导出。
- `models.py` / `config.py`：运行数据和配置。
- `visualization.py`：可选诊断图与 rollout。

性能报告区分实际分配 slots 与配置上限；末尾 batch 可按实际数量构建，因此 allocated-slot utilization 可为 100%。GPU memory 是阶段边界观察到的整设备占用峰值，包含 Newton/Warp，不是精确的瞬时 allocator 峰值。
