# Contact Pose Transfer

Warp 接触位姿迁移的共享实现，由独立实验和 Geometry Dataset 共同调用。
独立实验不运行 QD 或 DGE；Dataset 的 Bootstrap / DGE 由
[GeometrySampling](../GeometrySampling/README.md) 负责。

```text
source rollout → contact clusters / surface anchors → FPSA topology mapping
→ parent transfer → child joint transfer → full-scene physics validation
```

当前 CupOnRack 场景为 `Plane → mug_tree → [manipulated_cup, static_cup]`。
child joint 同时优化两只杯子的 12 DoF；identity geometry 的 static cup 仍参与优化和完整场景仿真。

接触模式保留原来的完整 anchor 拟合，也对 Mandatory 和 Optional 的全部接触簇统一枚举子集。
每个待求解物体至少保留一个固定 parent 的 anchor 用于生成初始位姿；最终必需接触关系仍由物理验证检查。
形变后不强制同时复现所有旧接触区域；各模式共享 `hypothesis_count` 总预算，
受 `max_contact_modes` 限制。候选仍经过原有接触/碰撞门槛及最终物理验证，
不会通过放宽穿透或质量阈值来接受场景。

- `contacts.py`、`contact_trace.py`：native contact evidence、clustering、surface anchors 与 topology correspondence。
- `optimizer.py`：共享参数、patch sampling、contact targets、collision proxy 与 gates。CPU optimizer 已删除。
- `gpu_matching.py`：Warp descriptor matching、rigid fitting 和 correspondence search；兼容请求合批，保持每个请求原有预算和排序。
- `gpu_optimizer.py`：GPU candidate generation、hierarchical stage barriers、joint optimization。跨 geometry collision 与 refinement 使用各行自己的 geometry。
- `batch_collision.py`：Newton collision session，显式 input/slot mapping；只返回真实候选，不将 padding 计为有效候选。
- `engine.py`：长生命周期 `PoseTransferEngine`，复用 evaluator/GPU engine/source contacts/assets。
- `contact_cache.py`：当前运行内的 source contact 复用，没有磁盘 cache。
- `pipeline.py`：`run_experiment()` 配置、输出和可视化适配层。
- `visualization.py`：contact、hypothesis grid 和 headless rollout。
- `profiling.py`：可选 Python profiling 和两个实验报告的比较。

## 公共接口

`PoseTransferEngine(sampler, config, contacts, *, parent_hypothesis_count=1)` 提供
（`config` 是 `OptimizerConfig` 实例）：

- `prepare_sources(seeds)`：按 source poses、geometry、contact/physics 参数复用 contact preparation。
- `load_geometries(catalog, references)`：运行内 asset cache。
- `stage_request(stage, source, base, loaded)`：为 parent 或 child 阶段构建同一套 contact targets。
- `generate_stage(requests, *, max_complex_requests=None)`：跨 geometry Warp generation/refinement；可限制复杂请求的生成小批，按输入请求顺序返回原始候选。调用方使用 `filter_and_deduplicate_joint()` 过滤后才能进入 Bootstrap。全失败组合的候选可用于调试，不代表有效场景。
- `generate(argument_sets)`：保持单独实验的层级求解顺序。
- `validate(scene_groups, ...)`：完整场景批验证并恢复输入顺序。
- `close()` / context manager：释放运行资源。

兼容分组要求相同对象顺序、moving/fixed 布局、collision pairs 和 optimizer 参数。mesh 与 CoACD part 数量可以不同。source meshes 和 bounded combination 元数据仍在 CPU 处理；匹配、拟合、碰撞查询和优化计算在 CUDA 上执行。

Retargeting 默认仅缓存一个 collision session。物理槽位按几何分配，总容量按候选数向上取
2 的幂并限制在 `gpu_batch_size` 内；相同布局下的输入重排、几何子集和候选数量减少
复用原模型及 CUDA Graph。某种几何的候选超过其槽位数时分多次查询，结果恢复到输入顺序。
空槽的物体分开放在地面上方，不参与有效候选输出；接触/CCD 缓冲溢出时穿透值置为无穷大。
出现新几何、对象/碰撞对布局变化或容量需要增长时重建。该缓存不控制 Bootstrap/DGE 的
rollout batch。`gpu_profile.json` 的 `session_builds` / `session_reuses` 记录构建与复用次数；
generation/refinement batch 的 `capacity` 包含分次执行的槽位，`padding` 记录空槽数量。

## 配置和运行

GPU refinement 仅限制单步平移（每轴 5 mm）和旋转更新（旋转向量每分量 0.1 rad），不限制相对于 seed 的累计位移或旋转。接触约束和碰撞评价保持不变。

从仓库根目录、已安装 Newton/Warp 等依赖的 Python 环境运行。
[`Config_PoseTransferShared.yaml`](../configs/worldSampler/ExtractCupOnRack/Config_PoseTransferShared.yaml)
是两个入口共享的 contacts/optimizer 配置；代码 dataclass 另有省略字段时的缺省值。
实验配置通过 `pose_transfer_config` 引用它；引用相对 YAML 文件解析，数据路径相对
repository。覆盖顺序为共享 YAML → 实验显式字段 → CLI，仅合并 contacts/optimizer
两个 section。Initial Archive 使用独立的通用 YAML loader。

独立实验从 `initial_archive.directory` 下的 `composite_ledger.jsonl` 读取
`composite_id`，在 `require_validated: true` 时还检查 `physics_validation.json`。
这与 Geometry Dataset 读取 `compressed_initial_archive.json` 不同。
FPSA samples 从对应重建对象目录下的 `fpsa_aug_outputs/manifest.jsonl` 加载。
`1477` 是当前配置的 composite ID，不是随机种子或 candidate record ID；
示例中的 composite/sample IDs 均须存在于你自己的输入。

```bash
python -m sim_newton_world.run_contact_pose_transfer \
  --config sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_ContactPoseTransfer.yaml \
  --composite-id 1477 --mug-tree-sample 2 --cup-sample 10 \
  --output outputs/pose_transfer_debug/seed_1477_tree_2_cup_10
```

当前共享 YAML 的 parent 预算为 1、`hypothesis_count` 为 128、
`gpu_batch_size` 为 256；平面支撑 shortcut 成功时只返回一个 parent 候选。
[`Config_ContactPoseTransfer.yaml`](../configs/worldSampler/ExtractCupOnRack/Config_ContactPoseTransfer.yaml)
默认 `run_identity: false`，只测试 sample 1 / 1 的形变组合，最终验证时长为
3 s、通过阈值为 `quality >= 0.8`。`--hypotheses` 覆盖共享候选预算；
`--mug-tree-sample` / `--cup-sample` 仅改写第一组 geometry pair。

**Identity 实验限制：** 当前 CLI 的 `--identity-only` 仅清空 `geometry_pairs`，
不会把 `run_identity` 改为 true。要运行 identity 对照，先在自己的实验 YAML 中
设置 `run_identity: true`，再传 `--identity-only`；直接对默认配置使用此标志不会
运行 identity 实验。`--deformed-only` 会显式关闭 identity，不能与其同时使用。

`--no-visualization` 关闭图片和视频；`--visualization-strict` 让可视化失败终止实验。
`--profile` 额外输出 `optimizer.prof` 和 `cpu_profile.json`。
CUDA 不可用时直接报错，没有 CPU fallback。

## 输出

默认输出目录为 `outputs/contact_pose_transfer/ExtractCupOnRack`：

- `source_contact_diagnostic.json`：源场景 native contacts、接触簇和 anchors。
- `<geometry-pair>/raw_optimizer_candidates.json`：过滤前候选，包含可能不合格的结果。
- `<geometry-pair>/candidates.json`：候选位姿、优化诊断和 physics validation 结果。
- `<geometry-pair>/metrics.json`：该组几何的质量、成功数量和运行时间。
- `report.json`：跨实验汇总和可视化产物/错误记录。

默认可视化输出 contact/anchor 图、候选网格图及 headless rollout 视频；本入口没有
`--paused`、`--static` 等交互 viewer 参数。查看已保存初始 archive 的交互入口见
[PhysicsDR README](../README.md)。
