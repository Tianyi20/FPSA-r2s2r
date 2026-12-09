# Contact Pose Transfer

新版 Warp 求解器的共享实现，单独实验不引入 DGE。目录迁移不改变 native contacts、patch/anchor 构造、contact modes、hierarchical transfer、child joint optimization 和 contact/collision gates。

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
- `batch_collision.py`：Newton collision session，显式 input/slot mapping；只返回真实候选，不将 padding 纳入统计。
- `engine.py`：长生命周期 `PoseTransferEngine`，复用 evaluator/GPU engine/source contacts/assets。
- `contact_cache.py`：当前运行内的 source contact 复用，没有磁盘 cache。
- `pipeline.py`：`run_experiment()` 配置、输出和可视化适配层。
- `visualization.py`：contact、hypothesis grid 和 headless rollout。
- `profiling.py`：可选 Python profiling 和两个实验报告的比较。

## 公共接口

`PoseTransferEngine(sampler, optimizer_config, contacts, parent_hypothesis_count=1)` 提供：

- `prepare_sources(seeds)`：按 source poses、geometry、contact/physics 参数复用 contact preparation。
- `load_geometries(catalog, references)`：运行内 asset cache。
- `stage_request(stage, source, base, loaded)`：为 parent 或 child 阶段构建同一套 contact targets。
- `generate_stage(requests)`：跨 geometry Warp generation/refinement；按输入请求顺序返回原始候选，调用方使用 `filter_and_deduplicate_joint()` 过滤后才能进入 Bootstrap。全失败组合的候选可用于调试，不代表有效场景。
- `generate(argument_sets)`：保持单独实验的层级求解顺序。
- `validate(scene_groups, ...)`：完整场景批验证并恢复输入顺序。
- `close()` / context manager：释放运行资源。

兼容分组要求相同对象顺序、moving/fixed 布局、collision pairs 和 optimizer 参数。mesh 与 CoACD part 数量可以不同。source meshes 和 bounded combination 元数据仍在 CPU 处理；匹配、拟合、碰撞查询和优化计算在 CUDA 上执行。

## 配置和运行

GPU refinement 仅限制单步平移（每轴 5 mm）和旋转更新（旋转向量每分量 0.1 rad），不限制相对于 seed 的累计位移或旋转。接触约束和碰撞评价保持不变。

[`../configs/Config_PoseTransferShared.yaml`](../configs/Config_PoseTransferShared.yaml) 是 contacts/optimizer 的唯一默认值来源。实验配置通过 `pose_transfer_config` 引用它；引用相对 YAML 文件解析，数据路径相对 repository。覆盖顺序为共享 YAML → 实验显式字段 → CLI。Initial Archive 的通用配置加载语义不变。

```bash
conda run -n newton18_ab python -m sim_newton_world.run_contact_pose_transfer \
  --config sim_newton_world/PhysicsDR/configs/Config_ContactPoseTransfer.yaml \
  --composite-id 1477 --mug-tree-sample 2 --cup-sample 10 \
  --output outputs/pose_transfer_debug/seed_1477_tree_2_cup_10
```

`--no-visualization` 用于计时；`--profile` 为可选 Python profiling。CUDA 不可用时直接报错，没有 CPU fallback。`optimizer.gpu_batch_size` 控制固定 generation/collision capacity；单独实验 validation 参数保持原值。
