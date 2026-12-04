# Geometry-Aware Multi-Contact Pose Transfer

这个目录实现 Cup-on-Rack 的局部、多解 contact-aware pose transfer。目标不是重新做 QD pose search，而是利用：

- physics rollout 中真实发生的接触；
- FPSA source/deformed mesh 的同拓扑对应；
- scene graph 的父子求解顺序；
- 小范围 SE(3) 优化和 batched GPU physics validation；

为每一对变形后的 `mug_tree` / `manipulated_cup` 生成若干个物理上可能成立的姿态。

当前实验的 active subgraph 是：

```text
Plane  ->  mug_tree  ->  Joint Node [manipulated_cup, static_cup]
 fixed     optimize                 jointly optimize 12DoF
```

这里的箭头只表示依赖关系。求解 `mug_tree` 时固定 Plane；求解 Joint Node 时固定已经选定的
`mug_tree` pose，同时优化所有成员（每个物体 6DoF）。`static_cup` 即使使用 identity mesh，
也会针对变形后的 tree 重新求解 pose。Source
诊断和最终 physics validation 都包含完整场景；validation 中其他物体正常参与动力学。

## 一句话概括 optimization

对每个 child，先按 contact 结构生成 contact-conditioned poses，再只对需要的候选做局部 refinement：

```text
按 Planar / Single / Multi-contact 选择生成器
              |
              v
在 global regions 中生成几何相容 correspondence modes
              |
              v
解析求初始 SE(3)；单接触可直接 point-normal + twist 对齐
              |
              v
在各 mode 的 local patches 中交替 correspondence / SE(3) refinement
              |
              v
2 mm / 15 deg contact hard gates + proxy collision gate + SE(3) dedup
              |
              v
GPU physics batch validation（不使用 settled pose 回写修复）
```

Contact relocation 不是连续 barycentric variable 优化，而是“global region 离散 matching + mode-local patch refinement”。Reference pose 只用于保留 planar support 的平面内位置/yaw，以及 single-contact normal alignment 的 twist 零点；它不再出现在优化 loss 中。

## 完整流程

### 1. 读取 physics-validated source scene

入口配置是 [`Config_ContactPoseTransfer.yaml`](../PhysicsDR/Config_ContactPoseTransfer.yaml)。默认读取：

```yaml
initial_archive:
  directory: outputs/initial_archive/ExtractCupOnRack
  composite_id: 1477
  require_validated: true
```

需要注意：当前实现把 `1477` 解释为 `composite_ledger.jsonl` 中的 `composite_id`，不是 `candidate_ledger.jsonl` 中的 `record_id`。如果 `require_validated: true`，pipeline 会先确认该 composite 在 `physics_validation.json` 中通过验证。

### 2. 从 native physics contacts 做 source diagnostic

[`contact_trace.py`](contact_trace.py) 在 source scene 上 rollout `diagnostic_duration`，只记录末尾 `stable_window` 内的接触。默认是总计 1.0 s、记录最后 0.2 s。

接触来自 MuJoCo Warp 的 native contact buffer：

- contact position；
- contact frame 的法向；
- signed contact distance；
- normal constraint force；
- `normal_impulse = normal_force * dt`；
- contact 所在的 substep。

MuJoCo geom ID 会先映射回 Newton shape，再映射到逻辑 object name。只保留 `distance <= 0` 的真实 solver contacts。完整场景 rollout 后，按节点关系提取：

- `mug_tree <-> Plane`；
- `manipulated_cup <-> mug_tree`；
- `manipulated_cup <-> static_cup`（可选 intra-node contacts）；
- `static_cup <-> mug_tree`（同样作为 mandatory constraints 参与优化）。

这里**不会**通过 visual mesh 最近点猜测 support relation。Visual mesh 只在 physics contact 已经存在以后，用于把 contact anchor 投影到 FPSA source mesh。

### 3. Contact clustering 和 support/touch 表征

[`contacts.py`](contacts.py) 先把每个 sample 的法向统一成 `child -> parent`，再按下面两个条件做连通分量 clustering：

- contact positions 的距离小于 `cluster_radius`；
- contact normals 的夹角小于 `cluster_normal_angle_deg`。

低于 `min_persistence_fraction` 的 cluster 会被丢弃。每个保留的 cluster 记录：

- force-weighted mean position 和 normal；
- mean/max normal force；
- accumulated normal impulse；
- persistence steps/fraction；
- mean distance 和 maximum penetration。

Cluster 按下面的 importance 从大到小排序：

```text
importance = persistence_fraction * (1 + mean_normal_force)
```

这个 importance 会作为 contact residual 的权重。因此持续、受力较大的 support contact 比轻微 side touch 更重要，但 side touch 仍然可以成为独立 cluster 和候选约束。

#### Physics-rollout contact simplification

Scene Graph 只提供 child 与 parent node 的依赖关系。`parent_anchor.is_plane`
仅描述 anchor 的几何表示，不再决定是否使用 planar-support 求解器。

Persistence filtering 后，每个 cluster 保留原始 `contact_positions` 和统一为
`child -> parent` 的 `contact_normals`。`detect_planar_support()` 合并同一 child
对 parent node 中相关物体的所有 persistent observations，并检查：

- **Coplanarity**：所有点到共同平面的距离不超过
  `optimizer.planar_coplanarity_tolerance`（默认 0.002 m）。平面通过平均接触点，
  法向取统一朝向的接触法向均值；这也要求点云平面与接触法向相容。
- **Normal consistency**：每个原始法向与共同法向的夹角不超过
  `optimizer.planar_normal_tolerance_deg`（默认 15°）。不使用 force weighting
  或 percentile trimming，以免丢掉较弱的 persistent side contact。
- 接触点在平面内具有二维分布；点/线接触和缺少原始物理观测的旧数据不简化。

通过检查后，优化器再次检查 transfer 后的 parent patches 是否仍共面且法向一致，
然后沿支撑面法向平移 child，使 collision proxy 贴合支撑面，保留 reference rotation
和面内位置。普通 mesh parent 也可进入该路径，并检查接触点是否落在实际 parent
patch 内。变形后的支撑面不再共面，或简化候选未通过 contact/collision gates 时，
继续使用原有 single/multi-contact 求解。

`source_contact_diagnostic.json` 的 `planar_support` 保存每组接触的判定结果及
最大离面距离、最大法向偏差、样本数；`null` 表示不简化。GeometrySampling 的
contact cache 升为 v3，保留原始观测及 intra-node contacts，旧缓存会自动重建。

### 4. 将 source contact 保存为拓扑 anchor

对每个 cluster 的 child surface 和 parent surface，保存：

- source face ID；
- barycentric coordinates；
- local point 和 interpolated vertex normal；
- anchor 附近、拓扑连通的 face patch；
- native contact 到 source visual mesh 的 projection distance。

Plane 使用单独的 analytic anchor。

`TopologyMesh` 会把 OBJ vertex 转到和 PhysicsDR 一致的 SAM3D local frame。FPSA source mesh 与 deformed mesh 必须满足：

```text
vertex array shape 相同
face indices 和 face order 完全相同
```

否则 pipeline 直接报错，而不是静默使用错误 correspondence。

### 5. FPSA correspondence transfer

[`fpsa_geometry.py`](fpsa_geometry.py) 根据 sample ID 读取 FPSA manifest、deformed OBJ 和对应的 `_coacd.obj`。

由于 topology/order 保持不变，一个 source anchor 可以直接通过同一个 `(face_id, barycentric)` 映射到 target mesh：

```text
p_target = barycentric @ target_vertices[target_faces[face_id]]
```

Target normal 由同一 face 的 target vertex normals 插值得到。Source local/global patch 的 face IDs 也原样迁移到 target mesh；Target 只允许在这些 face IDs 内重新做 region growing，不能扩张到 source region 之外。

Region growing 同时要求相邻 face normal 差不超过 35 度、候选 face 相对 seed face 不超过 60 度，并保留 curvature path cost。Transferred anchor 不是永久锁定点，优化器允许在对应 region 内重新选择实际 correspondence。

### 6. Global Contact Region 与 Local Contact Patch

每个 anchor 同时保存：

- 大范围 global region，用于跨较长距离搜索 contact mode；
- 小范围 local patch，用于选中 mode 后的 ICP-style refinement。

Child 和 parent 的 local/global radius 可分别配置。Mesh patch 的采样包括：

Global region 不再由固定毫米值独立决定。Source 上的实际最大 radius 取
`max(global_patch_radius, mesh_bbox_diagonal * global_patch_extent_fraction)`；
FPSA transfer 后，在对应 source patch 的 topology edges 上直接测量
`target_edge_length / source_edge_length`，用加权 q90（默认 clamp 到
`[0.5, 2.5]`）分别换算 child/parent 的 target radius。Target region 始终
受 source patch face IDs 限制，因此扩大 radius 不会越过 source semantic region。

- transferred anchor 本身；
- 每个 patch face 的 centroid；
- 三条 edge midpoint（当 `patch_samples_per_face: 4` 时）；
- 最多使用 `patch_face_limit` 个离 anchor 最近的 patch faces。

Plane anchor 使用以原 anchor 为中心的 `5 x 5` 网格，范围是 `[-relocation_scale, +relocation_scale]`。

每个 sample 同时保存它到 transferred anchor 的 relocation distance。

Global region 不会一开始就全部开放。Optimizer 按
`global_region_scales: [0.375, 0.625, 1.0]` 建立嵌套 region，先在小范围生成一批 modes；hard-gate 可用候选仍少于目标数量时再进入下一层。每一层仍受 source face IDs、35° local normal、60° seed normal 和 curvature path cost 约束。总预算先分配给 contact anchor subsets，再在各 subset 内分配到 region levels。

### 7. Scene graph-guided adaptive generation

Scene graph 仍按 `Plane -> mug_tree -> manipulated_cup` 求解，但不同 contact 结构不再共享统一初始化：

- Planar support：保留原平面内位置和 yaw，解析对齐支撑面；
- Single contact：采样 child/parent region，解析做 point-normal alignment，再沿 contact normal 采样 twist；
- Multi-contact：计算点间距离、法向夹角和 normal-line invariants，搜索全 contact set 的几何相容 combinations，再直接拟合 SE(3)。

Inter-node anchors 全部是 mandatory；intra-node anchors 是 optional。例如 A、B 来自
tree，C 来自同节点的另一只杯子，则主动运行 AB 和 ABC 两种模式。两者无条件获得预算，
不依赖另一种模式是否成功。Mandatory contacts 失败时不会退回 A 或 B 单独求解。
Planar shortcut 仅合并同一物理 parent 的 mandatory support patches；跨不同物体的
selected anchors 保持显式约束，避免共同平面合并后漏掉某个物体关系。

多个 optional anchors 时，先安排 parent-only 和包含全部 optional anchors 的模式，
再枚举较小的 optional subsets。模式数最多为 `max_contact_modes`（默认 16）且不超过
可用预算；存在 optional contacts 时预算至少为 2。所有模式共享
`min(hypothesis_count, max_refinement_candidates)`，不会因增加模式而增加总求解预算。

Joint Node 使用 `joint_optimizer.py` 的联合接口，连续变量维度为 `6 * len(reference_poses)`：

```python
targets = build_contact_targets(all_members_parent_clusters, meshes, config, mandatory=True)
targets += build_contact_targets(intra_clusters, meshes, config, mandatory=False)
candidates = optimize_joint_pose_hypotheses(
    targets,
    reference_poses={"manipulated_cup": cup_pose, "static_cup": static_cup_pose},
    collisions={"manipulated_cup": cup_collision, "static_cup": static_cup_collision},
    fixed_objects={
        "mug_tree": FixedObject(tree_pose, tree_collision),
        "Plane": FixedObject(None, None),
    },
    config=config,
)
```

所有成员与 Parent Node 的有效 anchors 都是 mandatory；intra-node anchors 的两个端点
都使用当前迭代的可动 pose。每个成员的几何对齐仅用于初始化，随后在一次 least-squares
中联合求解全部变量。所有 moving/fixed 和 moving/moving 物体对始终参与 collision loss。
`JointPoseCandidate.poses` 保存所有成员的结果；去重比较全部成员，DGE 同样使用 6*N 维。
单物体 stage 继续使用原来的解析/6DoF 求解，并保留 physics contact-based planar simplification。

`anchor_subset` 使用 `child->counterpart:source_cluster_id`，避免不同物体的 cluster ID
重名。报告的 `contact_modes` 记录每种模式的预算、生成数量与接触筛选结果。

先求 `mug_tree`：

```text
parent = Plane
reference = diagnostic rollout 的 final mug_tree pose
```

再针对每个保留的 tree candidate 联合求解所有 cups。每个成员分别计算 source relative pose：

```text
T_tree_to_cup_source = inverse(T_tree_source) @ T_cup_source
```

Target cup reference pose 是：

```text
T_cup_reference = T_tree_target @ T_tree_to_cup_source
```

这样先保留 source parent-child relative transform，再用 transferred contacts 做局部调整。

## Mode-local ICP refinement

每个 geometry matching mode 都有独立的 contact-conditioned initial pose 和 local patches。固定 correspondence 后，每个物体各有相对其 initial pose 的 6-DoF 增量，Joint Node 拼接为 6*N 维；重新选择 correspondence 时使用完整 pairwise score：

```text
score(j, k) = normalized_gap(j, k)^2
            + matching_normal_weight * normalized_normal_error(j, k)^2
            + relocation_weight * normalized_relocation(j, k)^2
```

随后交替执行：

```text
fixed correspondence -> least_squares(SE(3)^N, contact + collision)
fixed pose           -> local patch correspondence reselection
```

最终一次 correspondence 改变后会再解一次 pose，保证输出的 `selected_contacts` 与最终 pose 一致。单物体 stage 的 single-contact 解析 seed 如果已通过 contact/collision hard gates，可以直接保留。多物体 Joint Node 始终执行联合 SciPy refinement。

### Collision residual

FPSA 的 CoACD convex parts 被转换为 half-space equations。优化器先用 part AABB 筛选可能相交的 convex-part pairs，再做双向 vertex-in-convex penetration test。

```text
r_collision[object] = sqrt(collision_weight)
            * max(0, penetration[object] - collision_allowance)
            / collision_scale
```

对 Plane，penetration 是 transformed vertices 低于 `z = 0` 的最大深度。

所有 moving/fixed pairs 和无序 moving/moving pairs 始终各自产生 collision residual，与 anchor 是否被选中无关。
未选中的 intra-node contact 既不强制发生，也不被禁止；它可以在候选或 physics rollout
中自然形成。最终 collision gate 使用全部被检查物体对中的最大 penetration。

这是用于快速 local optimization/filtering 的 proxy collision metric，不替代最终 physics engine 的 penetration 检查。当前实现为了不漏掉小的 CoACD part，会保留所有 collision proxy vertices；配置中的 `collision_vertex_limit` 暂时是兼容字段，当前不会下采样这些 vertices。

## Candidate filtering 和 deduplication

SciPy 的 `success` 只表示数值求解状态，不再代表 contact feasibility。候选必须同时满足：

```text
solver success == true
每个 active contact gap <= 2 mm
每个 active contact normal error <= 15 deg
approximate_penetration <= collision_allowance + collision_scale
```

Reference pose prior 已删除；搜索范围围绕各自 contact-conditioned pose。Relocation 仍是 soft preference，但最终 correspondence 必须通过上述 hard gates。

如果两个 poses 同时满足：

- translation distance 小于 `dedup_translation`（默认 2 mm）；
- rotation distance 小于 `dedup_rotation_deg`（默认 2 deg）；

后一个会被去重。

`hypothesis_count` 是请求的上限，不保证 filtering/dedup 后仍然正好有 K 个 candidates。

Tree 最多先保留 `parent_hypothesis_count` 个 poses。总 cup hypothesis budget 会均分到这些 tree candidates，最终 scene candidates 再按 cup SE(3) 去重并截断到 K。

## GPU physics validation

所有局部优化后保留的 scenes 一次 batch 交给 PhysicsDR evaluator。当前要求：

- `mug_tree -> Plane` contact 存在；
- `manipulated_cup -> mug_tree` contact 存在；
- `static_cup -> mug_tree` contact 存在；
- 禁止两只杯子与 Plane 接触；两只杯子之间允许接触，但不要求接触；
- stability/motion/drift/penetration 满足 evaluator 和 `quality_threshold`。

每个 candidate 记录：

- pass/quality；
- motion cost 和 drift cost；
- maximum physics penetration；
- terminal required contacts；
- forbidden-contact flag；
- 每个 active object 的 position/rotation drift。

Physics rollout **只负责 validation**。即使 simulation 产生 settled pose，也只把 drift 写入 metrics，不会把 settled pose 回写成“修复后的 optimization result”。

## Identity test 和 deformed-pair test

`run_identity: true` 会先用 source geometry 作为 target geometry，验证整条链路：

- native contact extraction；
- source mesh anchoring；
- topology transfer；
- patch relocation；
- pose optimization；
- collision filtering；
- physics validation。

Identity test 额外要求 exact reference baseline 存在且通过 physics。Identity 通过以后，再运行 `geometry_pairs` 中的 FPSA samples。

当前默认配置的已记录结果是：

| Experiment | Requested K | Filtered unique | Physics pass | Success@K |
| --- | ---: | ---: | ---: | --- |
| source/source identity | 12 | 8 | 4 | true |
| mug_tree sample 1 / cup sample 1 | 12 | 9 | 1 | true |

Source diagnostic 在 cup/tree 之间找到 2 个 persistent clusters，符合“主挂点 + 轻微侧面接触”的 multiple-contact case。这里的数字是当前实现/config 的一次运行记录，不应当作为固定单元测试阈值。

## 运行方式

在 repository root：

```bash
python sim_newton_world/run_contact_pose_transfer.py
```

只跑 source/source identity：

```bash
python sim_newton_world/run_contact_pose_transfer.py --identity-only
```

覆盖 composite 和 hypothesis 数量：

```bash
python sim_newton_world/run_contact_pose_transfer.py \
  --composite-id 1477 \
  --hypotheses 16
```

覆盖第一对 FPSA samples：

```bash
python sim_newton_world/run_contact_pose_transfer.py \
  --mug-tree-sample 1 \
  --cup-sample 1
```

也可以用 `--config` 和 `--output` 指定其它配置/输出目录。

临时关闭全部可视化：

```bash
python sim_newton_world/run_contact_pose_transfer.py --no-visualization
```

默认情况下，可视化失败会写入 `report.json`，但不会丢掉已经完成的 optimization/physics 结果。调试可视化本身时可以要求 fail-fast：

```bash
python sim_newton_world/run_contact_pose_transfer.py --visualization-strict
```

## 三阶段可视化

可视化由 `Config_ContactPoseTransfer.yaml` 的 `visualization` section 控制，并直接在每次实验中生成。

### Stage 1：source contact clustering 和 anchors

`visualization/source_contact_clustering_and_anchors.png` 同时显示：

- stable window 中的 raw native physics contact samples；
- 保留的 cluster centroid 和 cluster ID；
- child-to-parent contact normal；
- source child anchor 和 parent anchor；
- centroid、mesh projection anchors 之间的空间关系；
- overview、cup/tree close-up 和 tree/Plane close-up。

图例约定为：circle 是 cluster centroid，`x` 是 child anchor，triangle 是 parent anchor，arrow 是 child-to-parent normal。

### Stage 2：optimization hypotheses

每个 experiment 默认只输出一张 `visualization/optimization_hypotheses.png`，按 contact feasibility 和 optimizer objective 选择 Top 16，形成一个 4×4 摘要；完整的256个 raw candidates仍保存在 `raw_optimizer_candidates.json`，不再逐页绘制。每个 cell 标注：

- scene candidate ID；
- cup active contact subset；
- adaptive global-region scale；
- objective cost；
- proxy penetration；
- 相对 reference pose 的 translation/rotation delta。

全部 raw candidates 保存在 `raw_optimizer_candidates.json`；hard-gate 和 SE(3) dedup 后、真正进入 physics 的 candidates 保存在 `candidates.json`。两者都包含最终 `selected_contacts`。

### Stage 3：physics validation summary 和 rollout

`visualization/physics_validation_summary.png` 默认按 physics quality 显示 Top 16，并用绿色/红色标出 PASS/FAIL，同时显示 quality、motion、drift 和 physics penetration。完整 physics metrics 仍保存在 `candidates.json`。

`visualization/physics_rollout.mp4` 沿用 initial archive 的选择语义：finite physics quality 降序、candidate ID 打破平局，只重播 `rollout_top_k` 指定的 Top N（默认10个）。`physics_rollout.json` 记录 quality rank、world slot 和 candidate ID。

视频是 validation 输入的确定性 replay，而不是 settled-pose repair；replay 后的 pose 也不会写回 candidates。这样不需要在性能敏感的 validation evaluator 中打开 renderer，同时保证记录流程不会改变 pass/fail 计算。

## 输出文件

默认输出到：

```text
outputs/contact_pose_transfer/ExtractCupOnRack/
```

主要文件：

```text
source_contact_diagnostic.json
    原始 native contact samples、clusters、anchors、final diagnostic poses

visualization/source_contact_clustering_and_anchors.png
    source raw contacts、clusters、normals 和 mesh anchors

source_source_identity/candidates.json
    每个 identity candidate 的 pose、optimization metrics 和 physics metrics

source_source_identity/metrics.json
    identity 汇总和 identity_reference_physics_passed

<geometry_pair>/candidates.json
    变形 geometry pair 的全部 collision-filtered unique candidates

<geometry_pair>/raw_optimizer_candidates.json
    optimizer 生成的全部 raw hypotheses，包括 hard-gate failures

<geometry_pair>/metrics.json
    gap/normal/relocation、pass rate、Success@K、runtime 等汇总

<experiment>/visualization/optimization_hypotheses.png
    contact-feasible、最低objective的Top 16单页摘要

<experiment>/visualization/physics_validation_summary.png
    physics quality Top 16的单页pass/fail摘要

<experiment>/visualization/physics_rollout.mp4
    physics quality Top N的batch rollout replay

<experiment>/visualization/physics_rollout.json
    视频 slot 到 candidate ID 的映射

report.json
    active subgraph、multi-contact 检测和所有 experiments 的总览
```

要区分两个 penetration 指标：

- `parent_optimization.max_penetration` / `child_optimization.max_penetration` 是 CoACD proxy collision 的近似值；
- `physics.max_penetration` 和 report 中的 `maximum_physics_penetration` 来自最终 physics rollout。

## 关键配置

所有长度单位为 meter，角度配置为 degree。

| 配置 | 默认值 | 含义 |
| --- | ---: | --- |
| `diagnostic_duration` | 1.0 | source diagnostic rollout 时长 |
| `stable_window` | 0.2 | 只记录末尾稳定窗口 |
| `cluster_radius` | 0.015 | contact spatial clustering 半径 |
| `cluster_normal_angle_deg` | 55 | clustering 允许的法向夹角 |
| `min_persistence_fraction` | 0.20 | cluster 最低持续比例 |
| `child_patch_radius` | 0.025 | child 的精细 local patch 半径 |
| `parent_patch_radius` | 0.030 | parent 的精细 local patch 半径 |
| `child_global_patch_radius` | 0.080 | child source global region 的最低半径，不再是固定上限 |
| `parent_global_patch_radius` | 0.120 | parent source global region 的最低半径，不再是固定上限 |
| `child_global_patch_extent_fraction` | 0.75 | child source region 同时至少覆盖 mesh bbox 对角线的该比例 |
| `parent_global_patch_extent_fraction` | 0.75 | parent source region 同时至少覆盖 mesh bbox 对角线的该比例 |
| `stretch_quantile` | 0.90 | 用对应 topology edge stretch 的该加权分位数换算 target radius |
| `stretch_ratio_min/max` | 0.50/2.50 | FPSA 局部 stretch 对 radius 的安全 clamp |
| `patch_normal_angle_deg` | 35 | 相邻 face normal 阈值 |
| `patch_global_normal_angle_deg` | 60 | face 相对 seed normal 阈值 |
| `hypothesis_count` | 256 | 每个 geometry pair 的 raw optimizer hypotheses 数量 |
| `parent_hypothesis_count` | 1 | 保留多少个 tree poses继续求 cup |
| `outer_iterations` | 4 | patch assignment / pose solve 交替次数 |
| `max_nfev` | 100 | 每次 least-squares 的最大 function evaluations |
| `gap_scale` | 0.001 | gap residual normalization |
| `normal_scale` | 0.25 | normal residual normalization |
| `relocation_scale` | 0.015 | patch relocation normalization/Plane 网格范围 |
| `relocation_weight` | 0.25 | contact-pair selection 中的 relocation penalty |
| `global_samples_per_contact` | 96 | 每个 contact 进入 global matching 的多样 samples |
| `global_region_scales` | 0.375/0.625/1.0 | 候选不足时依次扩大的 region levels |
| `twist_samples` | 12 | single-contact normal 周围的 twist 数量 |
| `geometric_match_limit` | 8192 | multi-contact geometry modes 搜索上限 |
| `max_refinement_candidates` | 256 | 进入 local refinement 的候选上限 |
| `contact_gap_tolerance` | 0.002 | 每个 active contact 的 hard gap gate |
| `contact_normal_tolerance_deg` | 15 | 每个 active contact 的 hard normal gate |
| `collision_allowance` | 0.0005 | 不处罚的 proxy penetration allowance |
| `collision_scale` | 0.001 | collision residual normalization 和 filter margin |
| `collision_weight` | 10.0 | collision residual weight |
| `translation_bound` | 0.05 | local delta 每轴 translation bound |
| `rotation_bound_deg` | 45 | local rotvec 每轴 bound |
| `null_translation` | 0.003 | 兼容字段；adaptive generator 不使用 |
| `null_rotation_deg` | 3 | 兼容字段；adaptive generator 不使用 |
| `patch_samples_per_face` | 4 | 每个 patch face 的离散 samples 数 |
| `patch_face_limit` | 96 | 每个 anchor 最多采样的 patch faces |
| `dedup_translation` | 0.002 | SE(3) dedup translation threshold |
| `dedup_rotation_deg` | 2 | SE(3) dedup rotation threshold |
| `physics_validation.duration` | 3.0 | 最终 batch validation 时长 |
| `quality_threshold` | 0.8 | PhysicsDR pass quality threshold |
| `visualization.enabled` | true | 启用三阶段可视化 |
| `source_contacts` | true | 输出 source contact/anchor figure |
| `optimization_hypotheses` | true | 输出 optimized hypotheses grid |
| `physics_validation` | true | 输出 validation summary grid |
| `physics_rollout` | true | 输出 validation replay MP4 |
| `strict` | false | 可视化失败时是否终止整个 experiment |
| `headless` | true | 使用 offscreen ViewerGL 录制视频 |
| `video_fps` | 30 | MP4 帧率 |
| `rollout_top_k` | 10 | 按 finite physics quality 降序重播的Top N candidates |
| `rollout_page_size` | 10 | 每段 rollout 视频的 candidates 数量；默认Top 10只生成一段 |
| `hypothesis_top_k` | 16 | 静态摘要图最多显示的 candidates 数量 |
| `hypothesis_page_size` | 16 | 每张静态图的 candidates 数量；默认只生成一张4×4图 |
| `figure_dpi` | 140 | PNG 输出分辨率 |
| `mesh_face_limit` | 1200 | 每个 subplot、每个 object 的显示面数上限 |
| `contact_normal_length` | 0.02 | cluster normal arrow 长度 |

## 代码位置

- [`contact_trace.py`](contact_trace.py)：native contact rollout 和 force/impulse tracing。
- [`contacts.py`](contacts.py)：clustering、source mesh anchors、topology correspondence。
- [`fpsa_geometry.py`](fpsa_geometry.py)：FPSA manifest/deformed OBJ/CoACD asset 加载。
- [`optimizer.py`](optimizer.py)：patch sampling、relocation、SE(3) least-squares、collision proxy、multi-hypothesis 和 dedup。
- [`visualization.py`](visualization.py)：contact/anchor figures、hypothesis grids 和 headless rollout MP4。
- [`pipeline.py`](pipeline.py)：scene graph 顺序、identity/deformed experiments、physics validation 和报告。
- [`run_contact_pose_transfer.py`](../run_contact_pose_transfer.py)：CLI 入口。

## 当前限制

当前版本还没有引入：

- 显式 force equilibrium optimization；
- friction complementarity；
- 连续 contact barycentric variables；
- 通用的 handle-through-loop / winding-number topology gate；
- GPU 上的 batched SE(3) refinement；
- QD/emitter；
- 大范围随机 pose search；
- 用 physics settled pose 修复 optimizer 输出。

Global geometric matching、解析 pose initialization、mode ranking 和 hard gates 已使用批量数组计算；single-contact 可跳过 SciPy，但 multi-contact 的最后 local refinement 目前仍是 CPU SciPy。GPU batched physics validation 已复用现有 evaluator。

当前 pipeline 也针对 `Plane -> mug_tree -> manipulated_cup` 写死了 active objects 和 required/forbidden contact semantics。Cup-on-Rack 目前通过 source inside-handle contact mode、required contact 和 physics stability 间接保留悬挂语义，但显式的 handle-through-loop topology test 仍需单独实现，不能把物理通过等同于完整拓扑证明。扩展到其它 scene graph 时，还需要把这些关系配置化并把 `_build_scene_candidates` 推广为通用 topological traversal。

## 常见诊断

### 没有找到 persistent contact

先检查 `source_contact_diagnostic.json` 是否有目标 pair 的 native samples，再调整 `stable_window`、`cluster_radius` 或 `min_persistence_fraction`。不要用 visual nearest-point 接触替代缺失的 physics contact。

### FPSA topology correspondence 报错

确认 source/deformed OBJ 的 vertex count、face indices 和 face order 完全一致。仅仅“形状看起来相似”不够。

### Local optimizer 指标好，但 physics fail

Proxy collision 只近似处理 CoACD convex parts，contact objective 也没有显式力/摩擦平衡。应查看 `physics.motion_cost`、`drift_cost`、required/forbidden contacts 和 physics penetration，必要时增加 hypotheses 或调整 contact subsets/patch 范围，而不是回写 settled pose。

### Candidates 数量少于请求的 K

这是 collision filtering 和 2 mm / 2 deg SE(3) dedup 的预期结果。`requested_hypothesis_count`、`collision_filtered_unique_count` 和 `physics_pass_count` 分别表示三个不同阶段的数量。

## GPU batched hypothesis generation

`Config_ContactPoseTransfer.yaml` 默认使用 `optimizer.backend: warp`。在
`newton18_ab` 环境中运行；CUDA 不可用或缺少 Newton geometry 时直接报错，不会自动回退到 CPU。
原来的 NumPy/SciPy 求解器保留为显式的 `--optimizer-backend cpu` baseline。

```bash
conda run --no-capture-output -n newton18_ab python -m sim_newton_world.run_contact_pose_transfer \
  --config sim_newton_world/PhysicsDR/Config_ContactPoseTransfer.yaml \
  --composite-id 1477 --mug-tree-sample 2 --cup-sample 5 \
  --output outputs/pose_transfer_debug/seed_1477_tree_1_cup_1
```

实现分工：

- `gpu_matching.py`：Warp descriptor matching、`wp.svd3` rigid fitting；CUDA 上的
  single-contact normal/twist alignment、candidate ranking、joint SE(3) diversity filtering。
  有界组合的索引和 mesh preprocessing 在 CPU 上生成，不建立完整的 Cartesian product。
- `batch_collision.py`：`NewtonBatchCollisionEvaluator` 复用 PhysicsDR 的 CoACD model builder、
  geometry signatures 和 MuJoCo Warp。固定容量的 model/graph 在同 geometry 组内复用；
  每轮仅写 poses，调用 kinematics/collision，不做 dynamics、integration 或完整 rollout。
  Warp 在 native contact buffer 上归约每个物体对的最大 penetration，并返回该接触的 position/normal。
  `native_contacts` 暴露全部原生 GPU buffers；返回值是可复用 buffer 的视图，需要保留时须 clone。
  contact buffer overflow 在 GPU 上转为无穷大 penetration，禁止误接收截断的接触结果。
- `gpu_optimizer.py`：按 region scale 缓存 mandatory seed pools，各 optional mode 共用；
  所有 mandatory endpoints 具有共同 parent transform 时在 parent local frame 缓存 fits。
  只有未知 correspondence 和尚未收敛的 local patches 才搜索 relocation。
  refinement 用解析 point/normal Jacobian 和 native collision Jacobian，在 CUDA 上解 batched
  damped Gauss–Newton 系统。单个 joint 的所有对象同时占据 6N 个变量，包含 moving/moving
  和 moving/fixed 碰撞。translation/rotation 的累计 bounds 仍相对于各 seed。
- `pipeline.py`：geometry combinations 先准备，再让每个实验以 generator 形式在 Scene Graph
  parent/child dependency barrier 处提交请求。同阶段的 geometry/parent pose/mode/scale/seed
  汇总调度；collision/refinement 和最终 physics 按实际 geometry signature 分组，按
  `gpu_batch_size` 分块。不同 geometry 组顺序提交，组内 hypotheses 在 GPU 上并行；没有
  声称在一张 GPU 上对不兼容 geometry 做同时 kernel execution。
- `contacts.py` / `optimizer.py`：有界 topology、adjacency、geodesic patch 和 surface sample
  缓存。文件 topology cache 包含路径、scale、mtime 和 size；缓存数组只读。

初始 seed 已满足 contact 和 collision admission gates 时原样保留。其余 seed 迭代求解，
`refinement_gap_tolerance` / `refinement_normal_tolerance_deg` 是更紧的收敛目标，最终接收仍由
`contact_gap_tolerance` / `contact_normal_tolerance_deg` / collision gate 决定。
CPU 的 vertex-in-convex penetration 与 Newton native penetration 不是相同 metric：交叉边/面
接触可能在旧 metric 下漏检。`collision_metric_samples` 控制有界 CPU audit，默认每个 refinement
batch 4 个样本、每个 engine 最多 16 个，不参与 GPU 求解；设为 0 可关闭审计开销。

直接调用 `optimize_joint_pose_hypotheses(..., config=warp_config)` 或单物体入口时，必须传
`batch_engine` 和 `geometries`。批处理入口为 `BatchedHypothesisEngine.solve(list[SolveRequest])`，
返回值与输入请求顺序一致。一个 engine 生命周期结束后调用 `close()` 释放其缓存。
`GeometrySampling` 的独立 dataset controller 保留原来的默认 CPU 配置；本次多 FPSA 调度入口
是 `PoseTransfer.pipeline.run_experiment` 的 `geometry_pairs`。

### Profiling 与复现

公平比较使用相同 source ID、geometry samples、预算和 physics duration，并关闭可视化：

```bash
# CPU baseline（计时运行不加 profiler）
conda run --no-capture-output -n newton18_ab python -m sim_newton_world.run_contact_pose_transfer \
  --optimizer-backend cpu --composite-id 1477 --mug-tree-sample 2 --cup-sample 5 \
  --deformed-only --no-visualization --output outputs/pose_transfer_debug/cpu_baseline

# GPU
conda run --no-capture-output -n newton18_ab python -m sim_newton_world.run_contact_pose_transfer \
  --optimizer-backend warp --composite-id 1477 --mug-tree-sample 2 --cup-sample 5 \
  --deformed-only --no-visualization --output outputs/pose_transfer_debug/gpu_batch

# 同预算报告对比
conda run -n newton18_ab python -m sim_newton_world.PoseTransfer.profiling \
  outputs/pose_transfer_debug/cpu_baseline/report.json \
  outputs/pose_transfer_debug/gpu_batch/report.json \
  --output outputs/pose_transfer_debug/comparison.json
```

CPU 命令加 `--profile` 写出 `optimizer.prof` 和 `cpu_profile.json`，也会在失败退出时保存。
profiling 包含 instrumentation 开销，应单独运行，不将其耗时当成公平 wall-time baseline。
GPU 自动写 `gpu_profile.json`，包含 model build、descriptor matching/fitting、seed generation、
refinement、collision CUDA event 时间及 metric audit。inclusive phase 的时间有嵌套，不能求和。

`report.json` 的 `optimization_stage_runtime` 包含 topology/model preparation、generation、
refinement 和 filtering；`end_to_end_runtime` 是该阶段加 physics validation，排除 source
contact diagnostic、visualization 和 JSON 导出。多 geometry 共享阶段时间均分到每个实验，
总和才是 batch 实际阶段时间；不是每个 geometry 的独立 latency。
`physics_valid_hypotheses_per_second` 使用同一口径。`unique_valid_poses` 是经过 SE(3)^N
去重后通过 physics 的数量，不意味着覆盖了整个 pose distribution。

identity 实验单独验证真实 source settled pose 为 `identity_control`，不占生成预算、不计入
throughput。`identity_reference_present` 检查实际 pose 是否出现在生成结果，不能用 candidate ID 0
代替 identity 判断。

```bash
conda run --no-capture-output -n newton18_ab python -m unittest \
  sim_newton_world.PhysicsDR.tests.test_gpu_pose_transfer \
  sim_newton_world.PhysicsDR.tests.test_contact_pose_transfer \
  sim_newton_world.PhysicsDR.tests.test_joint_node_pose_transfer \
  sim_newton_world.PhysicsDR.tests.test_physics_contact_simplification \
  sim_newton_world.PhysicsDR.tests.test_simultaneous_joint_optimizer
```

CUDA 测试覆盖 native pair depths/pose updates、无 rollout、解析 Jacobian 数值校验、CPU/GPU
rigid fitting 和 correspondence 一致性、共同 parent 变换缓存、optional modes、simultaneous joint
refinement、feasible seed preservation、stage dependency batching 和大组合索引。

### 已运行的性能与质量对照

环境：`newton18_ab`，RTX 5080，Warp 1.17、PyTorch 2.8；source 1477，tree sample 2、
cup sample 5，256 hypothesis budget，physics duration 3 秒，无可视化、无 profiler。
CPU 对照设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。
模型构建计入阶段时间；GPU kernel 磁盘缓存已有预热，部分新 batch shape 仍发生 JIT。
以下是单次实测，不是跨场景质量保证或多次运行置信区间。

| 指标 | CPU baseline | GPU batch |
| --- | ---: | ---: |
| 生成、优化和过滤 | 772.09 s | 3.76 s |
| 物理验证 | 4.74 s | 7.18 s |
| 上述两阶段合计 | 776.83 s | 10.94 s |
| 去重后的候选数 | 247 | 242 |
| physics-valid / unique valid poses | 52 | 58 |
| physics pass rate | 21.05% | 23.97% |
| best physics quality | 0.9851 | 0.9905 |
| physics-valid hypotheses / s | 0.0669 | 5.3031 |
| 平均 contact gap | 0.404 mm | 0.766 mm |
| 平均 contact normal error | 4.58° | 5.98° |

该样例优化阶段加速 205.5 倍、两阶段合计加速 71.0 倍、有效产出吞吐加速 79.2 倍。
GPU 平均接触误差有所增加，最终候选仍经过相同的 2 mm / 15° contact admission gates。
native collision 审计样本显示两种 penetration metric 确实不同，不应假定逐值一致；
逐 object-pair 数值记录在 `gpu_profile.json`。最终有效性依然由完整 Newton rollout 决定。

对照文件位于 `outputs/pose_transfer_debug/gpu_benchmark/`：
`comparison_release.json`、`cpu256_single_blas/report.json`、`gpu_release/report.json`。
单独的 CPU profiling 运行中，`approximate_penetration` 被调用 538,375 次，inclusive 时间约
986 秒；该 profiler 时间没有用于上表的加速比计算。

同次开发验证中，三组 geometry 的 stage-wise batch（identity、tree2/cup5、tree1/cup1，
每组预算 32）分别得到 30/31/32 个候选及 6/8/10 个 physics-valid poses，真实 source
identity control 通过；详见 `multi_release/report.json`。用户提供的包含可视化的完整命令也
已执行成功，结果在 `outputs/pose_transfer_debug/seed_1477_tree_1_cup_1/`。
55 项单元与 CUDA 集成测试通过，日志为 `gpu_benchmark/release_tests.log`。
