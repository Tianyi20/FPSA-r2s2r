# Final scene visualization

静态检查 **最终保留** 的 Geometry + Pose。独立入口只读取导出文件，不加载 Newton/Warp，不运行 Pose Transfer、DGE、Physics Validation、Deduplication 或 Compression。Blender 是可选的外部程序，默认关闭，无需安装 bpy 到 conda 环境或安装 BlenderToolbox；demo 实际使用的少量源码已随模块保存。

## 独立运行

在 `newton18_ab` 环境、仓库根目录执行：

```bash
python -m sim_newton_world.run_scene_visualization \
  --input outputs/geometry_dataset/ExtractCupOnRack \
  --config sim_newton_world/PhysicsDR/configs/Config_GeometryDataset.yaml \
  --output outputs/scene_review/geometry --workers 2

python -m sim_newton_world.run_scene_visualization \
  --input outputs/initial_archive/ExtractCupOnRack/compressed_initial_archive.json \
  --config sim_newton_world/PhysicsDR/configs/Config_InitialArchive.yaml \
  --output outputs/scene_review/archive
```

显式运行此入口会启用渲染，即使 YAML 中 `visualize_configurations: false`。不传 `--config` 时使用导出目录的 `run_config.json` 配置；`--output` 默认是输入目录的 `scene_visualization/`。输入目录自动识别 `scenes.jsonl` 或 `compressed_initial_archive.json`，不会误选验证前或压缩前的候选。

Geometry Dataset 使用 `geometry_manifest.json` 中的 Visual OBJ 和 `visual_assets.json` 中的原始缩放。旧导出会读取初始 archive 的 `mesh_manifest.json`；缺少时从 physics config 指定的 reconstruction 目录读取 `params.npz`。Initial Archive 直接使用 `mesh_manifest.json`。这些导出仍引用原始 mesh/MTL/texture 文件，需要保留它们。

## 配置与 Pipeline

两条 Pipeline 的 YAML 都支持顶层配置：

```yaml
scene_visualization:
  visualize_configurations: false
  visualize_sampling: true  # Geometry Dataset 的累计采样 / FPS 结果热图，不依赖 Blender
  render_modes: [edgeNormals, texture]
  resolution: [512, 512]
  views: [[45, 25], [135, 25]]
  gallery: true
  workers: 2
  samples: 100
  edge_normals_subdivision: 2
```

- Geometry Dataset：每批 Final Validation → 质量筛选 → 增量去重后，只在 `scene_visualization/batch_0001/render_input.json` 等文件保存本批新产出且经累计 FPS 压缩后仍保留的 scenes。全部采样和 Dataset Export 完成、采样子进程退出后，主控制进程才逐批启动 Blender；主进程不加载 Newton/Warp。各批 Gallery 相互独立，不重复渲染前批保留记录。本批没有保留新场景时生成空 Gallery。历史 Gallery 中的场景可能在后续压缩中被替换；检查最终完整 Dataset 请使用独立入口。
- Initial Archive：仅在本次压缩成功后读取 `compressed_initial_archive.json`，写入 `scene_visualization/`。关闭压缩或验证时不会把未压缩结果当成最终压缩结果。
- `--no-visualization` 同时关闭此功能；原有 `final_validation` rollout 视频继续独立用于调试，可能包含未通过筛选/去重的候选。
- 渲染全部保留 configurations，不设场景数量上限；每个场景渲染所有 mode × view。Pipeline 每批仅展示本批保留结果；独立入口展示导出 Dataset 的全部场景。Gallery 按 Geometry 分组分页展示。旧导出配置中的 `max_scenes` 会被忽略。
- `views` 为 `[方位角, 仰角]`（度），Z 轴向上。一轮所有 geometry/pose 共用全局包围盒、45mm 透视镜头、灯光和背景，不逐个居中或缩放；每张图的视角、统一取景参数都写入清单。不同 batch 根据其保留集合重新取景。

Geometry Dataset 每批 FPS 后可通过 `visualize_sampling` 单独输出 `scene_visualization/batch_XXXX.png`。上下两张图分别统计累计 `attempted_combinations` 和当前累计 FPS 保留场景，聚合所有 source composites；X 为 manipulated_cup ID、Y 为 mug_tree ID，覆盖全部实际输入 ID（含零计数），各自使用线性色标。其他对象布局缺少这两个输入时跳过热图。`visualize_configurations` 仅控制 Blender 位姿渲染；`--no-visualization` 同时关闭二者。

## 渲染与产物

仅导入 Visual OBJ，保留 UV/MTL。使用 `T_world_object @ Rx(90°) @ scale`，与已有 SAM3D 局部坐标约定一致，不使用 COACD mesh，不施加额外 settle 或物理重放。保存的 mesh、pose 以及 Deduplication / Compression 结果不会被修改。

`edgeNormals` 直接调用 [edgeNormals demo](https://github.com/HTDerekLiu/BlenderToolbox/blob/master/demos/demo_edgeNormals.py) 使用的 **BlenderToolbox 源码函数**：`setMat_singleColor` / `colorObj`、`setLight_sun`、`setLight_ambient`、`setCamera`、`subdivision` 和 `invisibleGround`（一处 Blender 5.3 属性路径适配）。少量上游源码保存在 `_vendor/blendertoolbox/`，固定 revision 并保留 Apache-2.0 许可证，运行时无需联网或安装整个工具箱。

材质使用完整 HSV → Bright/Contrast → AO/Gamma → Principled 节点链及 demo 原参数（derekBlue、contrast 2、AO strength 0、roughness 0.7），灯光使用 demo 的太阳方向、强度和柔和度。Smooth by Angle 10° 的后台资源加载、shadowThreshold(0.05, CARDINAL) 的 compositor 接口按 Blender 5.3 做了兼容适配。保持该 Blender 版本默认的 AgX 色彩管理，在颜色转换后合成白底，避免白底变灰。相机使用 demo 的 45mm 透视镜头；为适配不同尺寸的数据集，只调整统一取景距离，所有场景/视角共享距离和中心，不改保存位姿。相比旧版正交取景，画面中的主体也更大。

`edge_normals_subdivision: 2` 对齐 demo 的平滑外观，可能轻微改变渲染轮廓，仅作用于渲染副本；检查原始网格细节时设为 `0`。同一 mesh 的法线/细分只求值一次，后续 pose 复用结果。`texture` 保留原始网格和 OBJ 材质；没有有效纹理时使用纯色并记录 `missing_texture`。所有模式共用相机、白色背景和灯光。

Blender 由 PATH 查找，在独立后台进程运行 GPU Cycles（默认 100 samples，与 demo 一致），优先 OptiX，其次 CUDA，再尝试其他可用 GPU 后端；不混用 CPU 渲染，没有可用 GPU 时明确报错。Pipeline 在调用前清理 Pose Transfer collision sessions 和物理 rollout batch 缓存，回收循环引用，并归还 PyTorch / Warp 的空闲显存；日志输出释放前后的可用显存。Warp 内存池保留阈值随后恢复，下一批会按需重建缓存。串行执行不会自动释放这些缓存，仅清空 rollout cache 不足以避免大批次后的显存叠加。所有 Blender worker 退出后才继续执行；渲染进程之间并行，渲染与物理采样仍串行。实际后端和显卡名称写入 `render_manifest.json` 与 worker 日志。`samples` 可降低以加速；按 demo 关闭 denoising，避免破坏阴影透明度，低采样时可能出现噪声。首次使用新材质时，驱动的 GPU kernel 初始化可能让首帧明显变慢；后续帧复用渲染数据。当前机器 Blender 5.3 / RTX 5080 已验证。渲染错误会提示对应 worker 日志，不会修改源数据。

`workers` 是同时运行的 Blender GPU 进程数（默认 2，设为 1 回到串行，也可用 CLI `--workers` 覆盖）。每个 worker 按全局 scene index 分配不同场景，文件名不冲突；所有 worker 读取同一份完整输入计算统一取景，合并后仍按确定顺序生成 Gallery。多个进程共用显卡会增加显存占用，并行数并非越多越快。`render_manifest.json` 记录实际 workers 和包含进程启动的 wall_seconds。

输出包括：

- `render_input.json`：全部 scene ID、source IDs、Visual Mesh 路径、缩放与保存位姿。
- `render_manifest.json`：Geometry 分组、每张图片路径、相机位置、统一取景参数及缺失纹理信息。
- `<geometry_group>/scene_*_<mode>_view_*.png`：静态图片。
- `gallery_*.jpg`：每组/模式/视角最多 16 个场景一页的拼图，标注 scene/source ID。
- `index.html`：按 Geometry Combination 分组浏览 Gallery。
- `blender.log`（串行）或 `blender_worker_XXX.log`（并行）：导入与渲染日志。
- `render_manifest.worker_XXX.json`：各 worker 的结果；成功后统一合并为 `render_manifest.json`。

## 重新渲染已保存的 Batch

渲染失败不会影响已经导出的 Dataset。保留 `render_input.json` 及其引用的 Visual Mesh，即可重新渲染，无需物理采样。默认使用保存的配置与原目录；支持 `--workers`、`--config`、`--output` 覆盖。重跑会重新渲染所选 batch。

```bash
# 所有 batch，保持原来的目录和 Gallery 结构
python -m sim_newton_world.run_scene_visualization --input outputs/geometry_dataset/ExtractCupOnRack/scene_visualization
# 仅一个 batch（也可直接传 render_input.json）
python -m sim_newton_world.run_scene_visualization --input outputs/geometry_dataset/ExtractCupOnRack/scene_visualization/batch_0002
```

直接调用 `GeometryDatasetPipeline.run()` 只执行采样、导出及保存渲染输入；自动等待采样进程退出后渲染的控制逻辑位于 `run_geometry_dataset` CLI。
