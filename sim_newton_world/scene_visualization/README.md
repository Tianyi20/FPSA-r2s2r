# Final scene visualization

静态检查 **最终保留** 的 Geometry + Pose。独立入口只读取导出文件，不加载 Newton/Warp，不运行 Pose Transfer、DGE、Physics Validation、Deduplication 或 Compression。Blender 是可选的外部程序：代码缺省与 Initial Archive YAML 关闭静态渲染，当前 Geometry Dataset YAML 则显式开启。无需安装 bpy 到 conda 环境或安装 BlenderToolbox；demo 实际使用的少量源码已随模块保存。

## 独立运行

在仓库根目录、具备本模块所需 Python 依赖（如 NumPy、PyYAML、Pillow）的环境执行；独立静态渲染不要求 Newton/Warp 环境。`blender` 必须能从 PATH 找到：

```bash
python -m sim_newton_world.run_scene_visualization \
  --input outputs/geometry_dataset/ExtractCupOnRack \
  --config sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_GeometryDataset.yaml \
  --output outputs/scene_review/geometry --workers 2

python -m sim_newton_world.run_scene_visualization \
  --input outputs/initial_archive/ExtractCupOnRack/compressed_initial_archive.json \
  --config sim_newton_world/PhysicsDR/configs/worldSampler/ExtractCupOnRack/Config_InitialArchive.yaml \
  --output outputs/scene_review/archive
```

显式运行此入口会启用渲染，即使 YAML 中 `visualize_configurations: false`。不传 `--config` 时使用导出目录的 `run_config.json` 配置；`--output` 默认是输入目录的 `scene_visualization/`。输入目录自动识别 `scenes.jsonl` 或 `compressed_initial_archive.json`，不会误选验证前或压缩前的候选。

对于保存在采集场景内的 archive，独立入口会读取上一级目录的
`da3_output.npz`，复用实拍的 OpenCV 相机外参、焦距及主点位置。
也可用 `--dataset-camera /path/to/da3_output.npz` 指定标定，或用
`--orbit-camera` 启用配置中的轨道视角。`scene_visualization.camera_archive`
可在 YAML 中指定标定文件，`camera_indices` 选取所需视角，从 0 开始编号。
省略 `camera_indices` 时渲染标定文件里的所有视角。
`camera_padding` 可对称扩大像素画布，默认 1.0，保持原相机位姿和像素焦距。

Geometry Dataset 使用 `geometry_manifest.json` 中的 Visual OBJ 和 `visual_assets.json` 中的原始缩放。旧导出会读取初始 archive 的 `mesh_manifest.json`；缺少时从 physics config 指定的 reconstruction 目录读取 `params.npz`。Initial Archive 直接使用 `mesh_manifest.json`。这些导出仍引用原始 mesh/MTL/texture 文件，需要保留它们。

## 配置与 Pipeline

两条 Pipeline 的 YAML 都支持顶层配置。下面是可自定义的示例：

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

当前配置区别：

| 配置 | 静态 Blender 渲染 | 采样热图 | modes / views |
| --- | --- | --- | --- |
| `Config_GeometryDataset.yaml` | 开启 | 开启 | `[edgeNormals]` / `[[45, 25]]` |
| `Config_InitialArchive.yaml` | 关闭 | 未配置；该流程不输出此类热图 | `[edgeNormals, texture]` / `[[45, 25], [135, 25]]` |

`visualize_sampling` 仅由 Geometry Dataset 采样循环消费；独立渲染入口不重建采样热图。

- Geometry Dataset：每批 Final Validation → 质量筛选 → 增量去重后，只在 `scene_visualization/batch_0001/render_input.json` 等文件保存本批新产出且经累计 FPS 压缩后仍保留的 scenes。全部采样和 Dataset Export 完成、采样子进程退出后，主控制进程才逐批启动 Blender；主进程不加载 Newton/Warp。各批 Gallery 相互独立，不重复渲染前批保留记录。本批没有保留新场景时生成空 Gallery。历史 Gallery 中的场景可能在后续压缩中被替换；检查最终完整 Dataset 请使用独立入口。
- Initial Archive：仅在本次压缩成功后读取 `compressed_initial_archive.json`，写入 `scene_visualization/`。关闭压缩或验证时不会把未压缩结果当成最终压缩结果。
- 两条采样入口的 `--no-visualization` 会同时关闭静态渲染与各自的诊断可视化。若只想关闭 Blender 并保留 rollout 视频，应仅设置 `scene_visualization.visualize_configurations: false`，保留相应的诊断开关。`final_validation` 视频可能包含未通过筛选/去重的候选；独立 `run_scene_visualization` 入口没有 `--no-visualization` 参数。
- 渲染全部保留 configurations，不设场景数量上限；每个场景渲染所有 mode × view。Pipeline 每批仅展示本批保留结果；独立入口展示导出 Dataset 的全部场景。Gallery 按 Geometry 分组分页展示。旧导出配置中的 `max_scenes` 会被忽略。
- `views` 为 `[方位角, 仰角]`（度），Z 轴向上。一轮所有 geometry/pose 共用全局包围盒、45mm 透视镜头、灯光和背景，不逐个居中或缩放；每张图的视角、统一取景参数都写入清单。不同 batch 根据其保留集合重新取景。

Geometry Dataset 每批 FPS 后可通过 `visualize_sampling` 单独输出 `scene_visualization/batch_XXXX.png`。上下两张图分别统计累计 `attempted_combinations` 和当前累计 FPS 保留场景，聚合所有 source composites；X 为 manipulated_cup ID、Y 为 mug_tree ID，覆盖全部实际输入 ID（含零计数），各自使用线性色标。其他对象布局缺少这两个输入时跳过热图。`visualize_configurations` 仅控制 Blender 位姿渲染；`--no-visualization` 同时关闭二者。

## 渲染与产物

仅导入 Visual OBJ，保留 UV/MTL。使用 `T_world_object @ Rx(90°) @ scale`，与已有 SAM3D 局部坐标约定一致，不使用 COACD mesh，不施加额外 settle 或物理重放。保存的 mesh、pose 以及 Deduplication / Compression 结果不会被修改。

`edgeNormals` 使用随仓库保存的 BlenderToolbox 函数：`setMat_singleColor` /
`colorObj`、`setLight_sun`、`setLight_ambient`、`setCamera`、`subdivision` 和
`invisibleGround`。版本、来源与许可证见
[`_vendor/blendertoolbox/UPSTREAM.md`](_vendor/blendertoolbox/UPSTREAM.md)；
运行时无需联网或安装整个工具箱。

材质使用 HSV → Bright/Contrast → AO/Gamma → Principled 节点链，
包括 derekBlue、contrast 2、AO strength 0、roughness 0.7；渲染脚本包含
Smooth by Angle 与 compositor 的版本兼容处理。相机为 45mm 透视镜头，
按整批场景的统一包围盒确定距离与中心，不修改保存位姿。颜色转换后合成白底。

`edge_normals_subdivision: 2` 对齐 demo 的平滑外观，可能轻微改变渲染轮廓，仅作用于渲染副本；检查原始网格细节时设为 `0`。同一 mesh 的法线/细分只求值一次，后续 pose 复用结果。`texture` 保留原始网格和 OBJ 材质；没有有效纹理时使用纯色并记录 `missing_texture`。所有模式共用相机、白色背景和灯光。

Blender 在独立后台进程运行 GPU Cycles（默认 100 samples），优先 OptiX，
其次 CUDA，再尝试其他可用 GPU 后端；没有可用 GPU 时明确报错。
实际后端和显卡名称写入 `render_manifest.json` 与 worker 日志。
Geometry Dataset CLI 在采样子进程退出后才启动 Blender，因此不会保留该进程的
物理 CUDA 上下文；它不再逐批清理显存后交替采样和渲染。
Initial Archive CLI 则在当前进程内调用 `sampler.evaluator.release_gpu_memory()`，
随后渲染压缩结果。直接调用独立入口不加载物理求解器。

`samples` 可降低以加速；当前脚本关闭 denoising，低采样可能出现噪声。
渲染错误会提示 worker 日志，不会修改已导出的 Dataset 或源网格。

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
