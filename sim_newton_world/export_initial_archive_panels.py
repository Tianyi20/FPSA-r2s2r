"""Export standalone calibrated capture, penetration and gravity PNGs for each scene."""
from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from sim_newton_world.build_initial_archive_figure import (
    CASES as PAPER_CASES,
    Case,
    RX,
    choose_camera,
    fit_capture_canvas,
    read_json,
    reconstruct_agent,
    prepare_agent_assets,
    save_json,
    select_archive,
    simulate_baseline,
    tabletop_box,
    world_points,
)
from sim_newton_world.scene_visualization import (
    REPOSITORY, SceneVisualizationConfig, load_dataset_cameras, render_scenes, save_render_input,
)

OUTPUT = REPOSITORY / "outputs/initial_archive_scene_panels"
V2 = REPOSITORY / "outputs/initial_archive_paper_v2"
DATASETS = ("WorldSampler", "physics_constrained_Real2Sim", "YCB-V")
CAPTURE_ALIASES = {
    "KitchenStackRequiredTouch": "KitchenStack",
    "KitchenStackRequiredTouchOptimized": "KitchenStack",
}
ROLLOUT_SECONDS = 5.0


def cases():
    preferred = {case.scene: case for case in PAPER_CASES}
    for dataset in DATASETS:
        root = REPOSITORY / "source_worlds" / dataset / "dataset"
        for capture in sorted(root.iterdir()):
            if capture.name in CAPTURE_ALIASES:
                yield Case(dataset, dataset, capture.name, capture.name)
                continue
            if not (capture / "da3_output.npz").is_file():
                continue
            if capture.name in preferred:
                yield preferred[capture.name]
                continue
            archive = next((name for name in ("initial_archive", "initial_archive_grouped")
                            if (capture / name / "compressed_initial_archive.json").is_file()), None)
            if archive is None:
                raise FileNotFoundError(f"{capture}: no compressed initial archive")
            yield Case(dataset, dataset, capture.name, capture.name, archive)


def capture_for(case):
    parent_name = CAPTURE_ALIASES.get(case.scene)
    return replace(case, scene=parent_name).capture if parent_name else case.capture


def agent_directory(case, output):
    cached_scene = CAPTURE_ALIASES.get(case.scene, case.scene)
    cached = V2 / cached_scene / "agent_meshes"
    return cached if (cached / "reconstruction.json").is_file() else output / "agent_meshes"


def prepare_agent(case, output):
    from sim_newton_world.PhysicsDR.core import MeshCatalog, MeshConfig

    source = case.archive_dir
    config = read_json(source / "run_config.json")
    names = list(read_json(source / "mesh_manifest.json")["objects"])
    output.mkdir(parents=True, exist_ok=True)
    directory = agent_directory(case, output)
    capture_case = replace(case, scene=CAPTURE_ALIASES.get(case.scene, case.scene))
    cameras = load_dataset_cameras(capture_case.capture / "da3_output.npz")
    specs = reconstruct_agent(capture_case, names, cameras, directory)
    catalog = MeshCatalog(MeshConfig.from_mapping(config["meshes"], repository=REPOSITORY))
    return prepare_agent_assets(catalog, specs, directory.parent)


def make_records(case, output, seconds):
    from sim_newton_world.PhysicsDR.core import MeshCatalog, MeshConfig

    source = case.archive_dir
    config = read_json(source / "run_config.json")
    manifest = read_json(source / "mesh_manifest.json")
    archive_assets = manifest["objects"]
    names = tuple(archive_assets)
    mesh_config = MeshConfig.from_mapping(config["meshes"], repository=REPOSITORY)
    raw = MeshCatalog(replace(mesh_config, pose_source="raw")).load(names)
    raw_specs = {name: dict(name=name, mesh=asset.source_path, scale=asset.scale.tolist(),
                            pose=asset.nominal_pose.tolist(), geometry_key=f"mv_sam3d:{name}")
                 for name, asset in raw.items()}
    agent_specs = read_json(agent_directory(case, output) / "reconstruction.json")
    agent = prepare_agent(case, output)
    methods = [("mv_sam3d", raw, raw_specs), ("codex_agent", agent, agent_specs)]
    elite_panels, selection = [], []
    if (source / "compressed_initial_archive.json").is_file():
        elite_panels, selection, _ = select_archive(case, archive_assets)
        best = {obj["name"]: obj for obj in elite_panels[0]["objects"]}
        physical_meshes = MeshCatalog(mesh_config).load(tuple(best))
        methods.append(("ours", physical_meshes, best))

    records, measurements = [], {}
    for method, assets, specs in methods:
        print(f"[scene panels] {case.scene}: {method}, {seconds:g} s", flush=True)
        initial, final, measurements[method] = simulate_baseline(
            config, assets, specs, seconds=seconds, penetration_only=True,
        )
        initial.update(scene_id=f"{method}_initial")
        final.update(scene_id=f"{method}_gravity_{seconds:g}s")
        initial.pop("object_opacity", None)
        records.extend((initial, final))
    for idx, elite in enumerate(elite_panels[1:], start=1):
        records.append({**elite, "scene_id": f"ours_elite_{idx}"})
    for record in records:
        record.update(group="panels", source_ids=record.get("source_ids", []))
    return records, measurements, selection


def overview_camera(record, camera):
    """Pull back a parallel camera when a rollout crosses the capture plane."""
    points = []
    for obj in record["objects"]:
        mesh = trimesh.load(obj["mesh"], force="mesh", process=False)
        points.append(world_points((mesh.vertices * obj["scale"]) @ RX.T, obj["pose"]))
    points = np.concatenate(points)
    pose = np.array(camera["camera_to_world"])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    center = (local.min(axis=0) + local.max(axis=0)) / 2
    offsets = local - center
    intrinsic = np.asarray(camera["intrinsic"])
    size = np.asarray(camera["size"])
    principal = intrinsic[:2, 2]
    limit = np.maximum(.02, (np.minimum(principal, size-principal) - .08*size) / np.diag(intrinsic)[:2])
    distance = max(.12, float(np.max(np.max(np.abs(offsets[:, :2]) / limit, axis=1) - offsets[:, 2])) + .04)
    center[2] -= distance
    pose[:3, 3] += pose[:3, :3] @ center
    return {**camera, "camera_to_world": pose.tolist(), "framing": "capture_orientation_overview"}


def frame_records(records, cameras):
    index = choose_camera(records, cameras)
    camera = cameras[index]
    ordinary = []
    padding = 1.0
    for record in records:
        required = fit_capture_canvas([record], camera, require_forward=True)
        if "_gravity_" in record["scene_id"] and required > 2.75:
            record["camera_override"] = overview_camera(record, camera)
            record["ground_box"] = tabletop_box([record])
        else:
            ordinary.append(record)
            padding = max(padding, required)
    shared_ground = tabletop_box(ordinary)
    for record in ordinary:
        record["ground_box"] = shared_ground
    return index, padding


def export_case(case, output, seconds):
    output.mkdir(parents=True, exist_ok=True)
    evidence_path = output / "panels.json"
    capture = capture_for(case)
    camera_path = capture / "da3_output.npz"
    cameras = load_dataset_cameras(camera_path)
    if evidence_path.is_file():
        evidence = read_json(evidence_path)
        if evidence["requested_seconds"] != seconds:
            raise ValueError(f"Existing rollout duration differs in {output}; use a different --output")
    else:
        records, measurements, selection = make_records(case, output, seconds)
        camera_index, camera_padding = frame_records(records, cameras)
        rgb = sorted((capture / "images").glob("*.png"), key=lambda p: int(p.stem))[camera_index]
        evidence = dict(records=records, camera_index=camera_index, camera_padding=camera_padding,
                        rgb=str(rgb), archive=str(case.archive_dir), selection=selection,
                        requested_seconds=seconds, simulation=measurements)
        save_json(evidence_path, evidence)
    settings = scene_settings(camera_path, cameras, evidence)
    render_folder = output / "rendered"
    manifest_path = render_folder / "render_manifest.json"
    if not manifest_path.is_file():
        render_scenes(evidence["records"], render_folder, settings)
    renders = read_json(manifest_path)["renders"]
    for record, panel in zip(evidence["records"], renders, strict=True):
        if panel["scene_id"] != record["scene_id"]:
            raise ValueError(f"Unexpected render ID {panel['scene_id']}")
        shutil.copyfile(render_folder / panel["image"], output / f"{panel['scene_id']}.png")
    shutil.copyfile(evidence["rgb"], output / "input.png")


def scene_settings(camera_path, cameras, evidence):
    w, h = cameras[evidence["camera_index"]]["size"]
    return SceneVisualizationConfig(
        visualize_configurations=True, render_modes=("texture",), resolution=(1000, round(1000*h/w)),
        gallery=False, workers=2, samples=120, camera_archive=str(camera_path),
        camera_indices=(evidence["camera_index"],), camera_padding=evidence["camera_padding"],
        lighting="camera_soft",
    )


def refresh_renders(case, output):
    from PIL import Image

    evidence_path = output / "panels.json"
    evidence = read_json(evidence_path)
    records = evidence["records"]
    for record in records:
        for overlay in ("object_opacity", "penetration_mesh", "surface_penetrations"):
            record.pop(overlay, None)
    camera_path = capture_for(case) / "da3_output.npz"
    settings = scene_settings(camera_path, load_dataset_cameras(camera_path), evidence)
    original = output / "rendered"
    with TemporaryDirectory(dir=output, prefix=".texture-render-") as work:
        staging = Path(work)
        render_scenes(records, staging, settings)
        manifest_path = staging / "render_manifest.json"
        results = read_json(manifest_path)["renders"]
        if [panel["scene_id"] for panel in results] != [record["scene_id"] for record in records]:
            raise ValueError(f"Incomplete texture renders for {case.scene}")
        for panel in results:
            with Image.open(staging / panel["image"]) as image:
                image.verify()
            if panel["missing_texture"]:
                raise ValueError(f"Missing textures for {case.scene}: {panel['missing_texture']}")
        for panel in results:
            source = staging / panel["image"]
            published = staging / f"{panel['scene_id']}.png"
            shutil.copyfile(source, published)
            published.replace(output / published.name)
            source.replace(original / panel["image"])
        manifest_path.replace(original / manifest_path.name)
        safe_evidence = staging / evidence_path.name
        save_json(safe_evidence, evidence)
        safe_evidence.replace(evidence_path)
    save_render_input(records, original, settings)


def write_comparison(output):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    panel_w, panel_h = 1080, 810
    row_gap = 30
    top, left, margin = 190, 520, 36
    groups = ((0, 0, "Input"), (1, 2, "MV-SAM3D"), (3, 4, "Codex agent"), (5, 6, "Ours · Initial archive"))
    captions = ("RGB capture", "Initial", "Gravity · 5 s", "Initial", "Gravity · 5 s",
                "Min. Chamfer", "Gravity · 5 s")
    columns = [left]
    group_starts = {first for first, _, _ in groups}
    for col in range(1, len(captions)):
        columns.append(columns[-1] + panel_w + (47 if col in group_starts else 20))
    canvas = Image.new("RGB", (columns[-1] + panel_w + margin,
                              top + len(PAPER_CASES) * (panel_h + row_gap) - row_gap + margin), "white")
    draw = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 62)
    scene_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 46)
    label = ImageFont.truetype("DejaVuSans.ttf", 43)
    for first, last, title in groups:
        start, end = columns[first], columns[last] + panel_w
        color = "#166268" if first == 5 else "#253747"
        draw.text(((start + end) / 2, 62), title, font=bold, fill=color, anchor="mm")
        draw.line((start, 108, end, 108), fill=color, width=4)
    for col, caption in enumerate(captions):
        draw.text((columns[col] + panel_w / 2, 150), caption, font=label, fill="#354453", anchor="mm")

    names = ("input", "mv_sam3d_initial", "mv_sam3d_gravity_5s", "codex_agent_initial",
             "codex_agent_gravity_5s", "ours_initial", "ours_gravity_5s")
    for row, case in enumerate(PAPER_CASES):
        folder = output / case.dataset / case.scene
        evidence = read_json(folder / "panels.json")
        manifest = read_json(folder / "rendered/render_manifest.json")
        if manifest.get("lighting") != "camera_soft":
            raise ValueError(f"Expected camera-relative lighting for {case.scene}")
        if evidence["requested_seconds"] != ROLLOUT_SECONDS or any(
            "object_opacity" in record or "surface_penetrations" in record or "penetration_mesh" in record
            for record in evidence["records"]
        ):
            raise ValueError(f"Expected plain texture renders with a 5 s rollout for {case.scene}")
        y = top + row * (panel_h + row_gap)
        middle = y + panel_h / 2
        draw.text((margin, middle - 36), case.family, font=label, fill="#54667e", anchor="lm")
        draw.text((margin, middle + 30), case.title, font=scene_font, fill="#172637", anchor="lm")
        for x, name in zip(columns, names, strict=True):
            with Image.open(folder / f"{name}.png") as image:
                tile = ImageOps.contain(image.convert("RGB"), (panel_w, panel_h), Image.Resampling.LANCZOS)
            canvas.paste(tile, (x + (panel_w - tile.width) // 2, y + (panel_h - tile.height) // 2))
    canvas.save(output / "initial_archive_comparison.png", dpi=(450, 450))


def write_index(output, all_cases):
    from PIL import Image

    lines = [
        "# Initial Archive 场景图", "",
        "[六场景对比 PNG](initial_archive_comparison.png)", "",
        "每个场景的 PNG 可以单独放入 PPT。初始图、终态图和 Elite 图都使用实心纹理和相机侧柔光。"
        "终态图直接展示重力仿真结果。少数物体离开采集相机范围的终态用同朝向拉远视角标出。", "",
        "主图展示各方法的初始姿态和 5 秒终态。Ours 采用 Chamfer 距离最小的 archive 解。"
        "其他构型保留在独立 Elite 图片中。", "",
        "最大位移是从初始姿态到终态的最大单物体平移。"
        "RequiredTouch 两个变体共享 KitchenStack 的采集，并使用各自保存的仿真配置。"
        "这两个变体的已验证 archive 为空。ExtractCupOnRack 以保存的原始 MV-SAM3D 姿态作为 Chamfer 参考。", "",
        "| Dataset / Scene | Input | MV-SAM3D | Codex agent | Ours | 最大位移（MV / Codex / Ours） |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case in all_cases:
        folder = output / case.dataset / case.scene
        evidence = read_json(folder / "panels.json")
        duration = evidence["requested_seconds"]
        files = {record["scene_id"] for record in evidence["records"]} | {"input"}
        wide = {record["scene_id"] for record in evidence["records"] if "camera_override" in record}
        for file in files:
            with Image.open(folder / f"{file}.png") as image:
                image.verify()

        def link(label, file):
            return f"[{label}]({case.dataset}/{case.scene}/{file}.png)"

        columns, movement = [], []
        for method in ("mv_sam3d", "codex_agent", "ours"):
            stat = evidence["simulation"].get(method)
            final = f"{method}_gravity_{duration:g}s"
            if stat is None:
                columns.append("无已验证 archive")
                movement.append("–")
                continue
            column = f"{link('初始', f'{method}_initial')} · {link(f'{duration:g} s', final)}"
            if final in wide:
                column += "（拉远）"
            if method == "ours":
                for idx in (1, 2):
                    elite = f"ours_elite_{idx}"
                    if elite in files:
                        column += f" · {link(f'Elite {idx}', elite)}"
            columns.append(column)
            movement.append(f"{stat['maximum_translation_mm']:.0f} mm")
        row = [f"{case.dataset} / {case.scene}", link("RGB", "input"), *columns, " / ".join(movement)]
        lines.append("| " + " | ".join(row) + " |")
    (output / "index.md").write_text("\n".join(lines) + "\n")


def main():
    all_cases = list(cases())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=[case.scene for case in all_cases], action="append")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--prepare-agent", action="store_true")
    actions.add_argument("--index", action="store_true")
    actions.add_argument("--rerender", action="store_true")
    actions.add_argument("--assemble", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seconds", type=float, default=ROLLOUT_SECONDS)
    args = parser.parse_args()
    if args.index:
        write_index(args.output.resolve(), all_cases)
        return
    if args.assemble:
        write_comparison(args.output.resolve())
        return
    for case in all_cases:
        if args.scene and case.scene not in args.scene:
            continue
        output = args.output.resolve() / case.dataset / case.scene
        if args.prepare_agent:
            prepare_agent(case, output)
        else:
            output.mkdir(parents=True, exist_ok=True)
            with (output / ".render.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if args.rerender:
                    refresh_renders(case, output)
                else:
                    export_case(case, output, args.seconds)


if __name__ == "__main__":
    main()
