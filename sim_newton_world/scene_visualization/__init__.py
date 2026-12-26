"""Static final-scene rendering. No Blender, Newton or Warp imports here."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[2]
FRAME = "sam3d_object_local_rx90_scaled"


@dataclass(frozen=True)
class SceneVisualizationConfig:
    visualize_configurations: bool = False
    visualize_sampling: bool = False
    render_modes: tuple = ("edgeNormals", "texture")
    resolution: tuple = (512, 512)
    views: tuple = ((45, 25), (135, 25))  # azimuth, elevation in degrees; Z up
    gallery: bool = True
    workers: int = 2
    samples: int = 100
    edge_normals_subdivision: int = 2
    camera_archive: str | None = None
    camera_indices: tuple = ()
    camera_padding: float = 1.0
    lighting: str = "default"

    @classmethod
    def from_mapping(cls, data=None):
        values = dict(data or {})
        # Read old exported configs; the explicit new name takes precedence.
        if "enabled" in values:
            values.setdefault("visualize_configurations", values.pop("enabled"))
        # Older exports saved this limit in run_config.json; render them in full.
        values.pop("max_scenes", None)
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown scene_visualization fields: {sorted(unknown)}")
        config = cls(**values)
        for name in ("visualize_configurations", "visualize_sampling", "gallery"):
            if not isinstance(getattr(config, name), bool):
                raise ValueError(f"scene_visualization.{name} must be a boolean")
        if type(config.workers) is not int or config.workers < 1:
            raise ValueError("scene_visualization.workers must be a positive integer")
        if type(config.samples) is not int or config.samples < 1:
            raise ValueError("scene_visualization.samples must be a positive integer")
        if type(config.edge_normals_subdivision) is not int or not 0 <= config.edge_normals_subdivision <= 2:
            raise ValueError("edge_normals_subdivision must be 0, 1 or 2")
        if (not config.render_modes or isinstance(config.render_modes, str)
                or set(config.render_modes) - {"edgeNormals", "texture"}):
            raise ValueError("render_modes must contain edgeNormals and/or texture")
        if len(config.resolution) != 2 or any(type(v) is not int or v < 1 for v in config.resolution):
            raise ValueError("resolution must be [positive width, positive height]")
        views = np.asarray(config.views, dtype=float)
        if views.ndim != 2 or views.shape[1] != 2 or not len(views) or not np.isfinite(views).all():
            raise ValueError("views must be a nonempty list of [azimuth, elevation]")
        if np.any(np.abs(views[:, 1]) > 90):
            raise ValueError("view elevation must be between -90 and 90 degrees")
        if any(type(index) is not int or index < 0 for index in config.camera_indices):
            raise ValueError("camera_indices must contain zero-based view indices")
        if len(set(config.camera_indices)) != len(config.camera_indices):
            raise ValueError("camera_indices must be unique")
        if not np.isfinite(config.camera_padding) or config.camera_padding < 1:
            raise ValueError("camera_padding must be a finite factor of at least 1")
        if config.lighting not in ("default", "camera_soft"):
            raise ValueError("lighting must be 'default' or 'camera_soft'")
        return config


def _json(path):
    return json.loads(Path(path).read_text())


def _path(value, base):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    local = base / path
    return local.resolve() if local.exists() else (REPOSITORY / path).resolve()


def visual_assets(assets):
    """Serialize visual input only; never reference convex collision proxies."""
    return {name: {"source_path": str(asset.source_path),
                   "scale": np.asarray(asset.scale).tolist(),
                   "local_frame_convention": FRAME}
            for name, asset in assets.items()}


def load_visual_assets(directory, config):
    for filename in ("visual_assets.json", "mesh_manifest.json"):
        if (directory / filename).is_file():
            data = _json(directory / filename)
            return data.get("objects", data)
    # Older Geometry Dataset exports have no base scale manifest.
    archive = config.get("initial_archive")
    if archive:
        manifest = _path(archive, directory).parent / "mesh_manifest.json"
        if manifest.is_file():
            return _json(manifest)["objects"]
    from sim_newton_world.src.config import load_config
    physics = load_config(_path(config["physics_config"], directory))
    reconstruction = _path(physics["meshes"]["reconstruction_dir"], REPOSITORY)
    assets = {}
    for params in sorted(reconstruction.glob("*/params.npz")):
        with np.load(params, allow_pickle=False) as data:
            assets[params.parent.name] = {
                "source_path": str(params.parent / "result.obj"),
                "scale": data["scale"].reshape(-1).tolist(),
                "local_frame_convention": str(data["local_frame_convention"].item()),
            }
    return assets


def scene_records(rows, assets, geometry_manifest=None, base=REPOSITORY):
    refs = {}
    for name, entries in (geometry_manifest or {}).get("objects", {}).items():
        for ref in entries:
            sample = "identity" if ref["sample_id"] is None else ref["sample_id"]
            key = f"{ref['dataset']}:{name}:{sample}:{ref['geometry_signature']}"
            refs[key] = ref
    records = []
    for index, row in enumerate(rows):
        objects = []
        geometry_keys = row.get("geometry_keys", {})
        for name, pose in sorted(row["hypothesis"]["poses"].items()):
            if name == "Plane":
                continue
            asset = assets[name]
            if asset.get("local_frame_convention") != FRAME:
                raise ValueError(f"Unsupported local frame for {name}")
            key = geometry_keys.get(name)
            mesh = refs[key]["obj_path"] if key is not None else asset["source_path"]
            mesh = _path(mesh, base)
            if not mesh.is_file():
                raise FileNotFoundError(mesh)
            transform = np.asarray(pose, dtype=float)
            scale = np.asarray(asset["scale"], dtype=float)
            if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1])):
                raise ValueError(f"Invalid saved pose for {name}")
            if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError(f"Invalid visual scale for {name}")
            objects.append(dict(name=name, mesh=str(mesh), scale=scale.tolist(),
                                pose=transform.tolist(), geometry_key=key or f"identity:{name}"))
        if not objects:
            raise ValueError("A scene must contain at least one visual object")
        signature = [(obj["name"], obj["geometry_key"]) for obj in objects]
        group = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:12]
        records.append(dict(scene_id=row.get("scene_id", row.get("composite_id", index)),
                            source_ids=row.get("merged_source_ids", [row.get("composite_id", row.get("source_composite_id"))]),
                            group=group, objects=objects))
    return records


def load_export(source):
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        source = next((source / f for f in ("scenes.jsonl", "compressed_initial_archive.json")
                       if (source / f).is_file()), source / "compressed_initial_archive.json")
    if source.name not in ("scenes.jsonl", "compressed_initial_archive.json"):
        raise ValueError("Expected scenes.jsonl or compressed_initial_archive.json")
    directory = source.parent
    config = _json(directory / "run_config.json") if (directory / "run_config.json").exists() else {}
    rows = ([json.loads(line) for line in source.read_text().splitlines() if line.strip()]
            if source.suffix == ".jsonl" else _json(source))
    if not rows:
        return [], config
    manifest = _json(directory / "geometry_manifest.json") if source.suffix == ".jsonl" else None
    return scene_records(rows, load_visual_assets(directory, config), manifest, directory), config


def save_render_input(records, output, config):
    """Persist a self-contained Blender job without starting/checking Blender."""
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    job = dict(config=asdict(config), scenes=records, total_scenes=len(records))
    if config.camera_archive:
        job["cameras"] = load_dataset_cameras(
            config.camera_archive, config.camera_indices, padding=config.camera_padding,
        )
    job_path = output / "render_input.json"
    job_path.write_text(json.dumps(job, indent=2))
    return job_path


def load_dataset_cameras(archive, indices=(), *, padding=1.0):
    """Read metric OpenCV camera poses and pixel intrinsics in capture order."""
    archive = _path(archive, REPOSITORY)
    with np.load(archive, allow_pickle=False) as data:
        convention = str(data["extrinsics_convention"].item())
        if convention not in {"camera_to_world", "c2w"}:
            raise ValueError(f"{archive}: expected camera-to-world extrinsics")
        poses = data["extrinsics"]
        intrinsics = data["intrinsics"]
        if "depth" in data:
            height, width = data["depth"].shape[-2:]
        else:
            height, width = data["pointmaps"].shape[-3:-1]
    if poses.shape != (len(intrinsics), 4, 4) or intrinsics.shape != (len(poses), 3, 3):
        raise ValueError(f"{archive}: mismatched camera transforms and intrinsics")
    if not len(poses) or not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
        raise ValueError(f"{archive}: empty or nonfinite camera calibration")
    if (intrinsics[:, 0, 0] <= 0).any() or (intrinsics[:, 1, 1] <= 0).any():
        raise ValueError(f"{archive}: camera focal lengths must be positive")
    selected = tuple(indices) or tuple(range(len(poses)))
    if any(not 0 <= index < len(poses) for index in selected):
        raise ValueError(f"{archive}: camera index outside the capture")
    original_size = np.array([width, height])
    padded_size = np.ceil(original_size * padding).astype(int)
    cameras = []
    for index in selected:
        intrinsic = intrinsics[index].astype(float, copy=True)
        intrinsic[:2, 2] += (padded_size - original_size) / 2
        cameras.append(dict(source_index=index, camera_to_world=poses[index].tolist(),
                            intrinsic=intrinsic.tolist(), size=padded_size.tolist()))
    return cameras


def find_dataset_camera(archive_directory, config):
    """Find the camera archive next to the capture or its reconstruction."""
    candidates = [Path(archive_directory).parent / "da3_output.npz"]
    reconstruction = config.get("meshes", {}).get("reconstruction_dir")
    if reconstruction:
        candidates.append(_path(reconstruction, REPOSITORY).parent / "da3_output.npz")
    return next((str(path.resolve()) for path in candidates if path.is_file()), None)


def render_saved_input(path, output=None, config=None):
    """Replay a saved batch independently of physics and dataset export files."""
    path = Path(path).expanduser().resolve()
    job = _json(path)
    settings = config or SceneVisualizationConfig.from_mapping(job['config'])
    return render_scenes(job['scenes'], output or path.parent, settings)


def render_scenes(records, output, config):
    """Wait for bounded Blender workers; render saved poses without simulation."""
    if not config.visualize_configurations:
        return None
    job_path = save_render_input(records, output, config)
    output = job_path.parent
    if not records:
        (output / "render_manifest.json").write_text(json.dumps({"renders": [], "total_scenes": 0}))
        if config.gallery:
            (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><p>No retained scenes.</p>')
        print("[scene_visualization] No retained scenes to render", flush=True)
        return output
    blender = shutil.which("blender")
    if not blender:
        raise RuntimeError("Scene visualization enabled but Blender is not on PATH")
    workers = min(config.workers, len(records))
    print(f"[scene_visualization] GPU rendering all {len(records)} retained scenes, "
          f"{workers} workers → {output}", flush=True)
    started = time.perf_counter()

    def render_worker(index):
        log_path = output / ('blender.log' if workers == 1 else f'blender_worker_{index:03d}.log')
        with log_path.open('w') as log:
            result = subprocess.run([blender, '--background', '--factory-startup', '--threads', '4',
                '--python-exit-code', '1', '--python', str(Path(__file__).with_name('blender_render.py')),
                '--', str(job_path), str(index), str(workers)],
                stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f'Blender failed ({result.returncode}); see {log_path}')
        manifest = _json(output / f'render_manifest.worker_{index:03d}.json')
        print(f"[scene_visualization] Worker {index+1}/{workers} complete: "
              f"{len(manifest['renders'])} images", flush=True)
        return manifest

    # Only Blender workers overlap; physics resumes after every worker exits.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        manifests = list(pool.map(render_worker, range(workers)))
    manifest = manifests[0]
    if any(part['framing'] != manifest['framing'] for part in manifests):
        raise RuntimeError('Blender workers produced inconsistent camera framing')
    manifest['renders'] = sorted([row for part in manifests for row in part['renders']],
                                key=lambda row: (row['scene_index'], row['mode'], row['view']))
    view_count = len(config.views)
    if config.camera_archive:
        view_count = len(_json(job_path)["cameras"])
    expected = len(records) * len(config.render_modes) * view_count
    if len(manifest['renders']) != expected or len({r['image'] for r in manifest['renders']}) != expected:
        raise RuntimeError('Blender workers returned missing or duplicate images')
    if any(not (output / row['image']).is_file() for row in manifest['renders']):
        raise RuntimeError('Blender worker output image is missing')
    for row in manifest['renders']:
        _composite_white(output / row['image'])
    manifest.update(workers=workers, wall_seconds=time.perf_counter()-started)
    (output / 'render_manifest.json').write_text(json.dumps(manifest, indent=2))
    if config.gallery:
        _gallery(output)
    print(f"[scene_visualization] Saved {output / 'render_manifest.json'}", flush=True)
    return output


def _composite_white(path):
    # Composite after Blender's display transform; white would otherwise turn
    # gray under AgX. Preserve the demo's thresholded, antialiased shadow alpha.
    from PIL import Image
    with Image.open(path) as image:
        rgba = image.convert('RGBA')
        white = Image.new('RGBA', image.size, (255, 255, 255, 255))
        result = Image.alpha_composite(white, rgba).convert('RGB')
    result.save(path)


def _gallery(output):
    from PIL import Image, ImageDraw, ImageFont

    def wrap(text, font, max_width):
        lines, line = [], ''
        for char in text:
            if line and font.getlength(line + char) > max_width:
                lines.append(line)
                line = ''
            line += char
        return lines + [line]

    manifest = _json(output / "render_manifest.json")
    job = _json(output / "render_input.json")
    objects_by_group = {scene['group']: scene['objects'] for scene in job['scenes']}
    groups = defaultdict(list)
    for render in manifest["renders"]:
        groups[(render["group"], render["mode"], render["view"])].append(render)
    pages = []
    for (group, mode, view), renders in groups.items():
        for start in range(0, len(renders), 16):
            page = renders[start:start + 16]
            with Image.open(output / page[0]["image"]) as first:
                width, height = first.size
            cols = min(4, len(page))
            canvas_width = cols * width
            font = ImageFont.load_default(size=max(16, width // 18))
            line_height = sum(font.getmetrics()) + 8
            captions = [wrap(f"Scene {r['scene_id']} | Composite IDs: {r['source_ids']}",
                             font, width - 24) for r in page]
            tile_height = height + max(map(len, captions)) * line_height + 16
            grid_height = ((len(page)+cols-1)//cols) * tile_height
            geometry_ids = ', '.join(
                f"{name}={key.rsplit(':', 2)[-2]}"
                for name, key in sorted(page[0]['geometry_keys'].items())
            )
            footer = [f"Geometry IDs: {geometry_ids}"] + [
                f"{obj['name']}: {obj['mesh']}"
                for obj in sorted(objects_by_group[group], key=lambda obj: obj['name'])
            ]
            # Keep full mesh paths readable even for a one-column gallery.
            lines = [line for text in footer for line in wrap(text, font, canvas_width - 24)]
            canvas = Image.new("RGB", (canvas_width, grid_height + line_height * len(lines) + 24), "white")
            draw = ImageDraw.Draw(canvas)
            for index, render in enumerate(page):
                x, y = index % cols * width, index // cols * tile_height
                with Image.open(output / render["image"]) as img:
                    canvas.paste(img.convert("RGB"), (x, y))
                for line_index, caption in enumerate(captions[index]):
                    draw.text((x+12, y+height+6+line_index*line_height), caption, fill="black", font=font)
            for index, line in enumerate(lines):
                draw.text(((canvas_width - draw.textlength(line, font=font)) / 2,
                           grid_height + 6 + line_height * index), line, fill='black', font=font)
            filename = f"gallery_{group}_{mode}_{view}_{start//16:03d}.jpg"
            canvas.save(output / filename, quality=92)
            geometry = html.escape(json.dumps(page[0]['geometry_keys'], indent=2))
            pages.append(f'<h2>{html.escape(group)} / {mode} / view {view}</h2>'
                         f'<details><summary>Geometry identities</summary><pre>{geometry}</pre></details>'
                         f'<a href="{filename}"><img src="{filename}" style="max-width:100%"></a>')
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Final scenes</title>'
        '<h1>Retained scene configurations</h1><p>Grouped by geometry combination; static saved poses.</p>' + ''.join(pages))
