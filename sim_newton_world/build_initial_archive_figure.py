"""Build the six-row, calibrated Initial Archive comparison for the paper."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import fcntl
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops
from scipy.spatial import cKDTree
import trimesh

from sim_newton_world.scene_visualization import (
    FRAME, REPOSITORY, SceneVisualizationConfig, load_dataset_cameras,
    load_export, render_scenes,
)

PRIOR = REPOSITORY / "outputs/initial_archive_paper"
OUT = REPOSITORY / "outputs/initial_archive_paper_v2"
SURFACE_SAMPLES = 3072
ROLLOUT_SECONDS = 0.75
PENETRATION_METRES = 0.001
ELITE_SELECTION = "high_quality_maximin"
CONTACT_CAPACITY = 16000
RX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


@dataclass(frozen=True)
class Case:
    dataset: str
    family: str
    scene: str
    title: str
    archive: str = "initial_archive"

    @property
    def capture(self):
        return REPOSITORY / "source_worlds" / self.dataset / "dataset" / self.scene

    @property
    def archive_dir(self):
        path = Path(self.archive)
        return self.capture / path if len(path.parts) == 1 else REPOSITORY / path


CASES = [
    Case("WorldSampler", "WorldSampler", "KitchenStack", "Kitchen stack", "initial_archive_diagnosis"),
    Case("WorldSampler", "WorldSampler", "BulbAssembly", "Bulb assembly", "outputs/initial_archive_paper/archives/BulbAssembly"),
    Case("physics_constrained_Real2Sim", "Phys. Real2Sim", "google3", "Google 3"),
    Case("physics_constrained_Real2Sim", "Phys. Real2Sim", "ycb22", "YCB 22"),
    Case("YCB-V", "YCB-V", "ycbv_000038", "Scene 000038"),
    Case("YCB-V", "YCB-V", "ycbv_000048", "Scene 000048"),
]


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def world_points(vertices, pose):
    pose = np.asarray(pose)
    return vertices @ pose[:3, :3].T + pose[:3, 3]


def project(points, camera):
    pose = np.asarray(camera["camera_to_world"])
    k = np.asarray(camera["intrinsic"])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    uvw = local @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return uvw[:, :2] / uvw[:, 2:], local[:, 2] > 0


def read_capture_inputs(capture, names, cameras):
    image_paths = sorted((capture / "images").glob("*.png"), key=lambda path: int(path.stem))
    if len(image_paths) != len(cameras):
        raise ValueError(f"{capture}: images and calibration count differ")
    masks, images = [], []
    for path, camera in zip(image_paths, cameras, strict=True):
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
        assert tuple(camera["size"]) == images[-1].shape[1::-1]
        row = []
        for name in names:
            with Image.open(capture / name / path.name) as mask:
                alpha = mask.getchannel("A") if "A" in mask.getbands() else mask.convert("L")
                row.append(np.asarray(alpha) > 0)
        masks.append(np.stack(row))
    return images, masks


def reconstruct_agent(case, names, cameras, output):
    from sim_newton_world.paper_agent_reconstruction import reconstruct

    cached = output / "reconstruction.json"
    if cached.is_file():
        return read_json(cached)
    prior_path = PRIOR / case.scene / "agent_meshes/reconstruction.json"
    prior = read_json(prior_path) if prior_path.is_file() else None
    rgb, masks = read_capture_inputs(case.capture, names, cameras)
    return reconstruct(names, prior, cameras, rgb, masks, output)


def select_archive(case, assets):
    """Rank by symmetric squared surface Chamfer to the optimized MV-SAM3D pose."""
    from sim_newton_world.PhysicsDR.core import sam3d_camera_pose_to_newton_world

    records, _ = load_export(case.archive_dir)
    incoming = read_json(case.archive_dir / "compressed_initial_archive.json")
    reference = {}
    for name, asset in assets.items():
        mesh = trimesh.load(asset["source_path"], force="mesh", process=False)
        points = trimesh.sample.sample_surface(mesh, SURFACE_SAMPLES, seed=47)[0]
        local = (points * np.asarray(asset["scale"])) @ RX.T
        recon = Path(asset["source_path"]).parent
        raw_path = recon / "params.npz"
        optimized_path = recon / "pose_optimization/optimized_params.npz"
        with np.load(raw_path) as raw, np.load(optimized_path if optimized_path.is_file() else raw_path) as opt:
            pose = sam3d_camera_pose_to_newton_world(
                raw["camera_to_world"], opt["translation"].reshape(3), opt["rotation"].reshape(4),
            )
            target = world_points((points * opt["scale"].reshape(3)) @ RX.T, pose)
        reference[name] = local, target, cKDTree(target)
    rankings = []
    surface_positions = []
    for record, original in zip(records, incoming, strict=True):
        costs = []
        positions = []
        for obj in record["objects"]:
            local, target, tree = reference[obj["name"]]
            proposed = world_points(local, obj["pose"])
            positions.append(proposed[::16])
            costs.append((np.mean(tree.query(proposed)[0] ** 2)
                          + np.mean(cKDTree(proposed).query(target)[0] ** 2)) / 2)
        rankings.append(dict(composite_id=record["scene_id"], chamfer_mm2=float(np.mean(costs)*1e6),
                             validation_quality=original["validation"]["quality"]))
        surface_positions.append(np.concatenate(positions))
    best = min(range(len(records)), key=lambda i: rankings[i]["chamfer_mm2"])
    alternatives = sorted((i for i in range(len(records)) if i != best),
                          key=lambda i: (-rankings[i]["validation_quality"], rankings[i]["chamfer_mm2"]))
    # Show distinct arrangements among the highest-quality third of the archive.
    pool = alternatives[:max(2, (len(records)+2)//3)]
    chosen = [best]
    while pool and len(chosen) < 3:
        farthest = max(pool, key=lambda i: min(
            np.mean((surface_positions[i] - surface_positions[j]) ** 2) for j in chosen
        ))
        chosen.append(farthest)
        pool.remove(farthest)
    return [records[i] for i in chosen], [rankings[i] for i in chosen], rankings


def simulate_baseline(config, assets, specs, *, seconds=ROLLOUT_SECONDS, penetration_only=False):
    """Collect initial contacts and a final snapshot from the same gravity rollout."""
    import mujoco
    import mujoco_warp
    import warp as wp
    from sim_newton_world.PhysicsDR.core import (
        MotionObjectiveConfig, ShapeConfig, SolverConfig, WorldHypothesis,
    )
    from sim_newton_world.PhysicsDR.PoseTransfer.contact_trace import _geom_object_names
    from sim_newton_world.PhysicsDR.simulation import NewtonBatchEvaluator

    names = tuple(specs)
    hypothesis = WorldHypothesis(poses={name: np.asarray(spec["pose"]) for name, spec in specs.items()})
    solver = SolverConfig.from_mapping(config["simulation"])
    solver = replace(solver, duration=seconds, nconmax=max(CONTACT_CAPACITY, solver.nconmax),
                     njmax=max(CONTACT_CAPACITY*6, solver.njmax), batch_cache_max_entries=1)
    device = wp.get_device("cuda:0")
    evaluator = NewtonBatchEvaluator(
        assets, ShapeConfig.from_mapping(config["shape"]), solver,
        MotionObjectiveConfig.from_mapping(config["objective"]), device=device,
        use_cuda_graph=penetration_only and solver.sim_substeps % 2 == 0,
    )
    try:
        try:
            batch = evaluator.prepare_batch([hypothesis], names).batch
        except mujoco.FatalError as exc:
            if "mj_stackAlloc" not in str(exc):
                raise
            separated = {name: np.eye(4) for name in names}
            for i, name in enumerate(names):
                separated[name][:3, 3] = [2.0*i, 0, 1.0]
            evaluator.prepare_batch([WorldHypothesis(poses=separated)], names)
            batch = evaluator.prepare_batch([hypothesis], names).batch
        evaluator.simulate(batch, steps=1)
        data = batch.solver.mjw_data
        ncon = int(data.nacon.numpy()[0])
        if ncon > data.naconmax:
            raise RuntimeError(f"First-step contact buffer overflow: {ncon}/{data.naconmax}")
        forces = []
        penetrations = []
        if ncon and penetration_only:
            distances = data.contact.dist.numpy()[:ncon]
            deep = distances < -PENETRATION_METRES
            points = data.contact.pos.numpy()[:ncon][deep]
            normals = data.contact.frame.numpy()[:ncon][deep, 0]
            penetrations = [dict(point=point.tolist(), normal=normal.tolist(), depth_m=-float(distance))
                            for point, normal, distance in zip(points, normals, distances[deep], strict=True)]
        elif ncon:
            output = wp.empty(ncon, dtype=wp.spatial_vector, device=evaluator.device)
            ids = wp.array(np.arange(ncon, dtype=np.int32), dtype=wp.int32, device=evaluator.device)
            mujoco_warp.contact_force(batch.solver.mjw_model, data, ids, True, output)
            vectors = output.numpy()[:, :3]
            positions = data.contact.pos.numpy()[:ncon]
            distances = data.contact.dist.numpy()[:ncon]
            geom_names = _geom_object_names(batch)[0]
            geometries = data.contact.geom.numpy()[:ncon]
            addresses = data.contact.efc_address.numpy()[:ncon, 0]
            for force, point, distance, geoms, address in zip(
                vectors, positions, distances, geometries, addresses, strict=True
            ):
                if address < 0:
                    continue
                first, second = [geom_names[int(geom)] for geom in geoms]
                magnitude = float(np.linalg.norm(force))
                if not np.isfinite(force).all():
                    raise ValueError("Nonfinite force at first physics step")
                # Keep every solver-active contact, along with the action direction on geom B.
                length = float(np.clip(.014 + .015*np.log1p(magnitude), .014, .09))
                end = point + force * (length/magnitude) if magnitude else point
                forces.append(dict(start=point.tolist(), end=end.tolist(), force_N=force.tolist(),
                                   magnitude_N=magnitude, distance_m=float(distance),
                                   pair=[first, second]))
        steps = round(seconds / solver.dt)
        graph = evaluator.capture_sim(batch) if penetration_only else None
        completed = 1
        if graph is not None:
            frames = (steps - completed) // solver.sim_substeps
            for _ in range(frames):
                wp.capture_launch(graph)
            completed += frames * solver.sim_substeps
        if steps > completed:
            evaluator.simulate(batch, steps=steps-completed)
        final = evaluator._extract_poses(batch, names)[0]
        body_velocities = batch.state_in.body_qd.numpy()[batch.body_ids[0], :3]
        velocities = []
        for name, velocity in zip(names, body_velocities, strict=True):
            speed = float(np.linalg.norm(velocity))
            anchor = final[name][:3, :3] @ assets[name].com + final[name][:3, 3]
            end = anchor + velocity * min(.16, .12/max(speed, 1e-8))
            velocities.append(dict(start=anchor.tolist(), end=end.tolist(), object=name,
                                   velocity_mps=velocity.tolist(), speed_mps=speed))
    finally:
        evaluator.close()

    finished = {name: {**spec, "pose": final[name].tolist()} for name, spec in specs.items()}
    depths = (v["depth_m"] for v in penetrations) if penetration_only else (-v["distance_m"] for v in forces)
    max_depth = 1000 * max(depths, default=0.0)
    measurements = dict(first_step_deepest_mm=max(0.0, max_depth),
                        contact_count=len(forces), start_force_time_s=solver.dt,
                        simulation_seconds=steps*solver.dt,
                        maximum_speed_mps=max(a["speed_mps"] for a in velocities),
                        contact_capacity=solver.nconmax, constraint_capacity=solver.njmax,
                        maximum_translation_mm=1000*max(
                            np.linalg.norm(final[name][:3, 3]-np.asarray(spec["pose"])[:3, 3])
                            for name, spec in specs.items()))
    if penetration_only:
        measurements["penetration_count"] = len(penetrations)
        measurements["contact_count"] = ncon
        return (dict(objects=list(specs.values()), penetration_contacts=penetrations, object_opacity=.48),
                dict(objects=list(finished.values())), measurements)
    return (dict(objects=list(specs.values()), contact_vectors=forces, object_opacity=.48),
            dict(objects=list(finished.values()), velocity_vectors=velocities), measurements)


def prepare_agent_assets(catalog, specs, output):
    import coacd

    for spec in specs.values():
        source = Path(spec["mesh"])
        proxy = source.with_name("result_coacd.obj")
        if proxy.is_file():
            continue
        visual = trimesh.load(source, force="mesh", process=False)
        visual.visual = trimesh.visual.ColorVisuals()
        visual.merge_vertices(merge_tex=True, merge_norm=True)
        visual.fix_normals()
        if len(visual.faces) > 900:
            visual = visual.simplify_quadric_decimation(face_count=900)
            visual.fix_normals()
        parts = coacd.run_coacd(
            coacd.Mesh(visual.vertices, visual.faces), threshold=catalog.config.coacd_threshold,
            preprocess_mode="off" if visual.is_volume else "auto",
            preprocess_resolution=64, resolution=1800, mcts_nodes=12, mcts_iterations=65,
        )
        scene = trimesh.Scene()
        for vertices, faces in parts:
            component = trimesh.Trimesh(vertices=vertices, faces=faces)
            component.fix_normals()
            scene.add_geometry(component)
        scene.export(proxy)
    return {
        name: catalog._build_asset(
            name, trimesh.load(spec["mesh"], force="mesh"),
            source_path=Path(spec["mesh"]), parameter_path=output/"agent_meshes/reconstruction.json",
            scale=np.ones(3), translation=np.asarray(spec["pose"])[:3, 3],
            rotation_wxyz=np.array([1., 0., 0., 0.]), pose_frame="newton_world",
            local_frame_convention=FRAME,
        )
        for name, spec in specs.items()
    }


def prepare_case(case, output, prepare_only=False):
    from sim_newton_world.PhysicsDR.core import MeshCatalog, MeshConfig

    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(case.archive_dir / "mesh_manifest.json")
    assets = manifest["objects"]
    cameras_path = case.capture / "da3_output.npz"
    cameras = load_dataset_cameras(cameras_path)
    actor = reconstruct_agent(case, list(assets), cameras, output / "agent_meshes")
    config = read_json(case.archive_dir / "run_config.json")
    mesh_config = MeshConfig.from_mapping(config["meshes"], repository=REPOSITORY)
    catalog = MeshCatalog(replace(mesh_config, pose_source="raw"))
    if prepare_only:
        prepare_agent_assets(catalog, actor, output)
        return
    evidence_file = output / "panels.json"
    if evidence_file.exists():
        evidence = read_json(evidence_file)
    else:
        raw = catalog.load(tuple(assets))
        raw_specs = {name: dict(name=name, mesh=asset.source_path, scale=asset.scale.tolist(),
                                pose=asset.nominal_pose.tolist(), geometry_key=f"mv_sam3d:{name}")
                     for name, asset in raw.items()}
        mv_before, mv_after, mv_stats = simulate_baseline(config, raw, raw_specs)
        actor_assets = prepare_agent_assets(catalog, actor, output)
        agent_before, agent_after, agent_stats = simulate_baseline(config, actor_assets, actor)
        elite_panels, selection, rankings = select_archive(case, assets)
        optimized = MeshCatalog(replace(mesh_config, pose_source="optimized")).load(tuple(assets))
        best = {obj["name"]: obj for obj in elite_panels[0]["objects"]}
        ours_before, ours_after, ours_stats = simulate_baseline(config, optimized, best)
        records = [mv_before, mv_after, agent_before, agent_after,
                   ours_before, ours_after, *elite_panels[1:]]
        names = ["mv_initial", "mv_gravity", "agent_initial", "agent_gravity",
                 "ours_initial", "ours_gravity", "ours_elite_1", "ours_elite_2"]
        ground = tabletop_box(records)
        for name, record in zip(names, records, strict=True):
            record.update(scene_id=name, source_ids=record.get("source_ids", []),
                          group="panels", ground_box=ground)
        camera_index = choose_camera(records, cameras)
        camera_padding = fit_capture_canvas(records, cameras[camera_index])
        input_paths = sorted((case.capture/"images").glob("*.png"), key=lambda path: int(path.stem))
        evidence = dict(records=records, camera_index=camera_index, camera_padding=camera_padding,
                        input_image=str(input_paths[camera_index]), archive=str(case.archive_dir),
                        archive_pose_source=manifest.get("pose_source"), selection=selection,
                        all_chamfer_rankings=rankings, mv_sam3d=mv_stats, agent=agent_stats, ours=ours_stats,
                        elite_selection_policy=ELITE_SELECTION, contact_capacity=CONTACT_CAPACITY)
        save_json(evidence_file, evidence)
    camera = cameras[evidence["camera_index"]]
    w, h = camera["size"]
    settings = SceneVisualizationConfig(
        visualize_configurations=True, render_modes=("texture",), resolution=(720, round(720*h/w)),
        gallery=False, workers=2, samples=120,
        camera_archive=str(cameras_path), camera_indices=(evidence["camera_index"],),
        camera_padding=evidence["camera_padding"],
    )
    if not (output / "rendered/render_manifest.json").exists():
        render_scenes(evidence["records"], output / "rendered", settings)


def tabletop_box(records):
    """Make a square tabletop mesh enclosing all displayed configurations."""
    bounds = []
    meshes = {}
    for record in records:
        for obj in record["objects"]:
            if obj["mesh"] not in meshes:
                mesh = trimesh.load(obj["mesh"], force="mesh", process=False)
                meshes[obj["mesh"]] = trimesh.bounds.corners(mesh.bounds)
            bounds.append(world_points((meshes[obj["mesh"]] * obj["scale"]) @ RX.T, obj["pose"]))
    points = np.concatenate(bounds)
    lower, upper = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    center = (lower + upper) / 2
    width = float(np.max(upper - lower) + .09)
    return dict(center=[*center.tolist(), -.009], size=[width, width, .018])


def choose_camera(records, cameras):
    bounds = {}
    for record in records:
        for obj in record["objects"]:
            if obj["mesh"] not in bounds:
                mesh = trimesh.load(obj["mesh"], force="mesh")
                bounds[obj["mesh"]] = mesh.vertices[::max(1, len(mesh.vertices)//800)]
    point_sets = []
    for record in records:
        points = [world_points((bounds[obj["mesh"]]*obj["scale"])@RX.T, obj["pose"])
                  for obj in record["objects"]]
        points.extend(np.array([arrow["start"],arrow["end"]]) for arrow in record.get("velocity_vectors", []))
        point_sets.append(np.concatenate(points))
    scores = []
    for camera in cameras:
        size = np.asarray(camera["size"])
        visible, occupancy = [], []
        for points in point_sets:
            uv, forward = project(points, camera)
            norm = uv / size
            visible.append(np.mean(forward & (norm >= .025).all(axis=1) & (norm <= .975).all(axis=1)))
            occupancy.append(min(1.0, np.ptp(norm[forward], axis=0).prod()) if forward.any() else 0.0)
        scores.append((min(visible), np.mean(visible), np.mean(occupancy)))
    return max(range(len(scores)), key=scores.__getitem__)


def fit_capture_canvas(records, camera, *, require_forward=False):
    """Use a larger pixel canvas if a rollout leaves the selected capture frame."""
    extent = 0.0
    meshes = {}
    size = np.asarray(camera["size"])
    for record in records:
        for obj in record["objects"]:
            path = obj["mesh"]
            if path not in meshes:
                meshes[path] = trimesh.load(path, force="mesh", process=False).vertices
            vertices = world_points((meshes[path] * obj["scale"]) @ RX.T, obj["pose"])
            uv, forward = project(vertices, camera)
            if require_forward and not forward.all():
                return float("inf")
            if forward.any():
                extent = max(extent, float(np.max(np.abs(uv[forward] / size - .5))))
    return 1.0 if extent < .475 else float(np.ceil((extent * 2 / .94) * 20) / 20)


def annotate_panel(ax, record, camera, image_size, crop):
    """Overlay all solver-active first-step forces or all endpoint body velocities."""
    from matplotlib.colors import to_rgba

    contacts = record.get("contact_vectors", [])
    velocities = record.get("velocity_vectors", [])
    vectors = contacts or velocities
    if not vectors:
        return
    endpoints = np.asarray([[arrow["start"], arrow["end"]] for arrow in vectors])
    uv, forward = project(endpoints.reshape(-1, 3), camera)
    scale = np.asarray(image_size) / camera["size"]
    uv = (uv * scale - np.asarray(crop[:2])).reshape((-1, 2, 2))
    starts = uv[:, 0]
    offsets = uv[:, 1] - starts
    valid = forward.reshape((-1, 2)).all(axis=1)
    span = min(crop[2]-crop[0], crop[3]-crop[1])
    lengths = np.linalg.norm(offsets, axis=1)
    dense_contacts = len(contacts) > 100
    alpha = (float(np.clip(5 / np.sqrt(len(contacts)), .16, .86)) if contacts else .98)
    colors = np.array([
        to_rgba("#d62945" if contact["distance_m"] < -PENETRATION_METRES else "#c77718", alpha)
        for contact in contacts
    ]) if contacts else np.array([to_rgba("#145dd4", alpha)] * len(velocities))
    moving = valid & (lengths > (.25 if contacts else .05))
    min_length = .014 if contacts else .037
    arrow_width = (.003 if len(contacts) > 40 else .006) if contacts else .008
    factor = np.clip(lengths[moving], span*min_length, span*(.17 if contacts else .27)) / lengths[moving]
    offsets[moving] *= factor[:, None]
    ax.quiver(starts[moving, 0], starts[moving, 1], offsets[moving, 0], offsets[moving, 1],
              color=colors[moving], angles="xy", scale_units="xy", scale=1, units="width",
              width=arrow_width,
              edgecolors="white" if len(contacts) < 50 else "none", linewidth=.25,
              headwidth=3.6, headlength=4.5, minlength=.55, zorder=4)
    resting = valid & ~moving
    ax.scatter(starts[resting, 0], starts[resting, 1], s=2 if dense_contacts else (6 if contacts else 17),
               color=colors[resting], edgecolor="none" if contacts else "white", linewidth=.4, zorder=4)


def assemble(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(6, 9, figsize=(18.4, 9.4))
    fig.subplots_adjust(left=.090, right=.994, top=.908, bottom=.077, hspace=.16, wspace=.055)
    subtitles = ["RGB capture", "Initial / forces", "0.75 s / velocity",
                 "Initial / forces", "0.75 s / velocity", "Min. Chamfer / forces",
                 "0.75 s / velocity", "Elite A", "Elite B"]
    for row, case in enumerate(CASES):
        folder = output / case.scene
        evidence = read_json(folder / "panels.json")
        render_manifest = read_json(folder / "rendered/render_manifest.json")
        renders = render_manifest["renders"]
        camera, = render_manifest["framing"]["cameras"]
        images = []
        for render in renders:
            with Image.open(folder/"rendered"/render["image"]) as image:
                images.append(image.convert("RGB"))
        # Frames already share the extended calibrated canvas. Crop a common border
        # where the tabletop and its shadows leave white background.
        bounds = [ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox() for im in images]
        box = (max(0,min(b[0] for b in bounds)-6),max(0,min(b[1] for b in bounds)-6),
               min(images[0].width,max(b[2] for b in bounds)+6),min(images[0].height,max(b[3] for b in bounds)+6))
        with Image.open(evidence["input_image"]) as capture:
            axes[row,0].imshow(capture.convert("RGB"), interpolation="antialiased")
        axes[row,0].set_axis_off()
        labels = [f'View {evidence["camera_index"]+1}']
        for key in ("mv_sam3d", "agent", "ours"):
            stat = evidence[key]
            initial = f'{stat["contact_count"]} contacts'
            if key == "ours":
                initial = f'{evidence["selection"][0]["chamfer_mm2"]:.1f} mm² · {initial}'
            labels.extend((initial, f'v max {stat["maximum_speed_mps"]:.2f} m/s'))
        labels.extend(f'Q = {entry["validation_quality"]:.3f}' for entry in evidence["selection"][1:])
        for col,(ax,image) in enumerate(zip(axes[row,1:],images,strict=True)):
            ax.imshow(image.crop(box), interpolation="antialiased")
            annotate_panel(ax, evidence["records"][col], camera, image.size, box)
            ax.set_xlim(-.5, box[2]-box[0]-.5)
            ax.set_ylim(box[3]-box[1]-.5, -.5)
            ax.set_axis_off()
        for col, ax in enumerate(axes[row]):
            if row == 0:
                ax.set_title(subtitles[col], fontsize=9, pad=8, color="#354453")
            ax.text(.5, -.025, labels[col], transform=ax.transAxes, ha="center", va="top",
                    fontsize=7, color="#47566a")
        y = axes[row,0].get_position().y0+axes[row,0].get_position().height*.52
        fig.text(.013,y+.012,case.family,fontsize=8,weight="bold",color="#54667e",va="center")
        fig.text(.013,y-.013,case.title,fontsize=9,weight="bold",color="#172637",va="center")

    for first,last,title,color in [
        (0,0,"Input","#253747"), (1,2,"MV-SAM3D","#253747"),
        (3,4,"Codex agent","#253747"), (5,8,"Ours · Initial archive","#166268")
    ]:
        left = axes[0,first].get_position().x0
        right = axes[0,last].get_position().x1
        fig.text((left+right)/2,.968,title,ha="center",va="center",fontsize=15,weight="bold",color=color)
        fig.add_artist(plt.Line2D([left,right],[.947,.947],transform=fig.transFigure,lw=1.15,color=color))
    for position, tint, label in [
        (.091,"#d62945","Contact force at penetration >1 mm"),
        (.329,"#c77718","Other initial contact forces"),
        (.539,"#145dd4","Body linear velocity at 0.75 s"),
    ]:
        fig.text(position,.035,"➜",color=tint,fontsize=11,va="center")
        fig.text(position+.013,.035,label,fontsize=8,va="center",color="#324155")
    fig.text(.761,.035,"Arrows scaled for legibility · calibrated views",fontsize=8,va="center",color="#324155")
    for suffix in ("pdf","png"):
        fig.savefig(output/f"initial_archive_comparison.{suffix}",dpi=450,facecolor="white")
    plt.close(fig)
    with Image.open(output / "initial_archive_comparison.png") as full_size:
        preview = full_size.convert("RGB")
        preview.thumbnail((2200, 1400), Image.Resampling.LANCZOS)
        preview.save(output / "preview.jpg", quality=94)
    write_methods(output)


def write_methods(output):
    prose = """# Initial Archive comparison, revised

Each row begins with the RGB frame corresponding to the camera used in its
rendered panels. The panels are rendered with WorldSampler Scene Visualization
using the calibrated capture cameras, a finite square tabletop cube, and
texture materials. A shared padded canvas is used where a rollout extends
beyond the original frame.

**MV-SAM3D.** Raw reconstruction meshes and poses.
**Codex agent.** A 3 mm occlusion-aware refinement of the preliminary
visual hull, with face textures projected from the same calibrated RGB frames
using instance masks and front-facing visibility. Rays are blocked using
the preliminary silhouette meshes. Hidden surfaces remain approximate.
The agent uses neither MV-SAM3D geometry nor measured depth. Its physics
uses CoACD proxies of the refined mesh decimated to at most 900 input faces.

Each method's initial panel has semi-transparent textured objects and
shows every solver-active contact vector measured in the first Newton/MuJoCo
substep. The force contains normal and tangential components, displayed in
the action direction on the second contact geometry. Red indicates penetration
greater than 1 mm and amber denotes the remaining contacts. Arrow lengths
are scaled for legibility. Gravity rollouts start at rest and run for 0.75 s
using the corresponding archive's simulation parameters and enlarged
contact buffers. Blue vectors show the endpoint linear velocity at each
object's center of mass. Dots indicate negligible or foreshortened vectors.

**Ours.** The featured solution minimizes mean per-object symmetric squared
Chamfer distance to the optimized MV-SAM3D pose over the compressed archive.
The two additional textured elites are selected for diversity from the top
third by validation quality. The per-scene JSON records the native force
vectors, body velocities, camera settings and chosen archive IDs.

| Scene | Capture view | Min. Chamfer ID | Elite A ID | Elite B ID |
| --- | ---: | ---: | ---: | ---: |
"""
    for case in CASES:
        data = read_json(output / case.scene / "panels.json")
        ids = [entry["composite_id"] for entry in data["selection"]]
        prose += f'| {case.scene} | {data["camera_index"]+1} | {ids[0]} | {ids[1]} | {ids[2]} |\n'
    (output / "methods.md").write_text(prose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--scene", choices=[case.scene for case in CASES], action="append")
    parser.add_argument("--prepare-agent", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.assemble_only:
        for case in CASES:
            if not args.scene or case.scene in args.scene:
                print(f"[paper figure] {case.scene}", flush=True)
                # Independent CPU preparations can overlap; keep GPU jobs serialized.
                lock = nullcontext(None) if args.prepare_agent else (output / ".gpu.lock").open("a")
                with lock as stream:
                    if stream is not None:
                        fcntl.flock(stream, fcntl.LOCK_EX)
                    prepare_case(case, output / case.scene, args.prepare_agent)
    if not args.prepare_agent and not args.scene:
        assemble(output)


if __name__ == "__main__":
    main()
