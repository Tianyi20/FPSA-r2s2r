"""Executed only by Blender; consumes render_input.json, never imports physics."""
# Shadow threshold adapts BlenderToolbox's Apache-2.0 source by Hsueh-Ti Derek Liu
# (Copyright 2020); see _vendor/blendertoolbox/LICENSE and UPSTREAM.md.
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix, Vector


PALETTE = ((0.18, 0.43, 0.65, 1), (0.82, 0.43, 0.19, 1),
           (0.34, 0.59, 0.43, 1), (0.58, 0.37, 0.64, 1))


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = 0.42
    return mat


def import_mesh(path):
    # Y forward / Z up means no OBJ axis conversion; we apply the saved frame ourselves.
    bpy.ops.wm.obj_import(filepath=path, forward_axis='Y', up_axis='Z')
    objects = [obj for obj in bpy.context.selected_objects if obj.type == 'MESH']
    if not objects:
        raise ValueError(f"No visual mesh in {path}")
    return objects


def transform(spec):
    # Same convention as core.sam3d_local_vertices: pose @ Rx(90°) @ scale.
    return (Matrix(spec["pose"]) @ Matrix.Rotation(math.pi / 2, 4, 'X')
            @ Matrix.Diagonal((*spec["scale"], 1)))


def configure_gpu(scene):
    preferences = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI', 'METAL'):
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
        except (TypeError, ValueError, RuntimeError):
            continue
        devices = [device for device in preferences.devices if device.type == backend]
        if devices:
            for device in preferences.devices:
                device.use = device.type == backend
            scene.cycles.device = 'GPU'
            names = [device.name for device in devices]
            print(f"[scene_visualization] Cycles {backend}: {', '.join(names)}", flush=True)
            return backend, names
    raise RuntimeError('No Cycles GPU device available; check Blender GPU drivers/backends')


def edge_normals(obj):
    """Blender 5.3 background-mode equivalent of the demo's edgeNormals(10)."""
    obj.data.shade_smooth()
    group = bpy.data.node_groups.get('Smooth by Angle')
    if group is None:
        # Load the bundled asset directly; the UI asset operator is asynchronous
        # and can return CANCELLED in background mode.
        assets = Path(bpy.utils.system_resource('DATAFILES')) / 'assets'
        library = assets / 'nodes/geometry_nodes_essentials.blend'
        if not library.is_file():
            library = assets / 'geometry_nodes/smooth_by_angle.blend'
        with bpy.data.libraries.load(str(library)) as (_, target):
            target.node_groups = ['Smooth by Angle']
        group = bpy.data.node_groups['Smooth by Angle']
    for item in group.interface.items_tree:
        if item.name == 'Angle':
            item.default_value = math.radians(10)
        elif item.name == 'Ignore Sharpness':
            item.default_value = True
    smooth = obj.modifiers.new('Smooth by Angle', 'NODES')
    smooth.node_group = group


def shadow_threshold(scene):
    # Adapt BlenderToolbox shadowThreshold(0.05, 'CARDINAL') to the 5.3
    # compositor. Keep alpha until after color management, then composite white.
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = 'RGBA'
    tree = bpy.data.node_groups.new('Demo shadow threshold', 'CompositorNodeTree')
    scene.compositing_node_group = tree
    tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    layers = tree.nodes.new('CompositorNodeRLayers')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color[3] = 0
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.interpolation = 'CARDINAL'
    tree.links.new(layers.outputs['Alpha'], ramp.inputs['Factor'])
    alpha = tree.nodes.new('CompositorNodeSetAlpha')
    alpha.inputs['Type'].default_value = 'Replace Alpha'
    tree.links.new(layers.outputs['Image'], alpha.inputs['Image'])
    tree.links.new(ramp.outputs['Alpha'], alpha.inputs['Alpha'])
    output = tree.nodes.new('NodeGroupOutput')
    tree.links.new(alpha.outputs['Image'], output.inputs['Image'])


def view_direction(azimuth, elevation):
    az, el = math.radians(azimuth), math.radians(elevation)
    return Vector((math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)))


def fit_camera(points, center, directions, aspect):
    """One distance fits every saved pose and view with the demo's 45mm lens."""
    tan_x = 36 / (2 * 45)  # horizontal sensor width / focal length
    tan_y = tan_x / aspect
    distance = 0.01
    for direction in directions:
        rotation = (-direction).to_track_quat('-Z', 'Y')
        right, up = rotation @ Vector((1, 0, 0)), rotation @ Vector((0, 1, 0))
        for point in points:
            offset = point - center
            distance = max(distance, offset.dot(direction) + 1.15 * max(
                abs(offset.dot(right)) / tan_x, abs(offset.dot(up)) / tan_y))
    return distance


def main(job_path, worker=0, workers=1):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _vendor import blendertoolbox as bt

    started = time.perf_counter()
    job = json.loads(job_path.read_text())
    output = job_path.parent
    config = job['config']
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    backend, devices = configure_gpu(scene)
    scene.cycles.samples = config['samples']
    # The upstream demo leaves denoising off to preserve the shadow alpha.
    scene.cycles.use_denoising = False
    scene.cycles.seed = 42
    scene.cycles.max_bounces = 6
    scene.cycles.film_exposure = 1.5
    scene.render.use_persistent_data = True
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 4
    scene.render.resolution_x, scene.render.resolution_y = config['resolution']
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    shadow_threshold(scene)

    templates = {}
    for record in job['scenes']:
        for spec in record['objects']:
            if spec['mesh'] not in templates:
                objects = import_mesh(spec['mesh'])
                templates[spec['mesh']] = objects
                for obj in objects:
                    obj.hide_render = True
    # One framing for ALL geometries/poses, never auto-center individual objects.
    points = [transform(spec) @ Vector(corner)
              for record in job['scenes'] for spec in record['objects']
              for obj in templates[spec['mesh']] for corner in obj.bound_box]
    lower = Vector(tuple(min(p[i] for p in points) for i in range(3)))
    upper = Vector(tuple(max(p[i] for p in points) for i in range(3)))
    center = (lower + upper) / 2
    radius = max((upper - lower).length / 2, 0.01)
    aspect = config['resolution'][0] / config['resolution'][1]
    directions = [view_direction(*view) for view in config['views']]
    camera_distance = fit_camera(points, center, directions, aspect)
    camera = bt.setCamera(center + directions[0] * camera_distance, center, 45)
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.sensor_width = 36
    camera.data.clip_start = 0.001
    camera.data.clip_end = max(100, camera_distance + radius * 4)
    scene.camera = camera
    bt.invisibleGround(location=(center.x, center.y, 0), groundSize=radius * 200, shadowBrightness=0.9)
    bt.setLight_sun((6, -30, -155), 2, 0.3)
    bt.setLight_ambient((0.1, 0.1, 0.1, 1))
    names = sorted({obj['name'] for record in job['scenes'] for obj in record['objects']})
    colors = {name: material(name, PALETTE[i % len(PALETTE)]) for i, name in enumerate(names)}
    blue = None
    styled = {}
    manifest = dict(total_scenes=job['total_scenes'], selected_scenes=len(job['scenes']),
                    renderer='Blender GPU Cycles', backend=backend, devices=devices,
                    edge_normals=dict(angle_degrees=10, subdivision=config['edge_normals_subdivision']),
                    style_source='BlenderToolbox demo_edgeNormals / 7eb69db71844481908aabd554b8394ac4c25f80f',
                    samples=scene.cycles.samples, view_transform=scene.view_settings.view_transform,
                    framing=dict(center=list(center), projection='PERSP', focal_length_mm=45,
                    camera_distance=camera_distance, bounds=[list(lower), list(upper)]), renders=[])
    for index, record in enumerate(job['scenes']):
        if index % workers != worker:
            continue
        for mode in config['render_modes']:
            instances, missing_texture = [], []
            for spec in record['objects']:
                key = spec['mesh'], spec['name'], mode
                if key not in styled:
                    objects = []
                    textured, broken_texture = False, False
                    for template in templates[spec['mesh']]:
                        obj = template.copy()
                        obj.data = template.data.copy()
                        scene.collection.objects.link(obj)
                        objects.append(obj)
                        if mode == 'edgeNormals':
                            obj.data.materials.clear()
                            if blue is None:
                                bt.setMat_singleColor(obj, bt.colorObj(bt.derekBlue, 0.5, 1, 1, 0, 2), 0)
                                blue = obj.active_material
                            else:
                                obj.data.materials.append(blue)
                            edge_normals(obj)
                            if config['edge_normals_subdivision']:
                                bt.subdivision(obj, config['edge_normals_subdivision'])
                            # Evaluate styling once per mesh, then reuse it across poses.
                            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                            mesh = bpy.data.meshes.new_from_object(evaluated)
                            original = obj.data
                            obj.modifiers.clear()
                            obj.data = mesh
                            bpy.data.meshes.remove(original)
                        else:
                            obj.data.shade_smooth()
                            for slot, mat in enumerate(obj.data.materials):
                                if mat and mat.use_nodes:
                                    images = [node.image for node in mat.node_tree.nodes if node.type == 'TEX_IMAGE']
                                    if images and not all(image and (image.packed_file or
                                            Path(bpy.path.abspath(image.filepath)).is_file()) for image in images):
                                        obj.data.materials[slot] = colors[spec['name']]
                                        broken_texture = True
                                    else:
                                        textured |= bool(images)
                            if not obj.data.materials:
                                obj.data.materials.append(colors[spec['name']])
                    styled[key] = objects, mode == 'texture' and (not textured or broken_texture)
                objects, missing = styled[key]
                for obj in objects:
                    obj.matrix_world = transform(spec)
                    obj.hide_render = False
                instances.extend(objects)
                if missing:
                    missing_texture.append(spec['name'])
            for view, direction in enumerate(directions):
                camera.location = center + direction * camera_distance
                camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
                image = f"{record['group']}/scene_{index:05d}_{mode}_view_{view:02d}.png"
                (output / image).parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(output / image)
                bpy.ops.render.render(write_still=True)
                manifest['renders'].append(dict(group=record['group'], scene_index=index, scene_id=record['scene_id'],
                    source_ids=record['source_ids'], mode=mode, view=view,
                    camera_location=list(camera.location), image=image,
                    missing_texture=missing_texture, geometry_keys={s['name']:s['geometry_key'] for s in record['objects']}))
            for obj in instances:
                obj.hide_render = True
        print(f"[scene_visualization] Worker {worker+1}: rendered scene {index+1}/{len(job['scenes'])}", flush=True)
    manifest['worker_seconds'] = time.perf_counter() - started
    (output / f'render_manifest.worker_{worker:03d}.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    main(Path(args[0]), *(int(value) for value in args[1:]))
