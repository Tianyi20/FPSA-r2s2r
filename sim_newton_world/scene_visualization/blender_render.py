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
    uses_group_output = hasattr(scene, 'compositing_node_group')
    if uses_group_output:
        tree = bpy.data.node_groups.new('Demo shadow threshold', 'CompositorNodeTree')
        scene.compositing_node_group = tree
        tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    else:
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
    layers = tree.nodes.new('CompositorNodeRLayers')
    ramp = tree.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color[3] = 0
    ramp.color_ramp.elements[0].position = 0.05
    ramp.color_ramp.interpolation = 'CARDINAL'
    tree.links.new(layers.outputs['Alpha'], ramp.inputs[0])
    alpha = tree.nodes.new('CompositorNodeSetAlpha')
    if uses_group_output:
        alpha.inputs['Type'].default_value = 'Replace Alpha'
    else:
        alpha.mode = 'REPLACE_ALPHA'
    tree.links.new(layers.outputs['Image'], alpha.inputs['Image'])
    tree.links.new(ramp.outputs['Alpha'], alpha.inputs['Alpha'])
    output = tree.nodes.new('NodeGroupOutput' if uses_group_output else 'CompositorNodeComposite')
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


def apply_capture_camera(scene, camera, calibration):
    """Match OpenCV pixel centers and axes in Blender's perspective camera."""
    width, height = calibration['size']
    intrinsic = calibration['intrinsic']
    fx, fy = intrinsic[0][0], intrinsic[1][1]
    cx, cy = intrinsic[0][2] + 0.5, intrinsic[1][2] + 0.5
    scale_x = scene.render.resolution_x / width
    scale_y = scene.render.resolution_y / height
    fx, fy, cx, cy = fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y
    w, h = scene.render.resolution_x, scene.render.resolution_y
    ratio = fx / fy
    scene.render.pixel_aspect_x = max(1.0, 1.0 / ratio)
    scene.render.pixel_aspect_y = max(1.0, ratio)
    camera.data.lens = camera.data.sensor_width * fx / w
    camera.data.shift_x = (w / 2 - cx) / w
    camera.data.shift_y = (cy - h / 2) * ratio / w
    camera.matrix_world = Matrix(calibration['camera_to_world']) @ Matrix.Diagonal((1, -1, -1, 1))


def soft_sun(scene, name, strength, angle):
    lamp = bpy.data.lights.new(name, 'SUN')
    lamp.energy = strength
    lamp.angle = math.radians(angle)
    light = bpy.data.objects.new(name, lamp)
    scene.collection.objects.link(light)
    return light


def orient_fill_lights(lights, toward_camera):
    up = Vector((0, 0, 1))
    front = Vector((toward_camera.x, toward_camera.y, 0))
    if front.length < 1e-6:
        front = Vector((0, -1, 0))
    front.normalize()
    right = up.cross(front)
    key = .65 * front - .45 * right + .74 * up
    fill = .80 * front + .60 * right + .42 * up
    for light, source in zip(lights, (key, fill)):
        light.rotation_euler = (-source).to_track_quat('-Z', 'Y').to_euler()


def contact_annotations(record):
    """Create enlarged diagnostic glyphs; saved meshes and poses stay intact."""
    objects = []
    if path := record.get('penetration_mesh'):
        red = material('Interpenetration', (0.80, 0.004, 0.012, 1.0))
        shader = red.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Emission Color'].default_value = (0.68, 0.005, 0.012, 1.0)
        shader.inputs['Emission Strength'].default_value = 0.65
        for patch in import_mesh(path):
            patch.data.materials.clear()
            patch.data.materials.append(red)
            patch.data.shade_smooth()
            patch.visible_shadow = False
            objects.append(patch)
    if record.get('penetration_sites'):
        red = material('Interpenetration', (0.95, 0.015, 0.018, 1.0))
        for site in record['penetration_sites']:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=12, ring_count=8, radius=site['radius'], location=site['position']
            )
            marker = bpy.context.object
            marker.data.materials.append(red)
            objects.append(marker)
    if record.get('force_arrows'):
        orange = material('Contact normal force', (1.0, 0.20, 0.015, 1.0))
        for arrow in record['force_arrows']:
            start, end = Vector(arrow['start']), Vector(arrow['end'])
            direction = end - start
            head = direction.length * 0.26
            width = direction.length * 0.043
            axis = direction.normalized()
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=16, radius=width, depth=direction.length-head,
                location=(start + end - head * axis) / 2,
            )
            shaft = bpy.context.object
            bpy.ops.mesh.primitive_cone_add(
                vertices=16, radius1=2.4 * width, depth=head, location=end-head*axis/2,
            )
            cone = bpy.context.object
            for part in (shaft, cone):
                part.rotation_euler = axis.to_track_quat('Z', 'Y').to_euler()
                part.data.materials.append(orange)
                objects.append(part)
    return objects


def surface_penetration_mask(tree, blocks):
    """Evaluate continuous contact blocks on the shaded mesh surface."""
    position = tree.nodes.new('ShaderNodeNewGeometry').outputs['Position']

    def math_socket(operation, first, second=None):
        node = tree.nodes.new('ShaderNodeMath')
        node.operation = operation
        tree.links.new(first, node.inputs[0])
        if second is not None:
            tree.links.new(second, node.inputs[1])
        return node.outputs[0]

    masks = []
    for block in blocks:
        relative = tree.nodes.new('ShaderNodeVectorMath')
        relative.operation = 'SUBTRACT'
        tree.links.new(position, relative.inputs[0])
        relative.inputs[1].default_value = block['center']
        axes = []
        for axis in block['scaled_axes']:
            dot = tree.nodes.new('ShaderNodeVectorMath')
            dot.operation = 'DOT_PRODUCT'
            tree.links.new(relative.outputs['Vector'], dot.inputs[0])
            dot.inputs[1].default_value = axis
            axes.append(math_socket('ABSOLUTE', dot.outputs['Value']))
        distance = math_socket('MAXIMUM', math_socket('MAXIMUM', axes[0], axes[1]), axes[2])
        edge = tree.nodes.new('ShaderNodeMapRange')
        edge.interpolation_type = 'SMOOTHSTEP'
        edge.inputs['From Min'].default_value = .76
        edge.inputs['To Min'].default_value = .88
        edge.inputs['To Max'].default_value = 0
        tree.links.new(distance, edge.inputs['Value'])
        masks.append(edge.outputs['Result'])
    mask, *rest = masks
    for component in rest:
        mask = math_socket('MAXIMUM', mask, component)
    return mask


def transparent_material(original, opacity, blocks):
    material = original.copy()
    material.use_nodes = True
    tree = material.node_tree
    output = next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output)
    surface = output.inputs["Surface"]
    link, = surface.links
    shader = link.from_socket
    tree.links.remove(link)
    if blocks:
        red = tree.nodes.new('ShaderNodeBsdfPrincipled')
        red.inputs['Base Color'].default_value = (.68, .006, .012, 1)
        red.inputs['Roughness'].default_value = .47
        red.inputs['Emission Color'].default_value = (.55, .004, .009, 1)
        red.inputs['Emission Strength'].default_value = .15
        tint = tree.nodes.new('ShaderNodeMixShader')
        tree.links.new(surface_penetration_mask(tree, blocks), tint.inputs[0])
        tree.links.new(shader, tint.inputs[1])
        tree.links.new(red.outputs[0], tint.inputs[2])
        shader = tint.outputs[0]
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    mixture = tree.nodes.new("ShaderNodeMixShader")
    mixture.inputs[0].default_value = opacity
    tree.links.new(transparent.outputs[0], mixture.inputs[1])
    tree.links.new(shader, mixture.inputs[2])
    tree.links.new(mixture.outputs[0], surface)
    return material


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
    capture_cameras = job.get('cameras', [])
    camera_distance = fit_camera(points, center, directions, aspect)
    camera = bt.setCamera(center + directions[0] * camera_distance, center, 45)
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.sensor_width = 36
    camera.data.clip_start = 0.001
    camera.data.clip_end = max(100, camera_distance + radius * 4)
    scene.camera = camera
    ground = next((record['ground_box'] for record in job['scenes'] if 'ground_box' in record), None)
    floor = None
    if ground:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=ground['center'])
        floor = bpy.context.object
        floor.name = 'Tabletop mesh'
        floor.dimensions = ground['size']
        floor.data.materials.append(material('Tabletop', (0.61, 0.65, 0.70, 1)))
    else:
        bt.invisibleGround(location=(center.x, center.y, 0), groundSize=radius * 200, shadowBrightness=0.9)
    lighting = config.get('lighting', 'default')
    lights = None
    if lighting == 'camera_soft':
        lights = (soft_sun(scene, 'Soft key', 2.8, 22), soft_sun(scene, 'Soft fill', .75, 34))
        bt.setLight_ambient((.28, .28, .28, 1))
    else:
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
                    samples=scene.cycles.samples, view_transform=scene.view_settings.view_transform, lighting=lighting,
                    framing=dict(center=list(center), projection='PERSP', focal_length_mm=45,
                    camera_distance=camera_distance, bounds=[list(lower), list(upper)]), renders=[])
    if capture_cameras:
        manifest['framing'] = dict(projection='dataset_pinhole', cameras=capture_cameras)
    for index, record in enumerate(job['scenes']):
        if index % workers != worker:
            continue
        if floor is not None:
            bounds = record.get('ground_box', ground)
            floor.location = bounds['center']
            floor.dimensions = bounds['size']
        annotations = contact_annotations(record)
        opacity = record.get('object_opacity', 1.0)
        for mode in config['render_modes']:
            instances, missing_texture = [], []
            for spec in record['objects']:
                blocks = record.get('surface_penetrations', {}).get(spec['name'], [])
                key = spec['mesh'], spec['name'], mode, opacity, index if blocks else None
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
                        if opacity < 1.0:
                            for slot, mat in enumerate(obj.data.materials):
                                source_material = mat or colors[spec['name']]
                                obj.data.materials[slot] = transparent_material(source_material, opacity, blocks)
                    styled[key] = objects, mode == 'texture' and (not textured or broken_texture)
                objects, missing = styled[key]
                for obj in objects:
                    obj.matrix_world = transform(spec)
                    obj.hide_render = False
                instances.extend(objects)
                if missing:
                    missing_texture.append(spec['name'])
            for view, direction in enumerate(capture_cameras or directions):
                override = record.get('camera_override')
                if capture_cameras:
                    calibration = override or direction
                    apply_capture_camera(scene, camera, calibration)
                    toward_camera = -Matrix(calibration['camera_to_world']).to_3x3().col[2]
                else:
                    camera.location = center + direction * camera_distance
                    camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
                    toward_camera = direction
                if lights is not None:
                    orient_fill_lights(lights, toward_camera)
                image = f"{record['group']}/scene_{index:05d}_{mode}_view_{view:02d}.png"
                (output / image).parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(output / image)
                bpy.ops.render.render(write_still=True)
                manifest['renders'].append(dict(group=record['group'], scene_index=index, scene_id=record['scene_id'],
                    source_ids=record['source_ids'], mode=mode, view=view,
                    camera_location=list(camera.location), image=image,
                    camera_override=override,
                    missing_texture=missing_texture, geometry_keys={s['name']:s['geometry_key'] for s in record['objects']}))
            for obj in instances:
                obj.hide_render = True
        for obj in annotations:
            bpy.data.objects.remove(obj, do_unlink=True)
        print(f"[scene_visualization] Worker {worker+1}: rendered scene {index+1}/{len(job['scenes'])}", flush=True)
    manifest['worker_seconds'] = time.perf_counter() - started
    (output / f'render_manifest.worker_{worker:03d}.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    main(Path(args[0]), *(int(value) for value in args[1:]))
