from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .schemas import OptimizationPlan, PhysicalSceneGraph


Point = tuple[float, float]
_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_MAX_OBJECT_LABEL_BYTES = 10


@dataclass
class _Instance:
    mask: Image.Image
    center: Point
    label_position: Point


def _truncate_label(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def _short_object_labels(object_ids: list[str]) -> dict[str, str]:
    """Choose compact, unique labels shared by every view of the scene."""
    words = {
        object_id: [
            _truncate_label(word, _MAX_OBJECT_LABEL_BYTES)
            for word in object_id.split("_")
            if word and not word.isdigit()
        ] or [_truncate_label(object_id or "object", _MAX_OBJECT_LABEL_BYTES)]
        for object_id in object_ids
    }
    first_counts = Counter(tokens[0] for tokens in words.values())
    word_counts = Counter(word for tokens in words.values() for word in set(tokens))
    labels = {
        object_id: tokens[0] if first_counts[tokens[0]] == 1 else next(
            (word for word in tokens if word_counts[word] == 1), tokens[0]
        )
        for object_id, tokens in words.items()
    }
    label_counts = Counter(labels.values())
    used_labels = set(labels.values())
    numbers: Counter[str] = Counter()
    for object_id, label in labels.items():
        if label_counts[label] == 1:
            continue
        while True:
            numbers[label] += 1
            suffix = f"_{numbers[label]}"
            candidate = _truncate_label(label, _MAX_OBJECT_LABEL_BYTES - len(suffix)) + suffix
            if candidate not in used_labels:
                labels[object_id] = candidate
                used_labels.add(candidate)
                break
    return labels


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def _fit_node_font(
    draw: ImageDraw.ImageDraw,
    labels_and_widths: list[tuple[str, float]],
    font_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    while font_size > 10:
        font = _font(font_size)
        if all(
            draw.multiline_textbbox((0, 0), label, font=font, spacing=3)[2] <= width - 24
            for label, width in labels_and_widths
        ):
            return font
        font_size -= 1
    return _font(font_size)


def _draw_edge(
    draw: ImageDraw.ImageDraw,
    source: Point,
    target: Point,
    *,
    label: str,
    directed: bool,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    color: tuple[int, int, int, int],
    width: int,
) -> None:
    dx, dy = target[0] - source[0], target[1] - source[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    ux, uy = dx / length, dy / length
    padding = min(36, length / 4)
    start = (source[0] + ux * padding, source[1] + uy * padding)
    end = (target[0] - ux * padding, target[1] - uy * padding)
    draw.line((start, end), fill=color, width=width)

    if directed:
        arrow_size = max(10, width * 4)
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        left = (
            end[0] - arrow_size * math.cos(angle - 0.55),
            end[1] - arrow_size * math.sin(angle - 0.55),
        )
        right = (
            end[0] - arrow_size * math.cos(angle + 0.55),
            end[1] - arrow_size * math.sin(angle + 0.55),
        )
        draw.polygon((end, left, right), fill=color)
    else:
        radius = max(4, width + 1)
        for point in (start, end):
            draw.ellipse(
                (
                    point[0] - radius,
                    point[1] - radius,
                    point[0] + radius,
                    point[1] + radius,
                ),
                fill=color,
            )

    if label:
        midpoint = (
            source[0] + dx * 0.68,
            source[1] + dy * 0.68,
        ) if directed else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        bounds = draw.textbbox((0, 0), label, font=font)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        box = (
            midpoint[0] - text_width / 2 - 5,
            midpoint[1] - text_height / 2 - 4,
            midpoint[0] + text_width / 2 + 5,
            midpoint[1] + text_height / 2 + 4,
        )
        draw.rounded_rectangle(box, radius=5, fill=(8, 12, 20, 225))
        draw.text(
            (midpoint[0] - text_width / 2, midpoint[1] - text_height / 2),
            label,
            font=font,
            fill=(255, 255, 255, 255),
        )


def _draw_node(
    draw: ImageDraw.ImageDraw,
    center: Point,
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    outline: tuple[int, int, int, int],
    width: int,
) -> None:
    bounds = draw.multiline_textbbox(
        (0, 0), text, font=font, spacing=3, align="center"
    )
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    box = (
        center[0] - text_width / 2 - 9,
        center[1] - text_height / 2 - 7,
        center[0] + text_width / 2 + 9,
        center[1] + text_height / 2 + 7,
    )
    draw.rounded_rectangle(
        box,
        radius=8,
        fill=(8, 12, 20, 220),
        outline=outline,
        width=width,
    )
    draw.multiline_text(
        (center[0], center[1] - text_height / 2),
        text,
        font=font,
        fill=(255, 255, 255, 255),
        anchor="ma",
        spacing=3,
        align="center",
    )


def _load_instances(
    dataset_dir: Path,
    image_path: Path,
    object_ids: list[str],
    image_size: tuple[int, int],
) -> dict[str, _Instance]:
    instances: dict[str, _Instance] = {}
    for object_id in object_ids:
        mask_path = dataset_dir / object_id / f"{image_path.stem}.png"
        with Image.open(mask_path) as mask_image:
            if mask_image.size != image_size:
                raise ValueError(
                    f"Mask size {mask_image.size} does not match RGB size "
                    f"{image_size}: {mask_path}"
                )
            mask = (
                mask_image.getchannel("A")
                if "A" in mask_image.getbands()
                else mask_image.convert("L")
            )
            mask = mask.point(lambda value: 255 if value else 0)
        bounds = mask.getbbox()
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        center = ((left + right) / 2, (top + bottom) / 2)
        instances[object_id] = _Instance(
            mask=mask,
            center=center,
            label_position=(center[0], max(22, top - 14)),
        )
    return instances


def _overlay_masks(
    rgb: Image.Image,
    instances: dict[str, _Instance],
    instance_colors: dict[str, list[int]],
) -> Image.Image:
    canvas = rgb.convert("RGBA")
    for object_id, instance in instances.items():
        color = tuple(instance_colors[object_id])
        layer = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
        layer.paste(color + (70,), mask=instance.mask)
        canvas = Image.alpha_composite(canvas, layer)
    return canvas


def _physical_positions(
    scene_graph: PhysicalSceneGraph,
    image_size: tuple[int, int],
) -> dict[str, Point]:
    levels = {root: 0 for root in scene_graph.root_nodes}
    outgoing: dict[str, list[str]] = {}
    for relation in scene_graph.relations:
        if relation.directed:
            outgoing.setdefault(relation.source, []).append(relation.target)

    queue = deque(scene_graph.root_nodes)
    while queue:
        source = queue.popleft()
        for target in outgoing.get(source, []):
            if target not in levels:
                levels[target] = levels[source] + 1
                queue.append(target)

    fallback_level = max(levels.values(), default=0) + 1
    for object_id in scene_graph.objects:
        levels.setdefault(object_id, fallback_level)

    nodes_by_level: dict[int, list[str]] = {}
    for node, level in levels.items():
        nodes_by_level.setdefault(level, []).append(node)

    max_level = max(nodes_by_level, default=0)
    scale = max(1.0, image_size[0] / 1280)
    vertical_gap = min(
        150 * scale,
        (image_size[1] - 80 * scale) / max(1, max_level),
    )
    bottom = image_size[1] - 35 * scale
    positions: dict[str, Point] = {}
    for level, nodes in nodes_by_level.items():
        ordered = sorted(nodes)
        for index, node in enumerate(ordered):
            positions[node] = (
                image_size[0] * (index + 0.5) / len(ordered),
                bottom - level * vertical_gap,
            )
    return positions


def _draw_physical_graph(
    canvas: Image.Image,
    scene_graph: PhysicalSceneGraph,
    positions: dict[str, Point],
    instance_colors: dict[str, list[int]],
    object_labels: dict[str, str],
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(1.0, canvas.width / 1280)
    row_counts = Counter(y for _, y in positions.values())
    node_font = _fit_node_font(draw, [
        (object_labels.get(node, node), canvas.width / row_counts[y])
        for node, (_, y) in positions.items()
    ], round(20 * scale))
    widest_row = max(row_counts.values(), default=1)
    edge_font = _font(max(10, min(round(16 * scale), canvas.width // widest_row // 8)))
    edge_width = max(4, round(6 * scale))
    node_width = max(2, round(2 * scale))

    for relation in scene_graph.relations:
        color = (
            (255, 176, 64, 255)
            if relation.relation == "touch"
            else (76, 201, 240, 255)
        )
        _draw_edge(
            draw,
            positions[relation.source],
            positions[relation.target],
            label=f"{relation.relation} {relation.confidence:.2f}",
            directed=relation.directed,
            font=edge_font,
            color=color,
            width=edge_width,
        )

    for root in scene_graph.root_nodes:
        _draw_node(
            draw,
            positions[root],
            root,
            font=node_font,
            outline=(210, 218, 230, 255),
            width=node_width,
        )
    for object_id in scene_graph.objects:
        _draw_node(
            draw,
            positions[object_id],
            object_labels[object_id],
            font=node_font,
            outline=tuple(instance_colors[object_id]) + (255,),
            width=node_width,
        )


def _annotate_physical_scene(
    rgb: Image.Image,
    instances: dict[str, _Instance],
    scene_graph: PhysicalSceneGraph,
    instance_colors: dict[str, list[int]],
    object_labels: dict[str, str],
) -> Image.Image:
    canvas = _overlay_masks(rgb, instances, instance_colors)
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(0.8, rgb.width / 1280)
    node_font = _font(round(22 * scale))
    edge_font = _font(round(16 * scale))
    edge_width = max(4, round(6 * scale))
    node_width = max(2, round(2 * scale))
    positions = {name: item.center for name, item in instances.items()}
    for index, root in enumerate(scene_graph.root_nodes):
        positions[root] = (
            rgb.width * (index + 1) / (len(scene_graph.root_nodes) + 1),
            rgb.height - 28 * scale,
        )

    for relation in scene_graph.relations:
        if relation.source not in positions or relation.target not in positions:
            continue
        color = (
            (255, 176, 64, 245)
            if relation.relation == "touch"
            else (76, 201, 240, 245)
        )
        _draw_edge(
            draw,
            positions[relation.source],
            positions[relation.target],
            label="",
            directed=relation.directed,
            font=edge_font,
            color=color,
            width=edge_width,
        )

    for root in scene_graph.root_nodes:
        _draw_node(
            draw,
            positions[root],
            root,
            font=node_font,
            outline=(210, 218, 230, 255),
            width=node_width,
        )
    for object_id, instance in instances.items():
        _draw_node(
            draw,
            instance.label_position,
            object_labels[object_id],
            font=node_font,
            outline=tuple(instance_colors[object_id]) + (255,),
            width=node_width,
        )
    return canvas


def _optimization_dependencies(plan: OptimizationPlan) -> list[tuple[int, int]]:
    """Return dependencies between optimization steps, excluding fixed roots."""
    unit_indices = {
        members[0] if len(members) == 1 else "joint:" + "+".join(sorted(members)): index
        for index, members in enumerate(plan.optimization_order)
    }
    return [
        (unit_indices[parent], index)
        for index, step in enumerate(plan.steps)
        for parent in step.conditioned_on
        if parent in unit_indices
    ]


def _draw_optimization_graph(
    canvas: Image.Image,
    optimization_plan: OptimizationPlan,
    object_labels: dict[str, str],
) -> None:
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(1.0, canvas.width / 1280)
    edge_width = max(4, round(6 * scale))
    node_width = max(2, round(2 * scale))
    units = optimization_plan.optimization_order
    dependencies = _optimization_dependencies(optimization_plan)
    levels: list[int] = []
    for index in range(len(units)):
        levels.append(max(
            (levels[source] + 1 for source, target in dependencies if target == index),
            default=0,
        ))
    rows: dict[int, list[int]] = {}
    for index, level in enumerate(levels):
        rows.setdefault(level, []).append(index)
    positions: dict[int, Point] = {}
    for level, row in rows.items():
        if level:
            row.sort(key=lambda index: sum(
                positions[source][0] for source, target in dependencies if target == index
            ) / sum(target == index for _, target in dependencies))
        for column, index in enumerate(row):
            positions[index] = (
                canvas.width * (column + 0.5) / len(row),
                canvas.height * (level + 0.5) / len(rows),
            )
    labels = [
        f"{index + 1}  JOINT\n" + "\n".join(object_labels[member] for member in members)
        if len(members) > 1 else f"{index + 1}  {object_labels[members[0]]}"
        for index, members in enumerate(units)
    ]
    node_font = _fit_node_font(draw, [
        (label, canvas.width / len(rows[levels[index]]))
        for index, label in enumerate(labels)
    ], round(20 * scale))

    for source, target in dependencies:
        _draw_edge(
            draw,
            positions[source],
            positions[target],
            label="",
            directed=True,
            font=node_font,
            color=(76, 201, 240, 255),
            width=edge_width,
        )
    for index, members in enumerate(units):
        is_joint = len(members) > 1
        _draw_node(
            draw,
            positions[index],
            labels[index],
            font=node_font,
            outline=(255, 176, 64, 255)
            if is_joint
            else (76, 201, 240, 255),
            width=node_width,
        )


def _annotate_optimization_scene(
    rgb: Image.Image,
    instances: dict[str, _Instance],
    optimization_plan: OptimizationPlan,
    instance_colors: dict[str, list[int]],
    object_labels: dict[str, str],
) -> Image.Image:
    canvas = _overlay_masks(rgb, instances, instance_colors)
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(0.8, rgb.width / 1280)
    node_font = _font(round(22 * scale))
    edge_font = _font(round(16 * scale))
    edge_width = max(4, round(6 * scale))
    node_width = max(2, round(2 * scale))

    units = optimization_plan.optimization_order
    visible_units = [
        [name for name in members if name in instances] for members in units
    ]
    unit_centers = {
        index: (
            sum(instances[name].center[0] for name in members) / len(members),
            sum(instances[name].center[1] for name in members) / len(members),
        )
        for index, members in enumerate(visible_units)
        if members
    }
    for source, target in _optimization_dependencies(optimization_plan):
        if source not in unit_centers or target not in unit_centers:
            continue
        _draw_edge(
            draw,
            unit_centers[source],
            unit_centers[target],
            label="",
            directed=True,
            font=edge_font,
            color=(76, 201, 240, 245),
            width=edge_width,
        )

    for step, (members, visible_members) in enumerate(zip(units, visible_units), start=1):
        is_joint = len(members) > 1
        if len(visible_members) > 1:
            anchor = instances[visible_members[0]].center
            for member in visible_members[1:]:
                _draw_edge(
                    draw,
                    anchor,
                    instances[member].center,
                    label="",
                    directed=False,
                    font=edge_font,
                    color=(255, 176, 64, 245),
                    width=edge_width,
                )
        for member in visible_members:
            text = f"{step}J  {object_labels[member]}" if is_joint else f"{step}  {object_labels[member]}"
            _draw_node(
                draw,
                instances[member].label_position,
                text,
                font=node_font,
                outline=(255, 176, 64, 255)
                if is_joint
                else tuple(instance_colors[member]) + (255,),
                width=node_width,
            )
    return canvas


def _graph_panel(size: tuple[int, int]) -> Image.Image:
    panel = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(panel, "RGBA").rounded_rectangle(
        (0, 0, size[0] - 1, size[1] - 1),
        radius=16,
        fill=(14, 18, 24, 218),
        outline=(92, 104, 120, 230),
        width=2,
    )
    return panel


def _place_graph(
    scene: Image.Image,
    graph: Image.Image,
    instances: dict[str, _Instance],
) -> Image.Image:
    margin = 16
    width, height = scene.size
    panel_width, panel_height = graph.size
    candidates = [
        (width - panel_width - margin, height - panel_height - margin),
        (width - panel_width - margin, margin),
        (margin, height - panel_height - margin),
        (margin, margin),
    ]
    combined_mask = Image.new("L", scene.size, 0)
    avoid_draw = ImageDraw.Draw(combined_mask)
    padding = max(20, round(min(scene.size) * 0.035))
    for instance in instances.values():
        combined_mask.paste(255, mask=instance.mask)
        bounds = instance.mask.getbbox()
        if bounds is not None:
            left, top, right, bottom = bounds
            avoid_draw.rectangle(
                (
                    max(0, left - padding),
                    max(0, top - padding),
                    min(width, right + padding),
                    min(height, bottom + padding),
                ),
                fill=255,
            )
        label_x, label_y = instance.label_position
        avoid_draw.rectangle(
            (
                max(0, label_x - 160),
                max(0, label_y - 34),
                min(width, label_x + 160),
                min(height, label_y + 34),
            ),
            fill=255,
        )

    def overlap(position: tuple[int, int]) -> int:
        left, top = position
        crop = combined_mask.crop(
            (left, top, left + panel_width, top + panel_height)
        )
        return crop.histogram()[255]

    position = min(candidates, key=overlap)
    canvas = scene.convert("RGBA")
    canvas.alpha_composite(graph, dest=position)
    return canvas.convert("RGB")


def render_scene_graph_visualizations(
    *,
    dataset_dir: Path,
    image_paths: list[Path],
    scene_graph: PhysicalSceneGraph,
    optimization_plan: OptimizationPlan,
    instance_colors: dict[str, list[int]],
    output_dir: Path,
) -> dict[str, list[Path]]:
    """Render mask-grounded annotations with an automatically placed graph."""
    physical_dir = output_dir / "physical_dependency"
    optimization_dir = output_dir / "optimization_order"
    physical_dir.mkdir(parents=True, exist_ok=True)
    optimization_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"physical_dependency": [], "optimization_order": []}
    object_labels = _short_object_labels(scene_graph.objects)

    for image_path in image_paths:
        with Image.open(image_path) as image:
            rgb = image.convert("RGB")
        instances = _load_instances(
            dataset_dir,
            image_path,
            scene_graph.objects,
            rgb.size,
        )
        margin = 16
        panel_size = (
            min(max(460, round(rgb.width * 0.42)), rgb.width - 2 * margin),
            min(max(340, round(rgb.height * 0.46)), rgb.height - 2 * margin),
        )

        physical_scene = _annotate_physical_scene(
            rgb,
            instances,
            scene_graph,
            instance_colors,
            object_labels,
        )
        physical_graph = _graph_panel(panel_size)
        _draw_physical_graph(
            physical_graph,
            scene_graph,
            _physical_positions(scene_graph, panel_size),
            instance_colors,
            object_labels,
        )

        optimization_scene = _annotate_optimization_scene(
            rgb,
            instances,
            optimization_plan,
            instance_colors,
            object_labels,
        )
        optimization_graph = _graph_panel(panel_size)
        _draw_optimization_graph(optimization_graph, optimization_plan, object_labels)

        physical_path = physical_dir / f"{image_path.stem}.png"
        optimization_path = optimization_dir / f"{image_path.stem}.png"
        _place_graph(physical_scene, physical_graph, instances).save(physical_path)
        _place_graph(optimization_scene, optimization_graph, instances).save(
            optimization_path
        )
        outputs["physical_dependency"].append(physical_path)
        outputs["optimization_order"].append(optimization_path)

    return outputs
