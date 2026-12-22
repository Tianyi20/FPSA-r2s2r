from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from PIL import Image, ImageChops, ImageFilter

from .physics_ordering import (
    compute_physics_optimization_order,
    construct_joint_nodes,
    contract_graph,
)
from .prompts import (
    inventory_prompt,
    physical_dependency_prompt,
)
from .schemas import (
    InventoryObject,
    ObjectInventory,
    PhysicalSceneGraph,
    normalize_root_directions,
)
from .visualization import render_scene_graph_visualizations


def _sorted_images(images_dir: Path) -> list[Path]:
    images = list(images_dir.glob("*.png")) + list(images_dir.glob("*.jpg"))
    return sorted(
        images,
        key=lambda path: (
            int(path.stem) if path.stem.isdigit() else 10**9,
            path.name,
        ),
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


_INSTANCE_PALETTE = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 128, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 0, 255),
    (0, 128, 0),
    (255, 192, 203),
    (128, 64, 0),
    (255, 255, 255),
    (128, 255, 128),
    (128, 0, 0),
    (128, 128, 128),
]


def _prepare_inventory_inputs(
    dataset_dir: Path,
    image_paths: list[Path],
    object_ids: list[str],
    output_dir: Path,
    *,
    ambiguous_mask_dir: Path | None = None,
) -> dict[str, tuple[list[Path], list[str]]]:
    """Create one RGB-preserving highlighted view set per object."""
    inventory_inputs: dict[str, tuple[list[Path], list[str]]] = {}
    for object_id in object_ids:
        object_output_dir = output_dir / object_id
        object_output_dir.mkdir(parents=True, exist_ok=True)
        highlighted_paths: list[Path] = []
        image_labels: list[str] = []
        for view_index, image_path in enumerate(image_paths, start=1):
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
            mask_path = dataset_dir / object_id / f"{image_path.stem}.png"
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing mask for {object_id!r}, view {image_path.stem}: "
                    f"{mask_path}"
                )
            with Image.open(mask_path) as mask_image:
                if mask_image.size != rgb.size:
                    raise ValueError(
                        f"Mask size {mask_image.size} does not match RGB size "
                        f"{rgb.size}: {mask_path}"
                    )
                mask = (
                    mask_image.getchannel("A")
                    if "A" in mask_image.getbands()
                    else mask_image.convert("L")
                )
                mask = mask.point(lambda value: 255 if value else 0)
            if ambiguous_mask_dir is not None:
                with Image.open(ambiguous_mask_dir / f"{image_path.stem}.png") as ambiguous:
                    mask = ImageChops.subtract(mask, ambiguous)

            highlighted = Image.blend(
                Image.new("RGB", rgb.size, (0, 0, 0)),
                rgb,
                0.15,
            )
            if mask.getbbox() is not None:
                expanded = mask.filter(ImageFilter.MaxFilter(9))
                exterior_outline = ImageChops.subtract(expanded, mask)
                highlighted.paste((255, 255, 255), mask=exterior_outline)
                # Paste this last so every object pixel remains exact source RGB.
                highlighted.paste(rgb, mask=mask)

            highlighted_path = object_output_dir / f"{image_path.stem}.png"
            highlighted.save(highlighted_path)
            highlighted_paths.append(highlighted_path)
            image_labels.append(
                f"RGB-preserving highlight for object {object_id!r}, "
                f"view_{view_index}; object pixels are original RGB, the "
                "background is dimmed, and the white exterior outline is an "
                "annotation"
            )
        inventory_inputs[object_id] = (highlighted_paths, image_labels)
    return inventory_inputs


def _prepare_visual_inputs(
    dataset_dir: Path,
    image_paths: list[Path],
    object_ids: list[str],
    output_dir: Path,
    *,
    ambiguous_mask_dir: Path | None = None,
) -> tuple[list[Path], list[str], list[Path], dict[str, list[int]]]:
    if len(object_ids) > len(_INSTANCE_PALETTE):
        raise ValueError(
            f"The palette supports at most {len(_INSTANCE_PALETTE)} objects"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if ambiguous_mask_dir is not None:
        ambiguous_mask_dir.mkdir(parents=True, exist_ok=True)
    instance_colors = {
        object_id: list(_INSTANCE_PALETTE[index])
        for index, object_id in enumerate(object_ids)
    }
    visual_inputs: list[Path] = []
    image_labels: list[str] = []
    segmentation_paths: list[Path] = []
    color_mapping = json.dumps(instance_colors, ensure_ascii=False)

    for view_index, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as rgb:
            size = rgb.size
        visual_inputs.append(image_path)
        image_labels.append(f"Original RGB scene image for view_{view_index}")
        segmentation = Image.new("RGB", size, (0, 0, 0))
        occupied = Image.new("L", size, 0)
        ambiguous = Image.new("L", size, 0)
        for object_id in object_ids:
            mask_path = dataset_dir / object_id / f"{image_path.stem}.png"
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Missing mask for {object_id!r}, view {image_path.stem}: "
                    f"{mask_path}"
                )
            with Image.open(mask_path) as mask_image:
                if mask_image.size != size:
                    raise ValueError(
                        f"Mask size {mask_image.size} does not match RGB size "
                        f"{size}: {mask_path}"
                    )
                mask = (
                    mask_image.getchannel("A")
                    if "A" in mask_image.getbands()
                    else mask_image.convert("L")
                )
                mask = mask.point(lambda value: 255 if value else 0)
            overlap = ImageChops.multiply(occupied, mask)
            if overlap.getbbox() is not None:
                if ambiguous_mask_dir is None:
                    raise ValueError(
                        f"Overlapping instance masks in view {image_path.stem}: "
                        f"{object_id!r} overlaps an earlier object"
                    )
                ambiguous = ImageChops.lighter(ambiguous, overlap)
            segmentation.paste(tuple(instance_colors[object_id]), mask=mask)
            occupied = ImageChops.lighter(occupied, mask)

        if ambiguous_mask_dir is not None:
            segmentation.paste((0, 0, 0), mask=ambiguous)
            ambiguous.save(ambiguous_mask_dir / f"{image_path.stem}.png")
        segmentation_path = output_dir / f"{image_path.stem}.png"
        segmentation.save(segmentation_path)
        segmentation_paths.append(segmentation_path)
        visual_inputs.append(segmentation_path)
        image_labels.append(
            f"Color instance-segmentation image for view_{view_index}; "
            f"flat RGB mapping: {color_mapping}; black is background"
        )

    return visual_inputs, image_labels, segmentation_paths, instance_colors


def _bounded_view_schema(
    schema: dict[str, Any],
    definition: str,
    field: str,
    view_count: int,
) -> dict[str, Any]:
    items = schema["$defs"][definition]["properties"][field]["items"]
    items.update({"minimum": 1, "maximum": view_count})
    array_schema = schema["$defs"][definition]["properties"][field]
    array_schema["maxItems"] = view_count
    return schema


def _inventory_description_schema(view_count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "description": {"type": "string", "minLength": 1},
            "visible_in_views": {
                "type": "array",
                "items": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": view_count,
                },
                "maxItems": view_count,
            },
            "cross_view_identity_confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
        "required": [
            "description",
            "visible_in_views",
            "cross_view_identity_confidence",
        ],
        "additionalProperties": False,
    }


class VisionBackend(Protocol):
    model_id: str

    def generate_json(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        max_new_tokens: int,
        json_schema: dict[str, Any],
        image_labels: list[str] | None = None,
    ) -> dict[str, Any]: ...


def run_pipeline(
    *,
    client: VisionBackend,
    dataset_dir: Path,
    object_ids: list[str],
    max_new_tokens: int = 2048,
    backend: str = "qwen",
    ignore_overlapping_masks: bool = False,
) -> Path:
    image_paths = _sorted_images(dataset_dir / "images")
    if not image_paths:
        raise FileNotFoundError(f"No RGB images found in {dataset_dir / 'images'}")

    artifacts_dir = dataset_dir / f"scene_graph_artifacts_{backend}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ambiguous_mask_dir = (
        artifacts_dir / "ambiguous_mask_pixels" if ignore_overlapping_masks else None
    )
    visual_inputs, image_labels, segmentation_paths, instance_colors = (
        _prepare_visual_inputs(
            dataset_dir,
            image_paths,
            object_ids,
            artifacts_dir / "colored_segmentations",
            ambiguous_mask_dir=ambiguous_mask_dir,
        )
    )
    inventory_inputs = _prepare_inventory_inputs(
        dataset_dir,
        image_paths,
        object_ids,
        artifacts_dir / "inventory_highlights",
        ambiguous_mask_dir=ambiguous_mask_dir,
    )
    scene_id = dataset_dir.name

    inventory_objects = []
    for object_id in object_ids:
        print(f"Inventory: {object_id}", flush=True)
        highlighted_paths, highlighted_labels = inventory_inputs[object_id]
        inventory_payload = client.generate_json(
            inventory_prompt(object_id, len(image_paths)),
            highlighted_paths,
            max_new_tokens=max_new_tokens,
            json_schema=_inventory_description_schema(len(image_paths)),
            image_labels=highlighted_labels,
        )
        inventory_objects.append(
            InventoryObject.model_validate(
                {
                    "id": object_id,
                    "instance_rgb_color": instance_colors[object_id],
                    **inventory_payload,
                }
            )
        )
    inventory = ObjectInventory(objects=inventory_objects)
    inventory_by_id = {item.id for item in inventory.objects}
    if inventory_by_id != set(object_ids):
        raise ValueError(
            f"Inventory ids {sorted(inventory_by_id)} do not match registry "
            f"{sorted(object_ids)}"
        )
    returned_colors = {
        item.id: item.instance_rgb_color for item in inventory.objects
    }
    if returned_colors != instance_colors:
        raise ValueError(
            "Inventory instance colors do not match the supplied segmentation "
            f"mapping: {returned_colors} != {instance_colors}"
        )
    inventory_dict = inventory.model_dump(mode="json")
    _write_json(artifacts_dir / "object_inventory.json", inventory_dict)

    print("Physical dependency inference", flush=True)
    final_payload = client.generate_json(
        physical_dependency_prompt(
            scene_id,
            object_ids,
            instance_colors,
            json.dumps(inventory_dict, ensure_ascii=False),
            len(image_paths),
        ),
        visual_inputs,
        max_new_tokens=max_new_tokens,
        json_schema=_bounded_view_schema(
            PhysicalSceneGraph.model_json_schema(),
            "PhysicalRelation",
            "evidence_views",
            len(image_paths),
        ),
        image_labels=image_labels,
    )
    _write_json(artifacts_dir / "scene_graph_vlm_raw.json", final_payload)
    normalized_payload, normalizations = normalize_root_directions(final_payload)
    _write_json(artifacts_dir / "normalizations.json", normalizations)
    scene_graph = PhysicalSceneGraph.model_validate(normalized_payload)
    if scene_graph.objects != object_ids:
        raise ValueError("Final graph changed the configured object id order")
    _write_json(
        artifacts_dir / "scene_graph_vlm.json",
        scene_graph.model_dump(mode="json"),
    )

    output = {
        "physical_scene_graph": scene_graph.model_dump(mode="json"),
        "inference": {
            "model_id": client.model_id,
            "backend": backend,
            "quantization": "prequantized_w4a16" if backend == "qwen" else None,
            "rgb_inputs": [str(path) for path in image_paths],
            "segmentation_inputs": [str(path) for path in segmentation_paths],
            "instance_rgb_colors": instance_colors,
            "depth_or_geometry_inputs": False,
            "normalizations": normalizations,
        },
    }
    return _write_optimization_outputs(dataset_dir, backend, output, image_paths)


def _write_optimization_outputs(
    dataset_dir: Path,
    backend: str,
    output: dict[str, Any],
    image_paths: list[Path],
) -> Path:
    scene_graph = PhysicalSceneGraph.model_validate(output["physical_scene_graph"])
    instance_colors = output["inference"]["instance_rgb_colors"]
    artifacts_dir = dataset_dir / f"scene_graph_artifacts_{backend}"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joint_nodes = construct_joint_nodes(scene_graph)
    contracted_graph = contract_graph(scene_graph, joint_nodes)
    optimization_plan = compute_physics_optimization_order(contracted_graph)
    _write_json(
        artifacts_dir / "optimization_plan.json",
        optimization_plan.model_dump(mode="json"),
    )
    visualization_paths = render_scene_graph_visualizations(
        dataset_dir=dataset_dir,
        image_paths=image_paths,
        scene_graph=scene_graph,
        optimization_plan=optimization_plan,
        instance_colors=instance_colors,
        output_dir=artifacts_dir / "visualizations",
    )

    output.update({
        "joint_nodes": [node.model_dump(mode="json") for node in joint_nodes],
        "contracted_graph": contracted_graph.model_dump(mode="json"),
        "optimization_plan": optimization_plan.model_dump(mode="json"),
        "visualizations": {
            name: [str(path) for path in paths]
            for name, paths in visualization_paths.items()
        },
    })
    output_path = dataset_dir / f"scene_graph_{backend}.json"
    _write_json(output_path, output)
    return output_path


def recompute_optimization(
    *,
    dataset_dir: Path,
    object_ids: list[str],
    backend: str,
) -> Path:
    """Update graph optimization and visualizations from saved physical relations."""
    output_path = dataset_dir / f"scene_graph_{backend}.json"
    output = json.loads(output_path.read_text(encoding="utf-8"))
    scene_graph = PhysicalSceneGraph.model_validate(output["physical_scene_graph"])
    if scene_graph.objects != object_ids:
        raise ValueError("Saved scene graph does not match the configured object registry")
    image_paths = _sorted_images(dataset_dir / "images")
    if [path.name for path in image_paths] != [
        Path(path).name for path in output["inference"]["rgb_inputs"]
    ]:
        raise ValueError("Current image views do not match the saved inference")
    return _write_optimization_outputs(dataset_dir, backend, output, image_paths)
