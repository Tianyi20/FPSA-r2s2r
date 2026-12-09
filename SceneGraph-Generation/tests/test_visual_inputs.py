from pathlib import Path

from PIL import Image

from scene_graph_generation.pipeline import (
    _bounded_view_schema,
    _prepare_inventory_inputs,
    _prepare_visual_inputs,
)
from scene_graph_generation.schemas import PhysicalSceneGraph


def write_mask(path: Path, active_pixel: tuple[int, int]) -> None:
    mask = Image.new("RGBA", (3, 2), (0, 0, 0, 0))
    mask.putpixel(active_pixel, (255, 255, 255, 255))
    mask.save(path)


def test_visual_inputs_pair_rgb_with_one_colored_segmentation(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rgb_path = images_dir / "1.png"
    Image.new("RGB", (3, 2), (20, 30, 40)).save(rgb_path)

    for object_id, pixel in [("object_a", (0, 0)), ("object_b", (2, 1))]:
        object_dir = tmp_path / object_id
        object_dir.mkdir()
        write_mask(object_dir / "1.png", pixel)

    visual_inputs, image_labels, segmentation_paths, instance_colors = (
        _prepare_visual_inputs(
            tmp_path,
            [rgb_path],
            ["object_a", "object_b"],
            tmp_path / "artifacts" / "colored_segmentations",
        )
    )

    assert instance_colors == {
        "object_a": [255, 0, 0],
        "object_b": [0, 255, 0],
    }
    assert visual_inputs == [rgb_path, segmentation_paths[0]]
    assert image_labels[0] == "Original RGB scene image for view_1"
    assert image_labels[1].startswith(
        "Color instance-segmentation image for view_1"
    )
    with Image.open(segmentation_paths[0]) as segmentation:
        assert segmentation.getpixel((0, 0)) == (255, 0, 0)
        assert segmentation.getpixel((2, 1)) == (0, 255, 0)
        assert segmentation.getpixel((1, 1)) == (0, 0, 0)


def test_inventory_inputs_preserve_object_rgb_and_dim_background(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rgb_path = images_dir / "1.png"
    rgb = Image.new("RGB", (15, 15), (100, 80, 60))
    rgb.putpixel((7, 7), (12, 34, 56))
    rgb.save(rgb_path)

    object_dir = tmp_path / "object_a"
    object_dir.mkdir()
    mask = Image.new("RGBA", rgb.size, (0, 0, 0, 0))
    mask.putpixel((7, 7), (255, 255, 255, 255))
    mask.save(object_dir / "1.png")

    inputs = _prepare_inventory_inputs(
        tmp_path,
        [rgb_path],
        ["object_a"],
        tmp_path / "artifacts" / "inventory_highlights",
    )

    highlighted_paths, labels = inputs["object_a"]
    assert len(highlighted_paths) == 1
    assert "object 'object_a'" in labels[0]
    with Image.open(highlighted_paths[0]) as highlighted:
        assert highlighted.getpixel((7, 7)) == (12, 34, 56)
        assert highlighted.getpixel((0, 0)) == (15, 12, 9)
        assert highlighted.getpixel((7, 6)) == (255, 255, 255)


def test_missing_corresponding_mask_fails(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rgb_path = images_dir / "1.png"
    Image.new("RGB", (2, 2)).save(rgb_path)
    (tmp_path / "object_a").mkdir()

    try:
        _prepare_visual_inputs(
            tmp_path,
            [rgb_path],
            ["object_a"],
            tmp_path / "colored_segmentations",
        )
    except FileNotFoundError as error:
        assert "Missing mask" in str(error)
    else:
        raise AssertionError("Expected a missing-mask error")


def test_relation_schema_bounds_evidence_to_rgb_view_indices():
    schema = _bounded_view_schema(
        PhysicalSceneGraph.model_json_schema(),
        "PhysicalRelation",
        "evidence_views",
        4,
    )
    items = schema["$defs"]["PhysicalRelation"]["properties"][
        "evidence_views"
    ]["items"]
    assert items["minimum"] == 1
    assert items["maximum"] == 4
    array_schema = schema["$defs"]["PhysicalRelation"]["properties"][
        "evidence_views"
    ]
    assert array_schema["maxItems"] == 4
    assert "uniqueItems" not in array_schema
