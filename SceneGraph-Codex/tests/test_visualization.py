from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw

from scene_graph_generation.physics_ordering import (
    compute_physics_optimization_order,
    construct_joint_nodes,
    contract_graph,
)
from scene_graph_generation.schemas import PhysicalSceneGraph
from scene_graph_generation.visualization import (
    _short_object_labels,
    render_scene_graph_visualizations,
)


def _mask(path: Path, box: tuple[int, int, int, int]) -> None:
    image = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle(box, fill=(255, 255, 255, 255))
    image.save(path)


def test_short_object_labels_are_distinct_and_at_most_ten_bytes():
    ids = [
        "Threshold_Porcelain_Teapot_White_1",
        "Threshold_Porcelain_Pitcher_White_1",
        "003_cracker_box_1",
        "003_cracker_box_2",
        "INTERNATIONAL_PAPER_Bag_1",
        "abcdefghijkl_first_1",
        "abcdefghijklm_second_1",
        "中文测试名称_1",
    ]
    labels = _short_object_labels(ids)
    assert labels[ids[0]] == "Teapot"
    assert labels[ids[1]] == "Pitcher"
    assert labels[ids[2]] == "cracker_1"
    assert labels[ids[3]] == "cracker_2"
    assert labels[ids[4]] == "INTERNATIO"
    assert labels[ids[5]] == "first"
    assert labels[ids[6]] == "second"
    assert labels[ids[7]] == "中文测"
    assert len(set(labels.values())) == len(ids)
    assert all(len(label.encode("utf-8")) <= 10 for label in labels.values())


@pytest.mark.parametrize("occluded", [(), ("right",), ("left", "right"), ("support",)])
def test_renders_two_clean_graph_views(tmp_path, occluded):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rgb_path = images_dir / "1.png"
    Image.new("RGB", (320, 240), (38, 44, 52)).save(rgb_path)

    boxes = {
        "support": (130, 70, 190, 190),
        "left": (70, 90, 125, 155),
        "right": (195, 90, 250, 155),
    }
    for object_id, box in boxes.items():
        object_dir = tmp_path / object_id
        object_dir.mkdir()
        if object_id in occluded:
            Image.new("RGBA", (320, 240), (0, 0, 0, 0)).save(object_dir / "1.png")
        else:
            _mask(object_dir / "1.png", box)

    scene_graph = PhysicalSceneGraph.model_validate(
        {
            "scene_id": "test",
            "objects": ["support", "left", "right"],
            "relations": [
                {
                    "source": "Plane",
                    "target": "support",
                    "relation": "stack",
                    "directed": True,
                    "confidence": 0.95,
                    "evidence_views": [1],
                    "reason": "test",
                },
                {
                    "source": "support",
                    "target": "left",
                    "relation": "hanging",
                    "directed": True,
                    "confidence": 0.9,
                    "evidence_views": [1],
                    "reason": "test",
                },
                {
                    "source": "support",
                    "target": "right",
                    "relation": "hanging",
                    "directed": True,
                    "confidence": 0.9,
                    "evidence_views": [1],
                    "reason": "test",
                },
                {
                    "source": "left",
                    "target": "right",
                    "relation": "touch",
                    "directed": False,
                    "confidence": 0.85,
                    "evidence_views": [1],
                    "reason": "test",
                    "joint_optimization_candidate": True,
                    "coupling_strength": "weak",
                },
            ],
        }
    )
    joints = construct_joint_nodes(scene_graph)
    plan = compute_physics_optimization_order(
        contract_graph(scene_graph, joints)
    )
    outputs = render_scene_graph_visualizations(
        dataset_dir=tmp_path,
        image_paths=[rgb_path],
        scene_graph=scene_graph,
        optimization_plan=plan,
        instance_colors={
            "support": [0, 255, 0],
            "left": [255, 0, 0],
            "right": [0, 128, 255],
        },
        output_dir=tmp_path / "scene_graph_artifacts" / "visualizations",
    )

    assert outputs["physical_dependency"] == [
        tmp_path
        / "scene_graph_artifacts"
        / "visualizations"
        / "physical_dependency"
        / "1.png"
    ]
    assert outputs["optimization_order"] == [
        tmp_path
        / "scene_graph_artifacts"
        / "visualizations"
        / "optimization_order"
        / "1.png"
    ]
    for path in outputs["physical_dependency"] + outputs["optimization_order"]:
        with Image.open(path) as rendered, Image.open(rgb_path) as original:
            assert rendered.size == original.size
            assert ImageChops.difference(rendered, original).getbbox() is not None
