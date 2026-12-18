from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from scene_graph_generation.physics_ordering import (
    compute_physics_optimization_order,
    construct_joint_nodes,
    contract_graph,
)
from scene_graph_generation.schemas import PhysicalSceneGraph
from scene_graph_generation.visualization import (
    render_scene_graph_visualizations,
)


def _mask(path: Path, box: tuple[int, int, int, int]) -> None:
    image = Image.new("RGBA", (320, 240), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle(box, fill=(255, 255, 255, 255))
    image.save(path)


def test_renders_two_clean_graph_views(tmp_path):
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
