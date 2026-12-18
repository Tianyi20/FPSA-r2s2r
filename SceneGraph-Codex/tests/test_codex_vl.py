import json
from pathlib import Path
from subprocess import CompletedProcess

from scene_graph_generation.codex_vl import CodexVL, _strict_schema
from scene_graph_generation.schemas import PhysicalSceneGraph


def test_strict_schema_preserves_original_and_requires_relation_fields():
    original = PhysicalSceneGraph.model_json_schema()
    schema = _strict_schema(original)
    relation = schema["$defs"]["PhysicalRelation"]
    assert relation["additionalProperties"] is False
    assert set(relation["required"]) == set(relation["properties"])
    assert "default" not in relation["properties"]["coupling_strength"]
    assert original["$defs"]["PhysicalRelation"]["properties"]["coupling_strength"]["default"] == "none"


def test_codex_adapter_calls_cli_with_ordered_images_and_response_file(tmp_path, monkeypatch):
    images = [tmp_path / "rgb.png", tmp_path / "segmentation.png"]
    for path in images:
        path.touch()

    def fake_run(command, *, input, text, capture_output, check):
        assert command[:2] == ["codex", "exec"]
        assert command[command.index("--sandbox") + 1] == "read-only"
        assert [arg for arg in command if arg.startswith("--image=")] == [
            f"--image={path}" for path in images
        ]
        assert "Attachment 1: original RGB" in input
        assert "Attachment 2: colored segmentation" in input
        schema_path = Path(command[command.index("--output-schema") + 1])
        assert json.loads(schema_path.read_text())["additionalProperties"] is False
        response = Path(command[command.index("--output-last-message") + 1])
        response.write_text('{"description":"book"}')
        return CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("scene_graph_generation.codex_vl.subprocess.run", fake_run)
    result = CodexVL("example-model").generate_json(
        "Identify the object.", images, max_new_tokens=1024,
        json_schema={"type": "object", "properties": {"description": {"type": "string"}}},
        image_labels=["original RGB", "colored segmentation"],
    )
    assert result == {"description": "book"}
