from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .prompts import VISION_SYSTEM_PROMPT


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Require all response fields explicitly in Codex structured output."""
    result = deepcopy(schema)

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(result)
    return result


class CodexVL:
    """Vision inference through the locally authenticated Codex CLI."""

    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or "codex-default"
        self._explicit_model = model_id

    def generate_json(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        max_new_tokens: int,
        json_schema: dict[str, Any],
        image_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        # Codex does not expose a max-output-token CLI flag. The shared
        # max_new_tokens argument is applied by Qwen only.
        if image_labels is not None and len(image_labels) != len(image_paths):
            raise ValueError("image_labels must have one entry per image")
        labels = image_labels or ["Input image"] * len(image_paths)
        manifest = "\n".join(
            f"Attachment {index}: {label}" for index, label in enumerate(labels, 1)
        )
        request = (
            f"{VISION_SYSTEM_PROMPT}\n\n"
            "Perform visual inference using only the attached images and the text "
            "below. Do not use tools, inspect files, access other context or "
            "retrieve external information. The images are attached in the "
            "following order:\n"
            f"{manifest}\n\n{prompt}"
        )
        with TemporaryDirectory(prefix="scenegraph-codex-") as directory:
            workdir = Path(directory)
            schema_path = workdir / "schema.json"
            response_path = workdir / "response.json"
            schema_path.write_text(json.dumps(_strict_schema(json_schema)), encoding="utf-8")
            command = [
                "codex", "exec", "--ephemeral", "--skip-git-repo-check",
                "--sandbox", "read-only", "--cd", str(workdir),
                "--output-schema", str(schema_path),
                "--output-last-message", str(response_path),
                "--color", "never",
            ]
            if self._explicit_model:
                command.extend(["--model", self._explicit_model])
            command.extend(f"--image={path.resolve()}" for path in image_paths)
            result = subprocess.run(
                command, input=request, text=True, capture_output=True, check=False,
            )
            if result.returncode != 0 or not response_path.is_file():
                raise RuntimeError(f"Codex inference failed ({result.returncode}):\n"
                                   f"{result.stderr[-12000:]}")
            # Read the structured final response, independent of CLI log output.
            response = json.loads(response_path.read_text(encoding="utf-8"))
            if not isinstance(response, dict):
                raise ValueError("Codex did not return a JSON object")
            return response
