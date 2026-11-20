from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams


_SYSTEM_PROMPT = """
You are a precise multi-image scene-analysis model. Images explicitly labeled as
color instance-segmentation are false-color identity maps, not photographs. Their
paint colors never describe an object's real color, material, or physical state.
Infer appearance and physical evidence only from images explicitly labeled as
original RGB scene images. Use segmentation images only to locate instance pixels.
When an output field does not require appearance, refer to objects by instance ID
and do not repeat color or material adjectives from either image type.
""".strip()


class QwenVL:
    """Thin vLLM adapter for local Qwen3-VL inference."""

    def __init__(
        self,
        model_id: str,
        media_root: Path,
        tokenizer_id: str | None = None,
        max_images: int = 16,
    ) -> None:
        self.model_id = model_id
        self.model = LLM(
            model=model_id,
            tokenizer=tokenizer_id or model_id,
            dtype="bfloat16",
            max_model_len=16_384,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            allowed_local_media_path=str(media_root.resolve()),
            limit_mm_per_prompt={"image": max_images},
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ValueError(f"Model output does not contain a JSON object: {text}")
        return json.loads(text[start : end + 1])

    def generate_json(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        max_new_tokens: int,
        json_schema: dict[str, Any],
        image_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        if image_labels is not None and len(image_labels) != len(image_paths):
            raise ValueError("image_labels must have one entry per image")
        content: list[dict[str, Any]] = []
        for index, path in enumerate(image_paths):
            if image_labels is not None:
                content.append({"type": "text", "text": image_labels[index]})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": path.resolve().as_uri()},
                }
            )
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        sampling = SamplingParams(
            temperature=0.0,
            max_tokens=max_new_tokens,
            structured_outputs=StructuredOutputsParams(json=json_schema),
        )
        outputs = self.model.chat(
            messages,
            sampling_params=sampling,
            use_tqdm=False,
        )
        return self._extract_json(outputs[0].outputs[0].text)
