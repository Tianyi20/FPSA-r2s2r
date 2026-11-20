from __future__ import annotations

import argparse
import json
from pathlib import Path

from scene_graph_generation.pipeline import run_pipeline
from scene_graph_generation.qwen_vl import QwenVL


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Infer a physical scene graph from paired RGB and colored "
            "instance-segmentation images"
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    model_id = args.model_id or config["model_id"]
    dataset_dir = Path(config["dataset_dir"])
    client = QwenVL(
        model_id=model_id,
        media_root=dataset_dir,
        tokenizer_id=config.get("tokenizer_id"),
        max_images=config.get("max_images", 8),
    )
    output = run_pipeline(
        client=client,
        dataset_dir=dataset_dir,
        object_ids=config["object_ids"],
        max_new_tokens=args.max_new_tokens,
    )
    print(output)


if __name__ == "__main__":
    main()
