from __future__ import annotations

import argparse
import json
from pathlib import Path

from scene_graph_generation.pipeline import recompute_optimization, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Infer physical dependencies and physics optimization order from RGB and masks"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=["codex", "qwen"], default="codex")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="Qwen output-token limit")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument(
        "--recompute-optimization", action="store_true",
        help="Regenerate optimization outputs from the saved physical scene graph",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.backend == "codex":
        dataset_dir = args.dataset_dir or Path(config["local_dataset_dir"])
        if not dataset_dir.is_absolute() and args.dataset_dir is None:
            dataset_dir = Path(__file__).resolve().parent / dataset_dir
    else:
        dataset_dir = args.dataset_dir or Path(config["dataset_dir"])
    dataset_dir = dataset_dir.resolve()

    if args.recompute_optimization:
        print(recompute_optimization(
            dataset_dir=dataset_dir,
            object_ids=config["object_ids"],
            backend=args.backend,
        ))
        return

    if args.backend == "codex":
        from scene_graph_generation.codex_vl import CodexVL

        client = CodexVL(args.model_id or config.get("codex_model_id"))
    else:
        from scene_graph_generation.qwen_vl import QwenVL

        client = QwenVL(
            model_id=args.model_id or config["model_id"],
            media_root=dataset_dir,
            tokenizer_id=config.get("tokenizer_id"),
            max_images=config.get("max_images", 8),
        )
    output = run_pipeline(
        client=client,
        dataset_dir=dataset_dir,
        object_ids=config["object_ids"],
        max_new_tokens=args.max_new_tokens,
        backend=args.backend,
        ignore_overlapping_masks=config.get("ignore_overlapping_masks", False),
    )
    print(output)


if __name__ == "__main__":
    main()
