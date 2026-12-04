"""Serial/mixed child-stage benchmark: fixed inputs, cold cache + three warm repeats."""

import sys, time, json
from pathlib import Path
from dataclasses import replace

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY))
from sim_newton_world.PhysicsDR.PoseTransfer.config import load_config
from sim_newton_world.PhysicsDR.GeometrySampling.pipeline import GeometryDatasetPipeline
from sim_newton_world.PhysicsDR.GeometrySampling.scheduler import (
    AdaptiveCoverageScheduler,
)


def main():
    root = REPOSITORY
    c = load_config(
        root / "sim_newton_world/PhysicsDR/configs/Config_GeometryDataset.yaml"
    )
    c["sampling"].update(
        composite_ids=[192],
        sample_ids={"mug_tree": [1, 2], "manipulated_cup": [5, 10]},
        strategy="exhaustive",
    )
    c["dataset_generation"]["visualization"]["enabled"] = False
    c["optimizer"]["hypothesis_count"] = 32
    c["dataset_generation"]["dge"].update(
        proposals_per_round=8, min_rounds=1, max_rounds=2
    )
    c["dataset_generation"]["final_duration"] = 1.0
    w = GeometryDatasetPipeline(
        c, repository=root, output=root / "outputs/geometry_dataset/benchmark"
    )
    parents = [w._stage1_pairing(t, s) for t in w.tree_samples for s in w.seeds]
    w._run_pairings(
        w.first_stage, parents, w.tree_scheduler
    )
    children = [
        w._stage2_pairing(c, b) for b in w.stage1_branches for c in w.child_samples
    ]
    rows = []
    try:
        for repeat in range(4):
            for mode, capacity in [("serial", 1), ("mixed", 8)]:
                if repeat == 0:
                    w.engine.gpu.close()
                    w.sampler.evaluator.clear_batch_cache()
                w.runtime = replace(
                    w.runtime,
                    batch=replace(w.runtime.batch, max_geometries_per_epoch=capacity),
                )
                w.completed_pairings = {p.pairing_id for p in parents}
                w.tree_scheduler = AdaptiveCoverageScheduler(w.tree_samples)
                w.child_scheduler = AdaptiveCoverageScheduler(w.child_samples)
                w.qualified_scenes = []
                w.scenes = []
                w.selection_counts = {"validated": 0, "quality_passed": 0}
                w.failures = []
                w.batch_scheduler.records = []
                w.engine.gpu.batch_records = []
                w.engine.timings.clear()
                start = time.perf_counter()
                w._run_pairings(
                    w.final_stage,
                    children,
                    w.child_scheduler,
                )
                w._select_scenes()
                elapsed = time.perf_counter() - start
                records = w.batch_scheduler.records
                rows.append(
                    dict(
                        mode=mode,
                        repeat=repeat,
                        seconds=elapsed,
                        outputs=len(w.scenes),
                        **w.selection_counts,
                        hypotheses_per_second=w.selection_counts["validated"] / elapsed,
                        outputs_per_second=len(w.scenes) / elapsed,
                        maximum_geometries_per_simulation_batch=max(
                            r["geometry_count"] for r in records
                        ),
                        maximum_geometries_per_generation_batch=max(
                            r["geometry_count"] for r in w.engine.gpu.batch_records
                        ),
                        memory=max(r["device_used_bytes"] for r in records),
                        valid_slots=sum(r["valid_worlds"] for r in records),
                        allocated_slots=sum(r["capacity"] for r in records),
                        padding=sum(r["padding"] for r in records),
                        stages={
                            phase: sum(
                                r["wall_seconds"]
                                for r in records
                                if r["phase"] == phase
                            )
                            for phase in ("bootstrap", "dge", "final_validation")
                        },
                        generation_seconds=w.engine.timings.get(
                            "hypothesis_generation", 0
                        ),
                    )
                )
                (w.output / "benchmark.json").write_text(json.dumps(rows, indent=2))
                print("BENCHMARK", rows[-1], flush=True)
    finally:
        w.engine.close()
        w.sampler.evaluator.close()


if __name__ == "__main__":
    main()
