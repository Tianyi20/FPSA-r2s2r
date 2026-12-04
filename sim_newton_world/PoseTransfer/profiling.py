"""Opt-in CPU call profiling and comparable optimizer experiment metrics."""

from __future__ import annotations

import json
import pstats
from pathlib import Path


PHASES = {
    "seed_generation_inclusive": {
        "_joint_seeds",
        "_single_contact_seeds",
        "_multi_contact_seeds",
    },
    "collision_inclusive": {"approximate_penetration"},
    "refinement_inclusive": {"_refine_joint_seed", "_refine_contact_seed"},
    "contact_relocation_inclusive": {"_select_relocations"},
    "patch_preprocessing_inclusive": {"grow_contact_patch", "_patch_samples"},
}


def summarize_profile(profile, path):
    """Inclusive phases overlap; never sum these to compute total elapsed time."""
    stats = pstats.Stats(profile)
    output = {
        "total_profile_seconds": stats.total_tt,
        "phases_are_inclusive": True,
        "phases": {},
    }
    for phase, functions in PHASES.items():
        rows = [
            value for (_, _, name), value in stats.stats.items() if name in functions
        ]
        output["phases"][phase] = {
            "calls": sum(value[1] for value in rows),
            "self_seconds": sum(value[2] for value in rows),
            "cumulative_seconds": sum(value[3] for value in rows),
        }
    Path(path).write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def compare_reports(cpu_path, gpu_path):
    """Compare like-for-like budgets/geometries, including quality and diversity."""
    cpu, gpu = [json.loads(Path(path).read_text()) for path in (cpu_path, gpu_path)]
    if cpu["composite_id"] != gpu["composite_id"]:
        raise ValueError("Reports refer to different source scenes")

    def key(item):
        return tuple(
            sorted(
                (name, value["sample_id"])
                for name, value in item["geometry_samples"].items()
            )
        )

    cpu_by_key = {key(item): item for item in cpu["experiments"]}
    comparisons = []
    for g in gpu["experiments"]:
        c = cpu_by_key[key(g)]
        if c["requested_hypothesis_count"] != g["requested_hypothesis_count"]:
            raise ValueError("Hypothesis budgets differ")

        def metrics(item):
            runtime = item["end_to_end_runtime"]
            return {
                "optimization_stage_seconds": runtime
                - item["physics_validation_runtime"],
                "physics_validation_seconds": item["physics_validation_runtime"],
                "end_to_end_seconds": runtime,
                "physics_valid_per_second": item["physics_pass_count"] / runtime,
                **{
                    name: item[name]
                    for name in (
                        "candidate_count",
                        "physics_pass_count",
                        "physics_pass_rate",
                        "physics_best_quality",
                        "unique_valid_poses",
                        "contact_gap_mean",
                        "contact_normal_error_mean_deg",
                    )
                },
            }

        cm, gm = metrics(c), metrics(g)
        comparisons.append(
            {
                "geometry_samples": dict(key(g)),
                "hypothesis_budget": g["requested_hypothesis_count"],
                "cpu": cm,
                "gpu": gm,
                "optimization_speedup": cm["optimization_stage_seconds"]
                / gm["optimization_stage_seconds"],
                "end_to_end_speedup": cm["end_to_end_seconds"]
                / gm["end_to_end_seconds"],
                "valid_count_preserved": gm["physics_pass_count"]
                >= cm["physics_pass_count"],
                "best_quality_preserved": gm["physics_best_quality"]
                >= cm["physics_best_quality"],
            }
        )
    return {"composite_id": cpu["composite_id"], "comparisons": comparisons}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("cpu_report", type=Path)
    parser.add_argument("gpu_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(compare_reports(args.cpu_report, args.gpu_report), indent=2)
    )
