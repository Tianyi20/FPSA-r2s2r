"""Fixed-capacity mixed-geometry rollout batches with input-order restoration."""

from __future__ import annotations
import time
from dataclasses import fields
from collections import defaultdict, deque
import numpy as np
import torch
from tqdm.auto import tqdm
from .simulation import BatchEvaluation


class SimulationBatchScheduler:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.records = []

    def evaluate(
        self,
        hypotheses,
        simulated_objects,
        *,
        phase="validation",
        max_worlds=1024,
        progress_desc=None,
        **kwargs,
    ):
        if max_worlds < 1:
            raise ValueError("Simulation batch capacity must be positive")
        if not hypotheses:
            raise ValueError("Cannot schedule an empty batch")
        groups = defaultdict(deque)
        for index, hypothesis in enumerate(hypotheses):
            groups[
                self.evaluator.geometry_signature(hypothesis, simulated_objects)
            ].append(index)
        order = []
        while any(groups.values()):
            for group in groups.values():
                if group:
                    order.append(group.popleft())
        hypotheses = [hypotheses[index] for index in order]
        inverse = np.argsort(order)
        results = []
        # Count actual evaluator calls, including a partially filled last batch.
        for offset in tqdm(
            range(0, len(hypotheses), max_worlds),
            desc=progress_desc or f"{phase} simulation",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=None,
        ):
            count = min(max_worlds, len(hypotheses) - offset)
            batch = hypotheses[offset : offset + count]
            start = time.perf_counter()
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
            try:
                result = self.evaluator.evaluate(batch, simulated_objects, **kwargs)
            except (RuntimeError, MemoryError) as exc:
                if not isinstance(exc, MemoryError) and not any(
                    s in str(exc).lower()
                    for s in (
                        "out of memory",
                        "cuda_error_out_of_memory",
                        "failed to allocate",
                    )
                ):
                    raise
                raise RuntimeError(
                    f"{phase}: GPU allocation failed; reduce the configured simulation batch capacity"
                ) from exc
            end.record()
            end.synchronize()
            after_free, total = torch.cuda.mem_get_info(self.evaluator.device.ordinal)
            elapsed = time.perf_counter() - start
            self.records.append(
                dict(
                    phase=phase,
                    worlds=count,
                    valid_worlds=count,
                    padding=0,
                    capacity=count,
                    configured_capacity=max_worlds,
                    utilization=1.0,
                    geometry_count=len(
                        {
                            self.evaluator.geometry_signature(h, simulated_objects)
                            for h in batch
                        }
                    ),
                    wall_seconds=elapsed,
                    gpu_seconds=begin.elapsed_time(end) / 1000,
                    hypotheses_per_second=count / elapsed,
                    device_used_bytes=total - after_free,
                    positive_count=int(
                        np.sum(np.isfinite(result.qualities) & (result.qualities > 0))
                    ),
                )
            )
            results.append(result)
        values = {}
        for field in fields(BatchEvaluation):
            arrays = [getattr(result, field.name) for result in results]
            values[field.name] = (
                tuple(x for a in arrays for x in a)
                if field.name == "settled_poses"
                else np.concatenate(arrays, axis=0)
            )
        values = {
            name: tuple(value[i] for i in inverse)
            if name == "settled_poses"
            else value[inverse]
            for name, value in values.items()
        }
        return BatchEvaluation(**values)
