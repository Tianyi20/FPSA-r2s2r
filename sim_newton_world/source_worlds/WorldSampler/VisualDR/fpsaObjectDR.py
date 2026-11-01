"""Sample a consistent FPSA visual/collision/grasp asset bundle."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


class FPSAObjectDR:
    _sample_pool_cache = {}

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(int(seed))
        self.sample_pool = []
        self.last_sample = None

    @staticmethod
    def _bundle(obj_path: Path):
        if obj_path.stem.endswith("_coacd"):
            return None
        grasps = [obj_path.with_name(f"{obj_path.stem}_grasp{suffix}") for suffix in (".yaml", ".yml")]
        grasp = next((path for path in grasps if path.is_file()), None)
        if grasp is None:
            return None
        match = re.search(r"_(\d+)$", obj_path.stem)
        return {
            "obj_path": str(obj_path.resolve()),
            "grasp_path": str(grasp.resolve()),
            "source": "fpsa_aug",
            "sample_id": int(match.group(1)) if match else None,
        }

    def build_sample_pool(self, base_mesh_path=None, base_grasp_path=None,
                          fpsa_aug_root=None, include_base=True):
        cache_key = (
            str(Path(base_mesh_path).expanduser().resolve()) if base_mesh_path else None,
            str(Path(base_grasp_path).expanduser().resolve()) if base_grasp_path else None,
            str(Path(fpsa_aug_root).expanduser().resolve()) if fpsa_aug_root else None,
            bool(include_base),
        )
        cached = self._sample_pool_cache.get(cache_key)
        if cached is not None:
            self.sample_pool = cached
            return cached
        pool = []
        if include_base:
            visual = Path(base_mesh_path).expanduser().resolve()
            grasp = Path(base_grasp_path).expanduser().resolve()
            for path in (visual, grasp):
                if not path.is_file():
                    raise FileNotFoundError(path)
            pool.append({
                "obj_path": str(visual), "grasp_path": str(grasp),
                "source": "base", "sample_id": -1,
            })
        if fpsa_aug_root:
            root = Path(fpsa_aug_root).expanduser().resolve()
            if root.is_dir():
                # Path.rglob() does not guarantee a stable order.  Sort once so
                # a seed selects the same FPSA asset across filesystems/runs.
                pool.extend(
                    bundle
                    for path in sorted(root.rglob("*.obj"))
                    if (bundle := self._bundle(path)) is not None
                )
        if not pool:
            raise FileNotFoundError("No valid FPSA object bundle was found")
        self.sample_pool = pool
        self._sample_pool_cache[cache_key] = pool
        return pool

    def sample_asset(self, pool=None, **kwargs):
        # Batched collection passes the same tuple to every world's sampler.
        # It is already indexable, so copying the complete pool per world only
        # adds allocation work and does not improve isolation.
        pool = pool if pool is not None else self.build_sample_pool(**kwargs)
        if not pool:
            raise ValueError("FPSA sample pool must not be empty")
        index = int(self.rng.integers(len(pool)))
        self.last_sample = {**pool[index], "pool_index": index, "sampling_mode": "random"}
        return dict(self.last_sample)

    def sample(self, base_mesh_path=None, base_grasp_path=None, fpsa_aug_root=None, include_base=True):
        sample = self.sample_asset(
            base_mesh_path=base_mesh_path,
            base_grasp_path=base_grasp_path,
            fpsa_aug_root=fpsa_aug_root,
            include_base=include_base,
        )
        return sample["obj_path"], sample["grasp_path"]
