"""Newton/Kamino simulation package for FPSA tasks."""

from __future__ import annotations

import os
from pathlib import Path

# Warp compiles kernels on first use.  Keep the cache writable in restricted
# workers while still allowing callers to override it.
os.environ.setdefault("WARP_CACHE_PATH", str(Path("/tmp/fpsa_warp_cache")))

from .Sim_PickUp import PickUpSim

__all__ = ["PickUpSim"]
