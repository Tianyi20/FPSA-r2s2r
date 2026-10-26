"""Newton/MuJoCo simulation package for FPSA tasks."""

from __future__ import annotations

import os
from pathlib import Path

# Warp compilation is a large part of cold startup.  A user cache survives
# reboots and repeated jobs, unlike /tmp, while callers can still override it.
_cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
os.environ.setdefault("WARP_CACHE_PATH", str(_cache_root / "fpsa_warp_cache"))

from .Sim_PickUp import PickUpSim
from .Sim_Assembly import AssemblySim

__all__ = ["AssemblySim", "PickUpSim"]
