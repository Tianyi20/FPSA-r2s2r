"""Newton/MuJoCo simulation package for FPSA tasks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Warp compilation is a large part of cold startup.  A user cache survives
# reboots and repeated jobs, unlike /tmp, while callers can still override it.
_cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
os.environ.setdefault("WARP_CACHE_PATH", str(_cache_root / "fpsa_warp_cache"))

if TYPE_CHECKING:
    from .Sim_Assembly import AssemblySim
    from .Sim_PickUp import PickUpSim


def __getattr__(name: str) -> Any:
    """Load CUDA simulation classes only when callers explicitly request them."""
    if name == "PickUpSim":
        from .Sim_PickUp import PickUpSim

        return PickUpSim
    if name == "AssemblySim":
        from .Sim_Assembly import AssemblySim

        return AssemblySim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["AssemblySim", "PickUpSim"]
