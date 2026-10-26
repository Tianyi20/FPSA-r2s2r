"""Resolve Newton task classes from the ``simulation`` config field."""

from __future__ import annotations

from ..Sim_Assembly import AssemblySim
from ..Sim_PickUp import PickUpSim


_SIMULATIONS = {
    "Sim_PickUp": PickUpSim,
    "PickUpSim": PickUpSim,
    "Sim_Assembly": AssemblySim,
    "AssemblySim": AssemblySim,
}


def get_simulation_class(name):
    try:
        return _SIMULATIONS[str(name)]
    except KeyError as exc:
        supported = ", ".join(sorted(_SIMULATIONS))
        raise ValueError(
            f"Unsupported Newton simulation {name!r}; choose one of: {supported}"
        ) from exc

