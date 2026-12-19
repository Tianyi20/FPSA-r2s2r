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
    if str(name) in ("ArchivePickUpSim", "Sim_Archive_PickUp"):
        from ..dataset_generation.WorldSampler.Sim_Archive_PickUp import ArchivePickUpSim
        return ArchivePickUpSim
    if str(name) in ("CupOnRackSim", "Sim_CupOnRack"):
        from source_worlds.WorldSampler.CupOnRackSim import CupOnRackSim

        return CupOnRackSim
    if str(name) == "KitchenStackSim":
        from source_worlds.WorldSampler.KitchenStackSim import KitchenStackSim

        return KitchenStackSim
    if str(name) == "BookshelfStackSim":
        from source_worlds.WorldSampler.BookshelfStackSim import BookshelfStackSim

        return BookshelfStackSim
    if str(name) == "BulbAssemblySim":
        from source_worlds.WorldSampler.BulbAssemblySim import BulbAssemblySim

        return BulbAssemblySim
    if str(name) == "LaptopSupportSim":
        from source_worlds.WorldSampler.LaptopSupportSim import LaptopSupportSim

        return LaptopSupportSim
    try:
        return _SIMULATIONS[str(name)]
    except KeyError as exc:
        supported = ", ".join(sorted((
            *_SIMULATIONS, "CupOnRackSim", "Sim_CupOnRack", "ArchivePickUpSim",
            "Sim_Archive_PickUp", "KitchenStackSim", "BookshelfStackSim", "BulbAssemblySim",
            "LaptopSupportSim",
        )))
        raise ValueError(
            f"Unsupported Newton simulation {name!r}; choose one of: {supported}"
        ) from exc
