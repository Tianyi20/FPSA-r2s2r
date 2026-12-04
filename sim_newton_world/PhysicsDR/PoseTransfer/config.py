"""Shared contact configuration and explicit PhysicsDR YAML composition."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from sim_newton_world.src.config import load_config as load_yaml


@dataclass(frozen=True)
class ContactConfig:
    diagnostic_duration: float = 1.0
    stable_window: float = 0.2
    cluster_radius: float = 0.015
    cluster_normal_angle_deg: float = 55.0
    min_persistence_fraction: float = 0.20
    patch_radius: float = 0.015
    child_patch_radius: float = 0.015
    parent_patch_radius: float = 0.015
    global_patch_radius: float = 0.015
    child_global_patch_radius: float = 0.030
    parent_global_patch_radius: float = 0.060
    patch_normal_angle_deg: float = 35.0
    patch_global_normal_angle_deg: float = 60.0
    patch_curvature_weight: float = 1.0
    patch_curvature_scale_deg: float = 15.0
    child_global_patch_extent_fraction: float = 0.75
    parent_global_patch_extent_fraction: float = 0.75
    stretch_quantile: float = 0.90
    stretch_ratio_min: float = 0.50
    stretch_ratio_max: float = 2.50

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "ContactConfig":
        values = dict(data or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown contacts fields: {sorted(unknown)}")
        output = cls(**values)
        nonnegative_fields = {
            "patch_curvature_weight",
            "child_global_patch_extent_fraction",
            "parent_global_patch_extent_fraction",
        }
        for field in cls.__dataclass_fields__:
            value = float(getattr(output, field))
            if (
                not np.isfinite(value)
                or (value <= 0.0 and field not in nonnegative_fields)
                or (field in nonnegative_fields and value < 0.0)
            ):
                raise ValueError(f"contacts.{field} has an invalid numeric value")
        if output.stable_window > output.diagnostic_duration:
            raise ValueError("contacts.stable_window cannot exceed diagnostic_duration")
        if output.min_persistence_fraction > 1.0:
            raise ValueError("contacts.min_persistence_fraction cannot exceed 1")
        if output.patch_normal_angle_deg > 180.0:
            raise ValueError("contacts.patch_normal_angle_deg cannot exceed 180")
        if output.patch_global_normal_angle_deg > 180.0:
            raise ValueError("contacts.patch_global_normal_angle_deg cannot exceed 180")
        if output.child_global_patch_radius < output.child_patch_radius:
            raise ValueError(
                "contacts.child_global_patch_radius cannot be smaller than "
                "child_patch_radius"
            )
        if output.parent_global_patch_radius < output.parent_patch_radius:
            raise ValueError(
                "contacts.parent_global_patch_radius cannot be smaller than "
                "parent_patch_radius"
            )
        if output.stretch_quantile > 1.0:
            raise ValueError("contacts.stretch_quantile cannot exceed 1")
        if output.stretch_ratio_min > output.stretch_ratio_max:
            raise ValueError(
                "contacts.stretch_ratio_min cannot exceed stretch_ratio_max"
            )
        return output


def optimizer_config(data):
    from .optimizer import OptimizerConfig

    values = dict(data)
    values.pop("parent_hypothesis_count", None)
    return OptimizerConfig(**values)


def load_config(path):
    """One shared contacts/optimizer YAML, with explicit experiment overrides."""
    path = Path(path).resolve()
    values = load_yaml(path)
    reference = values.pop("pose_transfer_config", None)
    if reference is not None:
        shared = load_yaml(path.parent / reference)
        for section in ("contacts", "optimizer"):
            values[section] = {**shared.get(section, {}), **values.get(section, {})}
    return values
