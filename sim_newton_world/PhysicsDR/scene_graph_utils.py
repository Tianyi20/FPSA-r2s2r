"""Resolve contracted scene-graph dependencies to physical object names."""

from typing import Mapping, Sequence


def expand_conditioning_objects(
    names: Sequence[str],
    joint_members: Mapping[str, Sequence[str]],
    *,
    step_index: int,
) -> tuple[str, ...]:
    expanded = []
    for name in names:
        if name.startswith("joint:") and name not in joint_members:
            raise ValueError(f"Optimization step {step_index}: unknown earlier joint node {name!r}")
        expanded.extend(joint_members.get(name, (name,)))
    return tuple(dict.fromkeys(expanded))
