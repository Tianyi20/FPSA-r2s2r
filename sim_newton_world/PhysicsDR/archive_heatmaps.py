"""Pairwise heatmaps for a three-dimensional pyribs GridArchive."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from ribs.archives import GridArchive
from ribs.visualize import grid_archive_heatmap


AXIS_NAMES = ("x", "y", "z")
AXIS_LABELS = (
    "Normalized archive Δx",
    "Normalized archive Δy",
    "Normalized archive Δz",
)
PROJECTIONS = ((0, 1, 2), (0, 2, 1), (1, 2, 0))


def project_archive_2d(
    archive: GridArchive,
    axes: tuple[int, int],
) -> GridArchive:
    """Max-project an archive onto two measure axes.

    Adding all 3D elites to a 2D GridArchive lets pyribs retain the best
    objective in every projected cell. This is the standard max-marginal view
    of the omitted measure axis.
    """

    if archive.measure_dim != 3:
        raise ValueError(
            "Archive heatmaps require exactly three measures (x, y, z); "
            f"received {archive.measure_dim}"
        )
    if len(set(axes)) != 2 or any(axis not in (0, 1, 2) for axis in axes):
        raise ValueError("axes must contain two distinct values from 0, 1, 2")

    projected = GridArchive(
        solution_dim=archive.solution_dim,
        dims=tuple(int(archive.dims[axis]) for axis in axes),
        ranges=[
            (
                float(archive.lower_bounds[axis]),
                float(archive.upper_bounds[axis]),
            )
            for axis in axes
        ],
    )
    if archive.empty:
        return projected

    data = archive.data(
        fields=["solution", "objective", "measures"],
        return_type="dict",
    )
    projected.add(
        solution=np.asarray(data["solution"]),
        objective=np.asarray(data["objective"]),
        measures=np.asarray(data["measures"])[:, axes],
    )
    return projected


def plot_archive_heatmaps(
    archive: GridArchive,
    output_path: str | Path,
    *,
    title: str,
) -> Path:
    """Write XY, XZ, and YZ max-objective heatmaps as one PNG."""

    if archive.measure_dim != 3:
        raise ValueError(
            "Archive heatmaps require exactly three measures (x, y, z); "
            f"received {archive.measure_dim}"
        )

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    colormap = plt.get_cmap("viridis").with_extremes(bad="#e5e7eb")
    figure, plot_axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.7),
        constrained_layout=True,
    )
    for plot_axis, (horizontal, vertical, omitted) in zip(plot_axes, PROJECTIONS):
        projected = project_archive_2d(archive, (horizontal, vertical))
        grid_archive_heatmap(
            projected,
            ax=plot_axis,
            cmap=colormap,
            aspect="equal",
            vmin=0.0,
            vmax=1.0,
            cbar=None,
            rasterized=True,
        )
        plot_axis.set_title(
            f"{AXIS_NAMES[horizontal].upper()}{AXIS_NAMES[vertical].upper()} "
            f"(max over {AXIS_NAMES[omitted].upper()})"
        )
        plot_axis.set_xlabel(AXIS_LABELS[horizontal])
        plot_axis.set_ylabel(AXIS_LABELS[vertical])

    colorbar = figure.colorbar(
        ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=colormap),
        ax=plot_axes,
        label="Best elite objective",
        shrink=0.82,
        pad=0.02,
    )
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))

    stats = archive.stats
    figure.suptitle(
        f"{title} | {stats.num_elites}/{archive.cells} cells | "
        f"coverage={float(stats.coverage):.1%} | "
        f"best objective={float(stats.obj_max):.3f}"
        if stats.obj_max is not None
        else f"{title} | empty archive"
    )
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path
