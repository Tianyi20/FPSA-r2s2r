"""Plot MAP-Elites archive quality in 2D projections and 3D slices.

This is an offline companion to the supplied QD_Sampling implementation. It
reads <stage_name>_raw_archive.npz, written by QD_Sampling.save(), without
requiring Newton, Warp, or pyribs.

Examples
--------
python plot_qd_archive.py --archive path/to/stage_1_raw_archive.npz
python plot_qd_archive.py --archive path/to/stage_2_raw_archive.npz --slices
python plot_qd_archive.py --archive path/to/archive.npz --axes 3 4 5 --grid-cells 4096

For future 3*n-dimensional behavior descriptors, use --axes 0 1 2 or 3 4 5
etc. Other measure dimensions are marginalized by taking the maximum quality.
Note: for high-dimensional descriptors, the overall GridArchive discretization
must be reconsidered: 256 total cells is not fine enough for large n.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def balanced_grid_dims(cell_count: int, measure_dim: int) -> tuple[int, ...]:
    """Exactly mirror QD_Sampling._balanced_grid_dims()."""
    if cell_count < 1 or measure_dim < 1:
        raise ValueError("cell_count and measure_dim must be positive")
    factors: list[int] = []
    remaining = cell_count
    divisor = 2
    while divisor * divisor <= remaining:
        while remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
        divisor += 1
    if remaining > 1:
        factors.append(remaining)
    dims = [1] * measure_dim
    for factor in reversed(factors):
        index = min(range(measure_dim), key=dims.__getitem__)
        dims[index] *= factor
    return tuple(dims)


def load_archive(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as archive:
        if "measures" not in archive or "objective" not in archive:
            raise ValueError("Archive NPZ must contain 'measures' and 'objective'")
        measures = np.asarray(archive["measures"], dtype=float)
        objective = np.asarray(archive["objective"], dtype=float)
    if measures.ndim != 2 or objective.ndim != 1:
        raise ValueError("Expected measures (num_elites, measure_dim), objective (num_elites,)")
    if len(measures) != len(objective):
        raise ValueError("measures and objective lengths differ")
    return measures, objective


def discretize(
    measures: np.ndarray,
    dims: tuple[int, ...],
    low: float = -1.0,
    high: float = 1.0,
) -> np.ndarray:
    if measures.shape[1] != len(dims):
        raise ValueError("Measure dimensionality disagrees with archive grid dimensions")
    if not np.all(np.isfinite(measures)):
        raise ValueError("Archive measures contain non-finite entries")
    index = np.floor((measures - low) / (high - low) * np.asarray(dims)).astype(int)
    return np.clip(index, 0, np.asarray(dims) - 1)


def max_quality_projection(
    indices: np.ndarray,
    qualities: np.ndarray,
    dimensions: tuple[int, int],
    dims: tuple[int, ...],
    *,
    selected_slice: tuple[int, int] | None = None,
) -> np.ndarray:
    """A 2D grid of max cell objective, reducing all other measure axes."""
    a, b = dimensions
    grid = np.full((dims[a], dims[b]), np.nan, dtype=float)
    for index, quality in zip(indices, qualities):
        if not np.isfinite(quality):
            continue
        if selected_slice is not None:
            slice_axis, slice_bin = selected_slice
            if index[slice_axis] != slice_bin:
                continue
        i, j = index[a], index[b]
        if np.isnan(grid[i, j]) or quality > grid[i, j]:
            grid[i, j] = quality
    return grid


def draw_heatmap(ax, grid: np.ndarray, a: int, b: int, title: str):
    colormap = plt.get_cmap("viridis").copy()
    colormap.set_bad(color="#e2e5e9")
    img = ax.imshow(
        np.ma.masked_invalid(grid.T),
        origin="lower",
        extent=(-1, 1, -1, 1),
        interpolation="nearest",
        cmap=colormap,
        vmin=0.0,
        vmax=1.0,
        aspect="equal",
    )
    ax.set_title(title)
    axis_names = ("Δx", "Δy", "Δz")
    ax.set_xlabel(axis_names[a % 3] + f" [measure {a}]")
    ax.set_ylabel(axis_names[b % 3] + f" [measure {b}]")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    return img


def plot_projections(
    measures: np.ndarray,
    qualities: np.ndarray,
    *,
    dims: tuple[int, ...],
    axes: tuple[int, int, int] = (0, 1, 2),
    output: Path,
    title: str = "QD archive",
) -> None:
    if len(set(axes)) != 3 or any(ax < 0 or ax >= len(dims) for ax in axes):
        raise ValueError("--axes must contain 3 distinct valid measure indices")
    indices = discretize(measures, dims)
    pairs = ((axes[0], axes[1]), (axes[0], axes[2]), (axes[1], axes[2]))
    fig, plot_axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    image = None
    for ax, (a, b) in zip(plot_axes, pairs):
        grid = max_quality_projection(indices, qualities, (a, b), dims)
        third = next(v for v in axes if v not in (a, b))
        image = draw_heatmap(ax, grid, a, b, f"max over other dims (incl. {third})")
    if image is not None:
        fig.colorbar(image, ax=plot_axes, label="Best elite quality (0–1)", shrink=0.78)
    occupied = len(set(map(tuple, indices)))
    coverage = occupied / math.prod(dims)
    best = np.max(qualities) if len(qualities) else float("nan")
    qd_score = np.nansum(qualities)
    fig.suptitle(
        f"{title}: {occupied}/{math.prod(dims)} cells | "
        f"coverage={coverage:.1%} | best Q={best:.3f} | QD score={qd_score:.2f}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_slices(
    measures: np.ndarray,
    qualities: np.ndarray,
    *,
    dims: tuple[int, ...],
    axes: tuple[int, int, int] = (0, 1, 2),
    output: Path,
    title: str = "QD archive",
) -> None:
    """XY heatmap for each discrete Z cell, with all other axes marginalized."""
    indices = discretize(measures, dims)
    a, b, c = axes
    count = dims[c]
    cols = min(4, count)
    rows = math.ceil(count / cols)
    fig, plot_axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.7 + 0.4), squeeze=False, constrained_layout=True)
    image = None
    for k, ax in enumerate(plot_axes.flat):
        if k >= count:
            ax.axis("off")
            continue
        grid = max_quality_projection(indices, qualities, (a, b), dims, selected_slice=(c, k))
        low = -1 + 2 * k / count
        high = -1 + 2 * (k + 1) / count
        image = draw_heatmap(ax, grid, a, b, f"measure {c} ∈ [{low:.2f}, {high:.2f}]")
    if image is not None:
        fig.colorbar(image, ax=list(plot_axes.flat), label="Elite quality", shrink=0.7)
    fig.suptitle(f"{title}: quality by measure {c} slice")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw QD archive quality heatmaps from a saved archive .npz")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--grid-cells", type=int, default=256, help="Must match qd.grid_cells at sampling time")
    parser.add_argument("--dims", type=int, nargs="+", help="Explicit GridArchive dimensions, if known")
    parser.add_argument("--axes", type=int, nargs=3, default=(0, 1, 2), metavar=("I", "J", "K"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slices", action="store_true", help="Also write fixed-measure-K slice heatmaps")
    args = parser.parse_args()
    measures, objectives = load_archive(args.archive)
    dims = tuple(args.dims) if args.dims else balanced_grid_dims(args.grid_cells, measures.shape[1])
    if len(dims) != measures.shape[1]:
        parser.error(f"dims should have {measures.shape[1]} entries")
    if any(d < 1 for d in dims):
        parser.error("each grid dimension must be >= 1")
    output = args.output or args.archive.with_name(args.archive.stem + "_heatmaps.png")
    title = args.archive.stem
    plot_projections(measures, objectives, dims=dims, axes=tuple(args.axes), output=output, title=title)
    print(f"Wrote {output}")
    if args.slices:
        slice_path = output.with_name(output.stem + "_slices.png")
        plot_slices(measures, objectives, dims=dims, axes=tuple(args.axes), output=slice_path, title=title)
        print(f"Wrote {slice_path}")


if __name__ == "__main__":
    main()
