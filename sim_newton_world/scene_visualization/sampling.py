"""Read-only cumulative geometry sampling and retained-scene heatmaps."""
from pathlib import Path

import numpy as np


def render_sampling_heatmaps(samples_by_object, attempted_combinations, scenes, output, batch_index):
    x_name, y_name = "manipulated_cup", "mug_tree"
    if not {x_name, y_name} <= samples_by_object.keys():
        print("[scene_visualization] Sampling heatmap skipped: requires manipulated_cup and mug_tree inputs", flush=True)
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    x_refs = sorted(samples_by_object[x_name], key=lambda ref: ref.sample_id)
    y_refs = sorted(samples_by_object[y_name], key=lambda ref: ref.sample_id)
    x_index = {ref.key: i for i, ref in enumerate(x_refs)}
    y_index = {ref.key: i for i, ref in enumerate(y_refs)}
    sampled = np.zeros((len(y_refs), len(x_refs)), dtype=int)
    retained = np.zeros_like(sampled)
    # Each accepted full combination counts once, regardless of source composite.
    for _, geometry in attempted_combinations:
        keys = dict(geometry)
        sampled[y_index[keys[y_name]], x_index[keys[x_name]]] += 1
    for scene in scenes:
        keys = scene.geometry_keys
        retained[y_index[keys[y_name]], x_index[keys[x_name]]] += 1

    figure = Figure(figsize=(max(12, len(x_refs) * 0.16), max(8, len(y_refs) * 0.5)),
                    layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    try:
        for axis, counts, title in zip(axes, (sampled, retained),
                                       ("Sampled Count", "Result Count")):
            image = axis.imshow(counts, origin="lower", aspect="auto", interpolation="nearest",
                                cmap="viridis", vmin=0, vmax=max(1, int(counts.max())))
            axis.set_title(f"{title} Heatmap | Batch {batch_index:04d} | Total Count: {counts.sum()}")
            axis.set_xlabel(f"{x_name} Geometry ID")
            axis.set_ylabel(f"{y_name} Geometry ID")
            axis.set_xticks(range(len(x_refs)), [str(ref.sample_id) for ref in x_refs], rotation=90, fontsize=7)
            axis.set_yticks(range(len(y_refs)), [str(ref.sample_id) for ref in y_refs], fontsize=8)
            axis.tick_params(axis="x", labelbottom=True)
            figure.colorbar(image, ax=axis, label="Count")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=140)
    finally:
        figure.clear()
    print(f"[scene_visualization] Sampling heatmaps saved: {output}", flush=True)
    return output
