"""Short label from the final interpretation and the dimension's geographic map.

The map shows the mean activation (zeros included) of every 5-degree cell with at
least 5 distinct locations, over all rows, on a logarithmic color scale. The label
model receives the unchanged interpretation and this map; fidelity is never computed
on the label.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from .index import GRID_DEGREES
from .llm import png_data_url
from .prompts import LABEL_PROMPT, LABEL_SCHEMA, LABEL_SCHEMA_NAME, MAP_LEGEND, validate_label

MIN_CELL_LOCATIONS = 5


def geographic_map(index, d: int, path: Path) -> bool:
    """Draw the map given to the label model; False (no map, no label) when no 5-degree cell qualifies."""
    rows, values = index.dimension(d)
    sums = np.bincount(index.cell[rows], weights=values, minlength=len(index.cell_rows))
    eligible = (index.cell_rows > 0) & (index.cell_locations >= MIN_CELL_LOCATIONS)
    mean = np.full(len(sums), np.nan)
    mean[eligible] = sums[eligible] / index.cell_rows[eligible]
    grid = mean.reshape(180 // GRID_DEGREES, 360 // GRID_DEGREES)
    grid[~(grid > 0)] = np.nan
    positive = grid[np.isfinite(grid)]
    if not len(positive):
        return False
    style = {"font.family": "sans-serif", "font.sans-serif": ["Lato", "Helvetica Neue", "Helvetica", "DejaVu Sans", "sans-serif"],
             "font.size": 8, "axes.spines.right": False, "axes.spines.top": False}
    with matplotlib.rc_context(style):
        figure = Figure(figsize=(12.0, 5.8), constrained_layout=True)
        axis = figure.subplots()
        image = axis.imshow(grid, origin="lower", extent=[-180, 180, -90, 90], interpolation="nearest", aspect="auto",
                            cmap="viridis", norm=LogNorm(vmin=float(positive.min()), vmax=float(positive.max())))
        axis.axhline(0, color="#5f6b73", linewidth=0.55, linestyle="--")
        axis.axhline(23.5, color="#7a858c", linewidth=0.45, linestyle=":")
        axis.axhline(-23.5, color="#7a858c", linewidth=0.45, linestyle=":")
        axis.set_xlim(-180, 180)
        axis.set_ylim(-90, 90)
        axis.set_xticks(np.arange(-180, 181, 30))
        axis.set_yticks(np.arange(-90, 91, 15))
        axis.set_xlabel("Longitude (degrees)")
        axis.set_ylabel("Latitude (degrees)")
        axis.set_title(f"Neuron {int(d)}: mean activation across the complete dataset")
        colorbar = figure.colorbar(image, ax=axis, fraction=0.028, pad=0.025)
        colorbar.set_label("Mean activation including exact zeros (log color scale)")
        axis.text(0.0, -0.16, "5° cells; cells require at least 5 unique locations; blank cells have zero mean or insufficient support",
                  transform=axis.transAxes, ha="left", va="top", fontsize=7)
        figure.savefig(path, dpi=300, bbox_inches="tight")
    return True


def write_label(llm, interpretation: str, map_path: Path) -> str:
    messages = [{"role": "system", "content": LABEL_PROMPT}, {"role": "user", "content": [
        {"type": "text", "text": json.dumps({"image_interpretation": interpretation, "map_legend": MAP_LEGEND}, ensure_ascii=False)},
        {"type": "image_url", "image_url": {"url": png_data_url(map_path), "detail": "high"}}]}]
    parsed, _, _ = llm.request_json(messages, LABEL_SCHEMA, validate_label, schema_name=LABEL_SCHEMA_NAME,
                                    max_tokens=8192, reasoning_effort="high")
    return parsed["label"]
