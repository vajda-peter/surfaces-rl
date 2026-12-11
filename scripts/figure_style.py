"""Shared look of the thesis figures: palette, fonts, grid.

Imported by the figure scripts in this directory, which run as plain
scripts (`uv run --group thesis python scripts/<name>.py`).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (light mode), fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WIDTH = 4.8  # in, the thesis text width

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)

NAMES = {  # material key: the name the thesis uses
    "asphalt_dry": "dry asphalt",
    "asphalt_wet": "wet asphalt",
    "concrete_wet": "wet concrete",
    "earth_dry": "dry earth road",
    "earth_wet": "wet earth road",
    "snow_packed": "packed snow",
    "dry_sand": "dry sand",
    "lete_sand": "firm sand",
    "sandy_loam": "sandy loam",
    "loam_wet": "wet loam",
    "clay_wet": "wet clay",
}


def surface_name(key: str) -> str:
    return NAMES.get(key, key)
