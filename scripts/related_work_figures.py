"""Figures for the thesis chapter on related work.

    uv run --group thesis python scripts/related_work_figures.py --out results/figures

Draws a wheel rolling over the ground in cross-section, once on rigid
ground with a soft contact and once on the node grid of Chrono's Soil
Contact Model (`soil_models.pdf`). Depths are exaggerated; the figure
shows no scale.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np
from figure_style import BLUE, INK, MUTED, ORANGE, WIDTH

# Drawing units: wheel radius 1. Both depths are far larger than in reality.
R = 1.0
PENETRATION = 0.12  # soft contact: how far the wheel overlaps the ground
SINKAGE = 0.32  # SCM: how far the nodes under the wheel sink
X0, X1 = -3.4, 2.0  # visible stretch of ground; the wheel is at x = 0
NODES = np.linspace(X0 + 0.15, X1 - 0.15, 25)
GROUND_DEPTH = 0.55  # how much soil is drawn under the surface


def scm_surface(x: np.ndarray, cz: float) -> np.ndarray:
    """Height of the SCM surface: nodes ahead of the wheel untouched, nodes
    under its front half pressed onto the rim, nodes behind left at the
    deepest point the rim reached."""
    rim = cz - np.sqrt(np.clip(R**2 - x**2, 0, None))
    under = np.where(np.abs(x) < R, np.minimum(0.0, rim), 0.0)
    return np.where(x < 0, -SINKAGE, under)


def _ground(ax, x, z) -> None:
    ax.add_patch(
        Polygon(
            [(x[0], -GROUND_DEPTH), *zip(x, z), (x[-1], -GROUND_DEPTH)],
            fc="#e6e6e6",
            ec="none",
        )
    )
    ax.plot(x, z, color=INK, lw=1.2, solid_capstyle="butt")


def _wheel(ax, cz) -> None:
    ax.add_patch(Circle((0, cz), R, fc="white", ec=INK, lw=1.2, zorder=3))
    ax.plot(0, cz, "o", color=INK, ms=1.5, zorder=4)
    ax.annotate(
        "",
        xy=(0.75, cz),
        xytext=(0.1, cz),
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1, "mutation_scale": 8},
        zorder=5,
    )


def fig_soil_models(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.45), layout="constrained")
    x = np.linspace(X0, X1, 2001)

    # Rigid ground, soft contact: the wheel overlaps a flat surface.
    ax = axes[0]
    cz = R - PENETRATION
    _ground(ax, x, np.zeros_like(x))
    _wheel(ax, cz)
    half = np.sqrt(R**2 - cz**2)
    xs = np.linspace(-half, half, 200)
    overlap = [*zip(xs, cz - np.sqrt(R**2 - xs**2)), (half, 0), (-half, 0)]
    ax.add_patch(Polygon(overlap, fc=ORANGE, ec="none", zorder=6))
    ax.annotate(
        "overlap",
        xy=(0.25, -0.05),
        xytext=(1.05, -0.38),
        fontsize=7,
        color=ORANGE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": 0.6},
    )
    ax.text(-2.22, 0.14, "flat behind the wheel", fontsize=7, color=MUTED, ha="center")
    ax.set_title("rigid ground, soft contact", fontsize=8, color=INK)

    # SCM: nodes sink under the wheel and stay down behind it.
    ax = axes[1]
    cz = R - SINKAGE
    z = scm_surface(x, cz)
    _ground(ax, x, z)
    ax.plot([X0, X1], [0, 0], color=MUTED, lw=0.6, ls=(0, (3, 2)))
    zn = scm_surface(NODES, cz)
    moved = zn < -1e-9
    for xn, top in zip(NODES[moved], zn[moved]):
        ax.plot([xn, xn], [0, top], color=BLUE, lw=0.6)
    ax.plot(NODES[~moved], zn[~moved], "o", color=MUTED, ms=2.2, zorder=4)
    ax.plot(NODES[moved], zn[moved], "o", color=BLUE, ms=2.2, zorder=4)
    _wheel(ax, cz)
    ax.text(-2.0, 0.12, "rut stays", fontsize=7, color=BLUE, ha="center")
    ax.set_title("SCM: grid of nodes", fontsize=8, color=INK)

    for ax in axes:
        ax.set_xlim(X0, X1)
        ax.set_ylim(-GROUND_DEPTH, 2 * R + 0.05)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.savefig(out / "soil_models.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_soil_models(args.out)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
