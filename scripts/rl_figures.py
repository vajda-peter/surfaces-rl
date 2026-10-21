"""Figures and the results table for the thesis chapter on the RL evaluation.

    uv run surfaces-rl train --experiment e1_asphalt      # and e2_mixture, e2_all
    uv run surfaces-rl evaluate --experiment e1_asphalt   # writes eval.csv per run
    uv run --group thesis --extra rl python scripts/rl_figures.py --out results/figures

Reads the runs in results/rl/ and writes:

    rl_learning.pdf   success rate of the training episodes over training
    rl_surfaces.pdf   success rate and time to goal on every test surface
    rl_table.tex      the same per surface, next to the scripted baselines

Surfaces are listed rigid first, by falling friction, then soils, by rising
rolling resistance: the order of the two ways the surface makes a policy
fail (overshooting on slippery ground, stopping short on soft ground).
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figure_style import AQUA, BLUE, GRID, MUTED, ORANGE, WIDTH
from matplotlib.ticker import PercentFormatter

from surfaces_rl.calibration import wheel_contact
from surfaces_rl.rl import evaluate as ev
from surfaces_rl.rl.experiments import EXPERIMENTS, RESULTS
from surfaces_rl.srf import MATERIALS

SHOWN = {  # experiment: (colour, legend label)
    "e1_asphalt": (BLUE, "E1: dry asphalt"),
    "e2_mixture": (ORANGE, "E2: mixture of 9"),
    "e2_all": (AQUA, "E2-all: all 14"),
}
HELD_OUT = EXPERIMENTS["e2_mixture"]  # whose held-out surfaces are marked


def surface_order() -> list[str]:
    wheel = wheel_contact()
    targets = {name: m.targets(wheel) for name, m in MATERIALS.items()}
    rigid = [n for n in MATERIALS if targets[n].sinkage is None]
    soils = [n for n in MATERIALS if targets[n].sinkage is not None]
    rigid.sort(key=lambda n: -targets[n].friction)
    soils.sort(key=lambda n: targets[n].rolling_resistance)
    return rigid + soils


def run_dirs(experiment: str, root: Path) -> list[Path]:
    return sorted(
        (root / experiment).glob("seed*"),
        key=lambda d: int(d.name.removeprefix("seed")),
    )


def evaluated_runs(experiment: str, root: Path) -> list[list[ev.Episode]]:
    return [
        ev.read_csv(d / "eval.csv")
        for d in run_dirs(experiment, root)
        if (d / "eval.csv").exists()
    ]


def read_progress(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else {}


def fig_learning(out: Path, root: Path) -> None:
    """Success rate of the last 100 training episodes, mean and range over runs."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
    for name, (color, label) in SHOWN.items():
        curves = [
            c
            for d in run_dirs(name, root)
            if (d / "progress.csv").exists()
            and (c := read_progress(d / "progress.csv"))
        ]
        if not curves:
            continue
        n = min(len(c["steps"]) for c in curves)
        steps = curves[0]["steps"][:n] / 1e6
        success = np.array([c["success"][:n] for c in curves])
        ax.fill_between(
            steps, success.min(0), success.max(0), color=color, alpha=0.1, linewidth=0
        )
        ax.plot(
            steps,
            success.mean(0),
            color=color,
            label=f"{label} ({len(curves)} run{'s' if len(curves) > 1 else ''})",
        )
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("training success rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "rl_learning.pdf")
    plt.close(fig)


def fig_surfaces(out: Path, root: Path, order: list[str]) -> None:
    """Success rate and time to goal per surface: mean and 95 % CI over runs."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.6), sharey=True, gridspec_kw={"wspace": 0.18}
    )
    rows = np.arange(len(order))[::-1]  # first surface on top
    offsets = dict(zip(SHOWN, (0.22, 0.0, -0.22)))
    for row, name in zip(rows, order):
        if HELD_OUT.group(name) != "train":
            for ax in (left, right):
                ax.axhspan(row - 0.45, row + 0.45, color=GRID, alpha=0.6, linewidth=0)
            tag = "interp." if HELD_OUT.group(name) == "interpolation" else "extrap."
            right.text(
                1.02,
                row,
                tag,
                transform=right.get_yaxis_transform(),
                va="center",
                fontsize=7,
                color=MUTED,
            )
    for name, (color, label) in SHOWN.items():
        runs = evaluated_runs(name, root)
        if not runs:
            continue
        summary = ev.summarize(runs, order)
        for ax, metric in ((left, "success"), (right, "time")):
            for row, surface in zip(rows, order):
                e = summary[surface][metric]
                if e.runs == 0:
                    continue
                y = row + offsets[name]
                ax.plot([e.low, e.high], [y, y], color=color, linewidth=1.2)
                ax.plot(
                    e.mean,
                    y,
                    "o",
                    color=color,
                    markeredgecolor="white",
                    markeredgewidth=0.8,
                    label=label if surface == order[0] else None,
                )
    left.set_xlim(-0.03, 1.03)
    left.set_xticks([0, 0.5, 1])
    left.xaxis.set_major_formatter(PercentFormatter(1.0))
    left.set_xlabel("success rate")
    right.set_xlim(0, right.get_xlim()[1] * 1.05)
    right.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    right.set_xlabel("time to goal (s)")
    left.set_yticks(rows, [n.replace("_", " ") for n in order])
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    left.legend(
        loc="upper center",
        bbox_to_anchor=(1.0, 1.13),
        ncol=3,
        fontsize=8,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.2, right=0.9, top=0.9, bottom=0.12)
    fig.savefig(out / "rl_surfaces.pdf")
    plt.close(fig)


def latex_table(out: Path, root: Path, order: list[str]) -> None:
    """Per surface: success (%) and time to goal (s) of every experiment and baseline."""
    wheel = wheel_contact()
    columns = []  # (header, {surface: {metric: value}})
    for name, (_, label) in SHOWN.items():
        runs = evaluated_runs(name, root)
        if runs:
            s = ev.summarize(runs, order)
            columns.append(
                (
                    label.split(":")[0],
                    {n: {m: s[n][m].mean for m in ("success", "time")} for n in order},
                )
            )
    for label in ev.BASELINES:
        path = root / "baselines" / f"{label}.csv"
        if path.exists():
            s = ev.summarize([ev.read_csv(path)], order)
            header = "late" if label == "braking_late" else "early"
            columns.append(
                (
                    header,
                    {n: {m: s[n][m].mean for m in ("success", "time")} for n in order},
                )
            )

    def cell(value: float, fmt: str) -> str:
        return "--" if math.isnan(value) else fmt.format(value)

    marks = {"interpolation": "$^\\dagger$", "extrapolation": "$^\\ddagger$"}
    lines = []
    for n in order:
        t = MATERIALS[n].targets(wheel)
        surface = n.replace("_", r"\_") + marks.get(HELD_OUT.group(n), "")
        cells = [surface, f"{t.friction:.2f}", f"{t.rolling_resistance:.3f}"]
        for _, values in columns:
            cells += [
                cell(100 * values[n]["success"], "{:.0f}"),
                cell(values[n]["time"], "{:.1f}"),
            ]
        lines.append(" & ".join(cells) + r" \\")
    groups = " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h, _ in columns)
    rules = "".join(
        f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(columns))
    )
    sub = " & ".join(["succ.", "time"] * len(columns))
    (out / "rl_table.tex").write_text(
        "% Generated by scripts/rl_figures.py -- do not edit by hand.\n"
        "\\begin{table}[ht]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        f"\\begin{{tabular}}{{lrr{'rr' * len(columns)}}}\n\\toprule\n"
        f" & & & {groups} \\\\\n{rules}\n"
        f"surface & $\\mu$ & $C_{{rr}}$ & {sub} \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\caption{Success rate (\\%) and mean time to goal (s) on every surface, "
        f"over {ev.EPISODES} goals per surface and the mean of all runs. E1, E2 and "
        "E2-all are PPO; late and early are the braking controllers that assume "
        "3.5 and 0.6\\,m/s$^2$. $^\\dagger$/$^\\ddagger$: held out of the E2 mixture "
        "for interpolation/extrapolation.}\n"
        "\\label{tab:rl-results}\n\\end{table}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    order = surface_order()
    fig_learning(args.out, args.results)
    fig_surfaces(args.out, args.results, order)
    latex_table(args.out, args.results, order)
    print(f"wrote figures and table to {args.out}")


if __name__ == "__main__":
    main()
