"""Figures and the results tables for the thesis chapter on the RL evaluation.

    uv run surfaces-rl train --experiment e1_asphalt      # and e2_mixture, ...
    uv run surfaces-rl evaluate --experiment e1_asphalt   # writes eval.csv per run
    uv run --group thesis --extra rl python scripts/rl_figures.py --out results/figures

Reads the runs in results/rl/ and writes:

    rl_learning.pdf        success rate of the training episodes over training
    rl_trajectories.pdf    one episode of E1 and E2 on asphalt, ice and dry sand
    rl_surfaces.pdf        success rate and time to goal on every surface
    rl_features.pdf        the same for every terrain feature on dry asphalt
    rl_table.tex           per surface, next to the scripted baselines
    rl_features_table.tex  per terrain feature, next to the scripted baselines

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
from surfaces_rl.rl.env import DriveToGoal
from surfaces_rl.rl.experiments import (
    EXPERIMENTS,
    FEATURE_SURFACE,
    FEATURES,
    FLAT,
    RESULTS,
    Condition,
    surfaces,
)
from surfaces_rl.rl.train import load
from surfaces_rl.srf import MATERIALS, Gap, Pothole, Rough, Slope, Step

SHOWN = {  # experiment: (colour, legend label)
    "e1_asphalt": (BLUE, "E1: dry asphalt"),
    "e2_mixture": (ORANGE, "E2: mixture of 9"),
    "e2_all": (AQUA, "E2-all: all 14"),
}
HELD_OUT = EXPERIMENTS["e2_mixture"]  # whose held-out surfaces are marked
BASELINE_HEADERS = {"braking_late": "late", "braking_early": "early"}
NAMES = {  # material key: the name the thesis uses
    "asphalt_dry": "dry asphalt",
    "asphalt_wet": "wet asphalt",
    "concrete_wet": "wet concrete",
    "earth_dry": "dry earth road",
    "earth_wet": "wet earth road",
    "snow_packed": "packed snow",
    "dry_sand": "dry sand",
    "lete_sand": "LETE sand",
    "sandy_loam": "sandy loam",
    "loam_wet": "wet loam",
    "clay_wet": "wet clay",
}


def surface_name(key: str) -> str:
    return NAMES.get(key, key)


def surface_order() -> list[str]:
    wheel = wheel_contact()
    targets = {name: m.targets(wheel) for name, m in MATERIALS.items()}
    rigid = [n for n in MATERIALS if targets[n].sinkage is None]
    soils = [n for n in MATERIALS if targets[n].sinkage is not None]
    rigid.sort(key=lambda n: -targets[n].friction)
    soils.sort(key=lambda n: targets[n].rolling_resistance)
    return rigid + soils


def describe(feature: str) -> str:
    """'step 2.5 cm', 'slope 12°, 8 cm', ... for row labels."""
    f = FEATURES[feature]
    if isinstance(f, Slope):
        return f"slope {math.degrees(f.angle):.0f}°, {f.height * 100:g} cm"
    size = {Step: "height", Rough: "height", Pothole: "depth", Gap: "width"}
    return f"{feature} {getattr(f, size[type(f)]) * 100:g} cm"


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
        runs = f"{len(curves)} run{'s' if len(curves) > 1 else ''}"
        ax.plot(steps, success.mean(0), color=color, label=f"{label} ({runs})")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("training success rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "rl_learning.pdf")
    plt.close(fig)


def _best_run(experiment: str, root: Path) -> Path | None:
    """Pick the highest-mean-success evaluated run (for representative trajectories)."""
    dirs = [d for d in run_dirs(experiment, root) if (d / "model.zip").exists()]
    if not dirs:
        return None
    scored = [
        (ev.metrics(ev.read_csv(d / "eval.csv"))["success"], d)
        for d in dirs
        if (d / "eval.csv").exists()
    ]
    return max(scored, key=lambda pair: pair[0])[1] if scored else dirs[0]


def fig_trajectories(out: Path, root: Path, goal: float = 3.0) -> None:
    """Distance driven over time in one episode, goal straight ahead: how a
    policy trained on asphalt overshoots on ice and how multi-surface training
    trades speed for slip safety. Uses the best-performing run of each experiment."""
    shown = ("asphalt_dry", "ice", "dry_sand")
    policies = {
        name: ev.deterministic(load(best))
        for name in SHOWN
        if (best := _best_run(name, root)) is not None
    }
    if not policies:
        return
    env = DriveToGoal(surfaces(shown))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), sharey=True)
    for ax, surface in zip(axes, shown):
        ax.axhspan(goal - 0.15, goal + 0.15, color=GRID, linewidth=0)
        ax.axhline(goal, color=MUTED, linewidth=0.8)
        for name, policy in policies.items():
            obs, info = env.reset(options={"surface": surface, "goal": (goal, 0.0)})
            t, x, done = [0.0], [0.0], False
            while not done:
                obs, _, terminated, truncated, info = env.step(policy(obs))
                t.append(info["time"])
                x.append(float(env.data.sensor("car/pos").data[0]))
                done = terminated or truncated
            color, label = SHOWN[name]
            ax.plot(t, x, color=color, label=label)
            if info["success"]:
                ax.plot(t[-1], x[-1], "o", color=color, markeredgecolor="white")
        ax.set_title(surface_name(surface), fontsize=9, color=MUTED)
        ax.set_xlabel("time (s)")
        ax.set_xlim(left=0)
    axes[0].set_ylabel("distance driven (m)")
    axes[0].set_ylim(0, goal + 1.0)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=8)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.78, bottom=0.2, wspace=0.12)
    fig.savefig(out / "rl_trajectories.pdf")
    plt.close(fig)


def dot_plot(
    path: Path,
    root: Path,
    conditions: list[Condition],
    labels: list[str],
    experiments: tuple[str, ...],
    tags: dict[Condition, str] | None = None,
) -> None:
    """Success rate (left) and time to goal (right) per condition: one dot per
    experiment, the mean over runs, with its 95 % interval. Conditions with
    a tag are shaded and labelled at the right edge."""
    tags = tags or {}
    row_height = 0.19 if len(experiments) <= 3 else 0.25  # in
    height = 1.0 + row_height * len(conditions)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, height), sharey=True, gridspec_kw={"wspace": 0.18}
    )
    rows = np.arange(len(conditions))[::-1]  # first condition on top
    spread = 0.22 if len(experiments) <= 3 else 0.3
    offsets = dict(zip(experiments, np.linspace(spread, -spread, len(experiments))))
    for row, condition in zip(rows, conditions):
        if condition in tags:
            for ax in (left, right):
                ax.axhspan(row - 0.45, row + 0.45, color=GRID, alpha=0.6, linewidth=0)
            right.text(
                1.02,
                row,
                tags[condition],
                transform=right.get_yaxis_transform(),
                va="center",
                fontsize=7,
                color=MUTED,
            )
    for name in experiments:
        color, label = SHOWN[name]
        runs = evaluated_runs(name, root)
        if not runs:
            continue
        summary = ev.summarize(runs, conditions)
        for ax, metric in ((left, "success"), (right, "time")):
            for row, condition in zip(rows, conditions):
                e = summary[condition][metric]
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
                    label=label if condition == conditions[0] else None,
                )
    left.set_xlim(-0.03, 1.03)
    left.set_xticks([0, 0.5, 1])
    left.xaxis.set_major_formatter(PercentFormatter(1.0))
    left.set_xlabel("success rate")
    right.set_xlim(0, right.get_xlim()[1] * 1.05)
    right.xaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    right.set_xlabel("time to goal (s)")
    left.set_yticks(rows, labels)
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    if left.get_legend_handles_labels()[0]:
        left.legend(
            loc="lower center",
            bbox_to_anchor=(1.0, 1.0),
            ncol=min(len(experiments), 3),
            fontsize=8,
            handletextpad=0.3,
            columnspacing=1.0,
        )
    top = 0.55 if len(experiments) <= 3 else 0.75  # in, room for the legend
    fig.subplots_adjust(
        left=0.24, right=0.9, top=1 - top / height, bottom=0.45 / height
    )
    fig.savefig(path)
    plt.close(fig)


def latex_table(
    path: Path,
    root: Path,
    conditions: list[Condition],
    labels: list[str],
    experiments: tuple[str, ...],
    caption: str,
    label: str,
) -> None:
    """Success (%) and time to goal (s) per condition, for every experiment
    (mean over runs) and both baselines."""
    columns = []  # (header, {condition: {metric: Estimate}})
    for name in experiments:
        runs = evaluated_runs(name, root)
        if runs:
            columns.append(
                (SHOWN[name][1].split(":")[0], ev.summarize(runs, conditions))
            )
    for baseline, header in BASELINE_HEADERS.items():
        csv_path = root / "baselines" / f"{baseline}.csv"
        if csv_path.exists():
            columns.append((header, ev.summarize([ev.read_csv(csv_path)], conditions)))

    def cell(value: float, fmt: str) -> str:
        return "--" if math.isnan(value) else fmt.format(value)

    lines = []
    for condition, text in zip(conditions, labels):
        cells = [text]
        for _, s in columns:
            cells += [
                cell(100 * s[condition]["success"].mean, "{:.0f}"),
                cell(s[condition]["time"].mean, "{:.1f}"),
            ]
        lines.append(" & ".join(cells) + r" \\")
    groups = " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h, _ in columns)
    rules = "".join(
        f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(columns))
    )
    sub = " & ".join(["succ.", "time"] * len(columns))
    path.write_text(
        "% Generated by scripts/rl_figures.py -- do not edit by hand.\n"
        "\\begin{table}[ht]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        f"\\begin{{tabular}}{{l{'rr' * len(columns)}}}\n\\toprule\n"
        f" & {groups} \\\\\n{rules}\n"
        f" & {sub} \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\caption{{{caption} Success rate (\\%) and mean time to goal (s), over "
        f"{ev.EPISODES} goals per row and, for SAC, the mean of all runs. Late and "
        "early are the braking controllers that assume 3.5 and 0.6\\,m/s$^2$.}\n"
        f"\\label{{{label}}}\n\\end{{table}}\n"
    )


def tex(text: str) -> str:
    return text.replace("_", r"\_").replace("°", r"$^\circ$")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    out, root = args.out, args.results
    out.mkdir(parents=True, exist_ok=True)

    order = surface_order()
    on_surfaces = [(s, FLAT) for s in order]
    tags = {
        (s, FLAT): "interp." if HELD_OUT.group(s) == "interpolation" else "extrap."
        for s in order
        if HELD_OUT.group(s) not in ("train", "test")
    }
    marks = {"interpolation": "$^\\dagger$", "extrapolation": "$^\\ddagger$"}
    on_features = [(FEATURE_SURFACE, FLAT)] + [(FEATURE_SURFACE, f) for f in FEATURES]
    feature_labels = ["flat"] + [describe(f) for f in FEATURES]

    fig_learning(out, root)
    fig_trajectories(out, root)
    dot_plot(
        out / "rl_surfaces.pdf",
        root,
        on_surfaces,
        [surface_name(s) for s in order],
        tuple(SHOWN),
        tags,
    )
    dot_plot(out / "rl_features.pdf", root, on_features, feature_labels, tuple(SHOWN))
    latex_table(
        out / "rl_table.tex",
        root,
        on_surfaces,
        [surface_name(s) + marks.get(HELD_OUT.group(s), "") for s in order],
        tuple(SHOWN),
        "The RL agents on every surface, on flat ground. $^\\dagger$/$^\\ddagger$: "
        "held out of the E2 mixture for interpolation/extrapolation.",
        "tab:rl-surfaces",
    )
    latex_table(
        out / "rl_features_table.tex",
        root,
        on_features,
        [tex(label) for label in feature_labels],
        tuple(SHOWN),
        "The RL agents on dry asphalt with one terrain feature between the start "
        "and the goal. No agent saw a feature in training.",
        "tab:rl-features",
    )
    print(f"wrote figures and tables to {out}")


if __name__ == "__main__":
    main()
