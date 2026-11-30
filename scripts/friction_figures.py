"""Figures for the thesis section on contact parameters in Chapter 2:

    cones.pdf  the friction cone, MuJoCo's elliptic vs pyramidal approximation,
               and the shared sliding/rolling limit on an elliptic cone
    pull.pdf   a 1 kg cube pulled sideways on dry sand with impratio 1 and 10

    uv run --group thesis python scripts/friction_figures.py --out results/figures

The contact-direction figure (`condim.pdf`) is rendered in Blender by
`scripts/condim_blender.py`.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from figure_style import AQUA, BLUE, INK, MUTED, ORANGE, WIDTH
from matplotlib.patches import Polygon

# Calibrated dry sand parameters (from `surfaces-rl materials`): mu = 0.70,
# solref time constant = 0.236 s.
DRY_SAND_MU = 0.70
DRY_SAND_TIMECONST = 0.236

# ---------------------------------------------------------------- cones


def fig_cones(
    out: Path, mu: float = 0.6, crr: float = 0.25, mu_loam: float = 1.0
) -> None:
    """Draw the friction cone, elliptic vs pyramidal cross-section, and coupling."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
    fig.subplots_adjust(0.02, 0.17, 0.99, 0.86, wspace=0.45)

    # (a) Side view: allowed contact forces lie inside the cone.
    ax = axes[0]
    height = 1.0
    ax.add_patch(
        Polygon(
            [(0, 0), (-mu * height, height), (mu * height, height)],
            fc=AQUA,
            alpha=0.18,
            ec="none",
        )
    )
    ax.plot([-mu * height, 0, mu * height], [height, 0, height], color=AQUA, lw=1.2)
    ax.annotate(
        "", (0, 0.8), (0, 0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.2}
    )
    ax.text(-0.2, 0.45, "$N$", color=INK, fontsize=8)
    ax.annotate(
        "",
        (0.35, 0.8),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.2},
    )
    ax.text(0.1, 0.88, "holds", color=BLUE, fontsize=7)
    ax.annotate(
        "",
        (0.75, 0.55),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 1.2},
    )
    ax.text(0.73, 0.38, "slides", color=ORANGE, fontsize=7)
    ax.plot([0, mu * height], [height, height], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(
        mu * height / 2,
        height + 0.04,
        r"$\mu N$",
        color=MUTED,
        fontsize=7,
        ha="center",
    )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.8, 1.05)
    ax.set_ylim(-0.08, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) side view", fontsize=8, color=INK)

    # (b) Seen from above: circular elliptic cross-section vs pyramidal diamond.
    ax = axes[1]
    angles = np.linspace(0, 2 * np.pi, 200)
    ax.fill(np.cos(angles), np.sin(angles), color=AQUA, alpha=0.18, lw=0)
    ax.plot(np.cos(angles), np.sin(angles), color=AQUA, lw=1.2, label="elliptic")
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=ORANGE, lw=1.2, label="pyramidal")
    diag = 1 / np.sqrt(2)
    ax.plot([0, diag], [0, diag], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.plot([diag, 0.5], [diag, 0.5], "o", color=INK, ms=2.5)
    ax.text(diag + 0.05, diag + 0.05, "1", fontsize=7, color=INK)
    ax.text(0.51, 0.18, "0.71", fontsize=7, color=INK, ha="center")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=6, length=2)
    ax.set_xlabel(r"friction along $x$ / $\mu N$", fontsize=7, labelpad=1)
    ax.set_ylabel(r"along $y$ / $\mu N$", fontsize=7, labelpad=1)
    ax.text(0.93, -1.05, "elliptic", fontsize=7, color=AQUA, ha="center")
    ax.text(0.0, -0.5, "pyramidal", fontsize=6.5, color=ORANGE, ha="center")
    ax.set_title("(b) from above", fontsize=8, color=INK)

    # (c) Elliptic cone: sliding and rolling share one combined limit.
    ax = axes[2]
    sliding_share = crr / mu_loam
    quarter = np.linspace(0, np.pi / 2, 100)
    ax.fill_between(np.cos(quarter), np.sin(quarter), color=AQUA, alpha=0.18, lw=0)
    ax.plot(np.cos(quarter), np.sin(quarter), color=AQUA, lw=1.2)
    rolling_share = float(np.sqrt(1 - sliding_share**2))
    ax.plot([sliding_share, sliding_share], [0, rolling_share], color=ORANGE, lw=1.2)
    ax.plot(sliding_share, rolling_share, "o", color=ORANGE, ms=3)
    ax.axhline(1, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(
        sliding_share + 0.04,
        rolling_share - 0.13,
        f"{rolling_share:.2f}",
        fontsize=7,
        color=ORANGE,
    )
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1.12)
    ax.set_aspect("equal")
    ax.set_xticks([0, sliding_share, 1], ["0", f"{sliding_share:.2f}", "1"])
    ax.set_yticks([0, 1])
    ax.tick_params(labelsize=6, length=2)
    ax.set_xlabel(r"sliding force / $\mu N$", fontsize=7, labelpad=1)
    ax.set_ylabel("rolling torque / limit", fontsize=7, labelpad=1)
    ax.set_title("(c) sliding and rolling", fontsize=8, color=INK)

    fig.savefig(out / "cones.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- pull test

PULL_XML = """
<mujoco>
  <option timestep="0.002" cone="elliptic" impratio="{impratio}"/>
  <worldbody>
    <geom name="ground" type="plane" size="5 5 0.1" priority="1"
          friction="{mu} 0.005 0.0001" solref="{tc} 1"/>
    <body name="cube" pos="0 0 0.2">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def pull(
    mu: float, tc: float, impratio: float, rate: float = 0.05, top: float = 0.9
) -> tuple[np.ndarray, np.ndarray]:
    """Pull a resting 1 kg cube (10 cm side) sideways with a ramp force.

    The force grows by `rate` times the cube's weight per second, matching
    `calibration.pull_test`; returns (pull / weight, forward speed).
    """
    model = mujoco.MjModel.from_xml_string(
        PULL_XML.format(mu=mu, tc=tc, impratio=impratio)
    )
    data = mujoco.MjData(model)
    cube = model.body("cube").id
    weight = float(model.body_subtreemass[cube] * -model.opt.gravity[2])
    while data.time < 3.0:  # settle into the soft ground
        mujoco.mj_step(model, data)
    t0 = data.time
    ratios, speeds = [], []
    while (ratio := rate * (data.time - t0)) < top:
        data.xfrc_applied[cube, 0] = ratio * weight
        mujoco.mj_step(model, data)
        ratios.append(ratio)
        speeds.append(float(data.qvel[0]))
    return np.array(ratios), np.array(speeds)


def fig_pull(
    out: Path, mu: float = DRY_SAND_MU, tc: float = DRY_SAND_TIMECONST
) -> None:
    """Sideways creep on dry sand under impratio 1 vs impratio 10."""
    fig, ax = plt.subplots(figsize=(WIDTH, 1.8), layout="constrained")
    ax.plot(
        [0, mu, mu],
        [0, 0, 6],
        color=MUTED,
        lw=1.2,
        ls=(0, (3, 2)),
        label="Coulomb's law",
    )
    ax.axhline(1, color=MUTED, lw=0.6)
    ax.text(0.01, 1.12, "slip threshold of the pull test", fontsize=7, color=MUTED)
    for impratio, color in ((1, ORANGE), (10, BLUE)):
        ratios, speeds = pull(mu, tc, impratio)
        ax.plot(ratios, 100 * speeds, color=color, label=f"impratio {impratio}")
        onset = ratios[int(np.argmax(speeds > 0.01))]
        print(f"impratio {impratio}: 1 cm/s at pull/weight = {onset:.2f}")
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 6)
    ax.set_xlabel("sideways pull / weight")
    ax.set_ylabel("speed (cm/s)")
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(out / "pull.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_cones(out)
    fig_pull(out)
    print(f"wrote cones.pdf and pull.pdf to {out}")


if __name__ == "__main__":
    main()
