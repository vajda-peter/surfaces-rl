"""Candidate figures for the thesis section on contact parameters: the
directions a contact acts in for each condim (`condim.pdf`), the friction
cone and MuJoCo's two versions of it (`cones.pdf`), and a 1 kg cube pulled
sideways on dry sand with impratio 1 and 10 (`pull.pdf`).

    uv run --group thesis python scripts/friction_figures.py --out results/figures
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from figure_style import AQUA, BLUE, INK, MUTED, ORANGE, WIDTH  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

# ---------------------------------------------------------------- condim
# Cabinet projection: x to the right, y into the page at 35 degrees and
# shortened by half, z up.
ANG = np.radians(35)


def proj(p):
    p = np.atleast_2d(p)
    return np.stack(
        [p[:, 0] + 0.6 * p[:, 1] * np.cos(ANG), p[:, 2] + 0.6 * p[:, 1] * np.sin(ANG)],
        axis=1,
    )


def arrow3(ax, a, b, color, lw=1.4, both=False):
    pa, pb = proj(a)[0], proj(b)[0]
    style = "<|-|>" if both else "-|>"
    ax.add_patch(
        FancyArrowPatch(
            pa,
            pb,
            arrowstyle=style,
            mutation_scale=7,
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
        )
    )


def arc3(ax, center, u, v, radius, color, start=-40, end=230, lw=1.6):
    """A circular arc about the axis u x v, drawn in 3D and projected, with
    an arrowhead at its end."""
    t = np.radians(np.linspace(start, end, 80))
    pts = center + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))
    xy = proj(pts)
    ax.plot(*xy[:-3].T, color=color, lw=lw, zorder=6, solid_capstyle="butt")
    ax.add_patch(
        FancyArrowPatch(
            xy[-4],
            xy[-1],
            arrowstyle="-|>",
            mutation_scale=7,
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=6,
        )
    )


def draw_wheel(ax, r=1.0, w=0.5):
    """A wheel with its axle along y, touching the ground at the origin."""
    t = np.linspace(0, 2 * np.pi, 200)
    ring = lambda y: np.stack([r * np.cos(t), np.full_like(t, y), r + r * np.sin(t)], 1)  # noqa: E731
    back, front = proj(ring(w / 2)), proj(ring(-w / 2))
    ax.add_patch(Polygon(back, fc="#f2f2f2", ec=MUTED, lw=0.6, zorder=2))
    # The tread between the faces: a band along the shift between them,
    # bounded by the two tangent lines.
    cb, cf = proj([0, w / 2, r])[0], proj([0, -w / 2, r])[0]
    s = (cb - cf) / np.linalg.norm(cb - cf)
    n = np.array([-s[1], s[0]]) * r
    ax.add_patch(
        Polygon([cf + n, cb + n, cb - n, cf - n], fc="#f2f2f2", ec="none", zorder=2)
    )
    for sign in (1, -1):
        ax.plot(
            *np.stack([cf + sign * n, cb + sign * n]).T, color=MUTED, lw=0.6, zorder=2
        )
    ax.add_patch(Polygon(front, fc="#f7f7f7", ec=MUTED, lw=0.6, zorder=2, alpha=0.6))


def draw_ground(ax, half=1.6):
    g = np.array(
        [[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]]
    )
    ax.add_patch(Polygon(proj(g), fc="#e9e8e4", ec="none", zorder=1))


def fig_condim(out: Path) -> None:
    steps = [
        ("condim 1", "normal"),
        ("condim 3", "+ sliding"),
        ("condim 4", "+ torsional"),
        ("condim 6", "+ rolling"),
    ]
    colors = [INK, BLUE, AQUA, ORANGE]
    old = "#b9b8b4"
    o = np.zeros(3)
    ex, ey, ez = np.eye(3)
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.45))
    fig.subplots_adjust(0, 0, 1, 0.8, wspace=0.02)
    for k, (ax, (title, sub)) in enumerate(zip(axes, steps)):
        draw_ground(ax)
        draw_wheel(ax, r=0.8, w=0.45)
        c = lambda i: colors[i] if i == k else old  # noqa: E731
        # 1: normal
        arrow3(ax, o, 0.9 * ez, c(0))
        if k >= 1:  # 3: the two sliding directions
            arrow3(ax, -1.25 * ex, 1.25 * ex, c(1), both=True)
            arrow3(ax, -1.5 * ey, 1.5 * ey, c(1), both=True)
        # A ring around an arrow means turning about that arrow.
        if k >= 2:  # 4: twisting about the normal
            arc3(ax, 0.6 * ez, ex, ey, 0.3, c(2), start=200, end=470)
        if k >= 3:  # 6: rolling about the two axes in the ground
            arc3(
                ax, -1.15 * ey, ex, ez, 0.3, c(3), start=-120, end=170
            )  # about y: how the wheel rolls
            arc3(ax, 0.95 * ex, ey, ez, 0.3, c(3), start=-120, end=170)  # about x
        ax.plot(0, 0, "o", color=ORANGE, ms=3.5, zorder=7)
        ax.set_title(f"{title}\n{sub}", fontsize=8, color=INK, linespacing=1.2)
        ax.set_xlim(-1.85, 2.25)
        ax.set_ylim(-0.75, 1.85)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.savefig(out / "condim.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- cones
def fig_cones(out: Path, mu=0.6, crr=0.25, mu_loam=1.0) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
    fig.subplots_adjust(0.02, 0.17, 0.99, 0.86, wspace=0.45)

    # (a) side view: the cone of allowed forces
    ax = axes[0]
    h = 1.0
    ax.add_patch(
        Polygon([(0, 0), (-mu * h, h), (mu * h, h)], fc=AQUA, alpha=0.18, ec="none")
    )
    ax.plot([-mu * h, 0, mu * h], [h, 0, h], color=AQUA, lw=1.2)
    ax.annotate(
        "", (0, 0.8), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2)
    )
    ax.text(-0.2, 0.45, "$N$", color=INK, fontsize=8)
    ax.annotate(
        "", (0.35, 0.8), (0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2)
    )
    ax.text(0.1, 0.88, "holds", color=BLUE, fontsize=7)
    ax.annotate(
        "",
        (0.75, 0.55),
        (0, 0),
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2),
    )
    ax.text(0.73, 0.38, "slides", color=ORANGE, fontsize=7)
    ax.plot([0, mu * h], [h, h], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(mu * h / 2, h + 0.04, r"$\mu N$", color=MUTED, fontsize=7, ha="center")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.8, 1.05)
    ax.set_ylim(-0.08, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) side view", fontsize=8, color=INK)

    # (b) seen from above: the circle and MuJoCo's pyramid
    ax = axes[1]
    t = np.linspace(0, 2 * np.pi, 200)
    ax.fill(np.cos(t), np.sin(t), color=AQUA, alpha=0.18, lw=0)
    ax.plot(np.cos(t), np.sin(t), color=AQUA, lw=1.2, label="elliptic")
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], color=ORANGE, lw=1.2, label="pyramidal")
    d = 1 / np.sqrt(2)
    ax.plot([0, d], [0, d], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.plot([d, 0.5], [d, 0.5], "o", color=INK, ms=2.5)
    ax.text(d + 0.05, d + 0.05, "1", fontsize=7, color=INK)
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

    # (c) elliptic cone: sliding and rolling share one limit
    ax = axes[2]
    x = crr / mu_loam
    t = np.linspace(0, np.pi / 2, 100)
    ax.fill_between(np.cos(t), np.sin(t), color=AQUA, alpha=0.18, lw=0)
    ax.plot(np.cos(t), np.sin(t), color=AQUA, lw=1.2)
    y = np.sqrt(1 - x**2)
    ax.plot([x, x], [0, y], color=ORANGE, lw=1.2)
    ax.plot(x, y, "o", color=ORANGE, ms=3)
    ax.axhline(1, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.text(x + 0.04, y - 0.13, f"{y:.2f}", fontsize=7, color=ORANGE)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1.12)
    ax.set_aspect("equal")
    ax.set_xticks([0, x, 1], ["0", f"{x:.2f}", "1"])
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


def pull(mu, tc, impratio, rate=0.05, top=0.9):
    """Pull a resting 1 kg cube with 10 cm edges sideways with a force that
    grows by `rate` times its weight per second, as the pull test of
    calibration.py does; return pull / weight and the cube's speed."""
    model = mujoco.MjModel.from_xml_string(
        PULL_XML.format(mu=mu, tc=tc, impratio=impratio)
    )
    data = mujoco.MjData(model)
    cube = model.body("cube").id
    weight = model.body_subtreemass[cube] * -model.opt.gravity[2]
    while data.time < 3.0:  # settle into the soft ground
        mujoco.mj_step(model, data)
    t0 = data.time
    ratio, speed = [], []
    while (r := rate * (data.time - t0)) < top:
        data.xfrc_applied[cube, 0] = r * weight
        mujoco.mj_step(model, data)
        ratio.append(r)
        speed.append(data.qvel[0])
    return np.array(ratio), np.array(speed)


def fig_pull(out: Path, mu=0.70, tc=0.236) -> None:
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
    for impratio, color in [(1, ORANGE), (10, BLUE)]:
        r, v = pull(mu, tc, impratio)
        ax.plot(r, 100 * v, color=color, label=f"impratio {impratio}")
        print(
            f"impratio {impratio}: 1 cm/s at pull/weight = {r[np.argmax(v > 0.01)]:.2f}"
        )
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 6)
    ax.set_xlabel("sideways pull / weight")
    ax.set_ylabel("speed (cm/s)")
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(out / "pull.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    out = p.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_condim(out)
    fig_cones(out)
    fig_pull(out)
