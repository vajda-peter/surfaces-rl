"""Figures and tables for the thesis chapter on surface parameters.

    uv run --group thesis python scripts/surface_figures.py --out results/figures

Writes PDF figures and a LaTeX table (`materials_table.tex`) that the
chapter includes, so every number in the chapter is regenerated from code.
The material gallery renders offscreen; on a headless Linux machine run
with MUJOCO_GL=osmesa (or egl).
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from figure_style import (
    AQUA,
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    WIDTH,
    YELLOW,
    surface_name,
)

from surfaces_rl.calibration import (
    calibrate,
    drop_test,
    measure_sinkage,
    verify,
    wheel_contact,
)
from surfaces_rl.scene import build_scene
from surfaces_rl.spec import new_spec
from surfaces_rl.srf import MATERIALS, ContactMaterial, flat
from surfaces_rl.srf.materials import TOO_SOFT
from surfaces_rl.srf.textures import APPEARANCES
from surfaces_rl.vehicles import WHEELS, build_car


def box_sinkage(solref: tuple[float, float], mass: float) -> float:
    box = new_spec("box")
    body = box.worldbody.add_body(name="b", pos=[0, 0, 0.05])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05] * 3, mass=mass)
    model = build_scene(flat(ContactMaterial(solref=solref)), box).compile()
    data = mujoco.MjData(model)
    for _ in range(round(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return max(-c.dist for c in data.contact[: data.ncon])


def fig_sinkage(out: Path) -> None:
    """Sinkage vs solref time constant: car vs boxes of 0.1 and 10 kg."""
    tcs = np.geomspace(0.004, 0.4, 14)
    car = [measure_sinkage(ContactMaterial(solref=(tc, 1.0))) * 1e3 for tc in tcs]
    light = [box_sinkage((tc, 1.0), 0.1) * 1e3 for tc in tcs]
    heavy = [box_sinkage((tc, 1.0), 10.0) * 1e3 for tc in tcs]

    fig, ax = plt.subplots(figsize=(4.8, 2.3))
    ax.loglog(tcs, car, color=BLUE, marker="o", label="test car (2.4 kg)")
    ax.loglog(tcs, light, color=ORANGE, marker="s", label="box, 0.1 kg")
    ax.loglog(tcs, heavy, color=AQUA, marker="x", linestyle="none", label="box, 10 kg")
    wheel = wheel_contact()
    for name in ("dry_sand", "sandy_loam", "clay"):
        z = MATERIALS[name].targets(wheel).sinkage * 1e3
        ax.axhline(z, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(0.0042, z * 1.08, name.replace("_", " "), color=MUTED, fontsize=8)
    ax.set_xlabel("solref time constant (s)")
    ax.set_ylabel("static sinkage (mm)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "sinkage_vs_timeconst.pdf")
    plt.close(fig)


def fig_drop(out: Path) -> None:
    """Drop from 10 cm: rebound and peak penetration vs damping ratio."""
    ratios = [0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.8, 2.5))
    for tc, color, label in ((0.02, BLUE, "timeconst 0.02 s"), (0.1, ORANGE, "0.1 s")):
        runs = [drop_test(ContactMaterial(solref=(tc, r))) for r in ratios]
        ax1.plot(
            ratios, [d.rebound for d in runs], color=color, marker="o", label=label
        )
        ax2.plot(
            ratios, [d.max_penetration * 1e3 for d in runs], color=color, marker="o"
        )
    ax1.set_xscale("log")
    ax2.set_xscale("log")
    for ax in (ax1, ax2):
        ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
        ax.minorticks_off()
        ax.axvline(1.0, color=MUTED, linewidth=0.8, linestyle="--")
        ax.set_xlabel("solref damping ratio")
    ax1.set_ylabel("rebound height / drop height")
    ax2.set_ylabel("peak penetration (mm)")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(out / "drop_vs_dampratio.pdf")
    plt.close(fig)


def fig_calibration(out: Path, verified) -> None:
    """Measured vs target rolling resistance and friction for every material."""
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.5))
    for ax, key, target_key, label in (
        (
            axes[0],
            "rolling_resistance",
            "rolling_resistance",
            "rolling resistance $C_{rr}$",
        ),
        (axes[1], "friction", "friction", "friction coefficient $\\mu$"),
    ):
        for soft, color, name in ((False, BLUE, "rigid"), (True, ORANGE, "soil")):
            pts = [
                (getattr(v.targets, target_key), getattr(v, key))
                for v in verified
                if (v.targets.sinkage is not None) == soft
            ]
            x, y = zip(*pts)
            ax.plot(x, y, color=color, marker="o", linestyle="none", label=name)
        lim = max(
            max(getattr(v, key), getattr(v.targets, target_key)) for v in verified
        )
        ax.plot([0, lim * 1.05], [0, lim * 1.05], color=MUTED, linewidth=0.8)
        ax.set_xlabel(f"target {label}")
        ax.set_ylabel(f"simulated {label}")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "calibration_quality.pdf")
    plt.close(fig)


def fig_drive(out: Path) -> None:
    """Forward speed at full throttle from standstill on four materials."""
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    for name, color in (
        ("asphalt_dry", BLUE),
        ("sandy_loam", ORANGE),
        ("dry_sand", AQUA),
        ("ice", YELLOW),
    ):
        model = build_scene(flat(calibrate(MATERIALS[name])), build_car()).compile()
        data = mujoco.MjData(model)
        data.ctrl[model.actuator("car/throttle").id] = 1.0
        t, v = [], []
        for i in range(round(3.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            if i % 10 == 0:
                t.append(data.time)
                v.append(data.sensor("car/vel").data[0])
        ax.plot(t, v, color=color, label=name.replace("_", " "))
    ax.set_xlim(0, 3.0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("forward speed (m/s)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "drive_speed.pdf")
    plt.close(fig)


def wheel_depth_while_driving(contact: ContactMaterial) -> tuple[np.ndarray, ...]:
    """Mean deepest wheel penetration over 9 s: rest, 3 s full throttle, rest."""
    model = build_scene(flat(contact), build_car()).compile()
    data = mujoco.MjData(model)
    wheels = {model.geom(f"car/{w}").id for w in WHEELS}
    throttle = model.actuator("car/throttle").id
    t, depth = [], []
    while data.time < 9.0:
        data.ctrl[throttle] = 1.0 if 3.0 <= data.time < 6.0 else 0.0
        mujoco.mj_step(model, data)
        deepest = dict.fromkeys(wheels, 0.0)
        for c in data.contact[: data.ncon]:
            g = c.geom1 if c.geom1 in wheels else c.geom2
            if g in wheels:
                deepest[g] = max(deepest[g], -c.dist)
        t.append(data.time)
        depth.append(1e3 * np.mean(list(deepest.values())))
    return np.array(t), np.array(depth)


def fig_lift(out: Path) -> None:
    """Rolling friction lifts the car out of dry sand while it drives."""
    contact = calibrate(MATERIALS["dry_sand"])
    fig, ax = plt.subplots(figsize=(WIDTH, 1.7), layout="constrained")
    ax.axvspan(3.0, 6.0, color=GRID, alpha=0.6, linewidth=0)
    ax.text(4.5, 12.4, "full throttle", ha="center", fontsize=7, color=MUTED)
    for condim, color in ((3, ORANGE), (6, BLUE)):
        t, depth = wheel_depth_while_driving(replace(contact, condim=condim))
        keep = t >= 2.0
        ax.plot(t[keep], depth[keep], color=color, lw=1.2, label=f"condim {condim}")
    ax.set_xlim(2.0, 9.0)
    ax.set_ylim(0, 14)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("wheel depth (mm)")
    ax.legend(loc="center right", fontsize=7)
    fig.savefig(out / "rolling_lift.pdf")
    plt.close(fig)


def fig_gallery(out: Path) -> None:
    """The car standing on every library material, seen from behind."""
    names = list(MATERIALS)
    cols = 5  # 3 rows; tiles as large as in 4 x 4, and one row shorter
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.0, 5.0 * rows / cols * 0.8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        surface = flat(calibrate(MATERIALS[name]), appearance=APPEARANCES[name])
        model = build_scene(surface, build_car()).compile()
        data = mujoco.MjData(model)
        for _ in range(250):  # let the car settle into soft ground
            mujoco.mj_step(model, data)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = data.body("car/chassis").xpos
        cam.distance, cam.azimuth, cam.elevation = 0.9, 200.0, -30.0
        with mujoco.Renderer(model, 240, 300) as renderer:
            renderer.update_scene(data, camera=cam)
            ax.imshow(renderer.render())
        # the material's key, as the thesis tables print it
        ax.set_title(name, fontsize=7, color=INK, pad=2, family="monospace")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "material_gallery.pdf", dpi=300)
    plt.close(fig)


def latex_table(out: Path, verified) -> None:
    def tex(name: str) -> str:
        return surface_name(name)

    rows = []
    for v in verified:
        t = v.targets
        z_t = "rigid" if t.sinkage is None else f"{t.sinkage * 1e3:.2f}"
        rows.append(
            f"{tex(v.material.name)} & {v.contact.solref[0]:.3f} & "
            f"{v.contact.friction[2] * 1e3:.2f} & {z_t} & {v.sinkage * 1e3:.2f} & "
            f"{t.rolling_resistance:.3f} & {v.rolling_resistance:.3f} & "
            f"{t.friction:.2f} & {v.friction:.2f} \\\\"
        )
    wheel = wheel_contact()
    too_soft = ", ".join(
        f"{tex(m.name)} ({m.targets(wheel).sinkage * 1e3:.0f}\\,mm)"
        for m in TOO_SOFT.values()
    )
    (out / "materials_table.tex").write_text(
        "% Generated by scripts/surface_figures.py -- do not edit by hand.\n"
        "\\begin{table}[ht]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{lrrrrrrrr}\n\\toprule\n"
        " & \\multicolumn{2}{c}{MuJoCo} & \\multicolumn{2}{c}{sinkage (mm)} & "
        "\\multicolumn{2}{c}{$C_{rr}$} & \\multicolumn{2}{c}{$\\mu$} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
        "material & $t_c$ (s) & roll (mm) & target & sim & target & sim & target & sim"
        " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
        "\\caption{Calibrated library materials for the RC car "
        f"(wheel load {wheel.load:.2f}\\,N). Soils too soft for the car and left out: "
        f"{too_soft}.}}\n"
        "\\label{tab:materials}\n\\end{table}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    verified = [verify(m) for m in MATERIALS.values()]
    latex_table(out, verified)
    fig_calibration(out, verified)
    fig_sinkage(out)
    fig_drop(out)
    fig_drive(out)
    fig_lift(out)
    fig_gallery(out)
    print(f"wrote figures and table to {out}")


if __name__ == "__main__":
    main()
