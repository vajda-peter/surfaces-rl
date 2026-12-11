"""Figures and tables for the thesis chapter on terrain features.

    uv run --group thesis python scripts/feature_figures.py --out results/figures

Writes a gallery of the terrain features (`feature_gallery.pdf`), the car
stuck just above its limits (`feature_stops.pdf`) and the
traversability table (`features_table.tex`): the largest step, gap, slope,
pothole and rough ground the car gets past on several materials, found by
driving over them (`surfaces_rl.traversability`). The table takes about a
minute and a half on an M1. The gallery renders offscreen; on a headless
Linux machine run with MUJOCO_GL=osmesa (or egl).
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from figure_style import INK, WIDTH, surface_name

from surfaces_rl.calibration import calibrate, ground_clearance, wheel_contact
from surfaces_rl.scene import build_scene, quat_yaw
from surfaces_rl.srf import (
    MATERIALS,
    ContactMaterial,
    Gap,
    Patch,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
)
from surfaces_rl.srf.features import Feature
from surfaces_rl.srf.textures import APPEARANCES
from surfaces_rl.traversability import (
    FINISH,
    K_HEADING,
    K_LATERAL,
    SWEEPS,
    TABLE_MATERIALS,
    material_limits,
)
from surfaces_rl.vehicles import CarParams, build_car


PICTURE_WIDTH = 0.6  # m; course width in the pictures, so features show in profile
CHECKER = (0.78, 0.77, 0.73)  # light checkerboard, so shading shows the relief


def _picture_model(surface: mujoco.MjSpec) -> mujoco.MjModel:
    """Scene with the car, lit for a picture: light ground, low raking sun.

    The default dark checkerboard and overhead sun hide the relief of
    height fields; a light ground and a sun low along the course make
    bumps and hole walls cast visible shading. Visual only.
    """
    for texture in surface.textures:
        if texture.name == "look_plain":
            texture.rgb1 = CHECKER
            texture.rgb2 = [c * 0.85 for c in CHECKER]
    for material in surface.materials:
        if material.name == "look_plain":
            material.texrepeat = [5, 5]  # per metre: 10 cm squares
    model = build_scene(surface, build_car()).compile()
    sun = model.light("sun").id
    model.light_dir[sun] = [0.75, 0.35, -0.55] / np.linalg.norm([0.75, 0.35, -0.55])
    model.vis.headlight.diffuse[:] = 0.25
    model.vis.headlight.ambient[:] = 0.25
    return model


def _fit(model: mujoco.MjModel, span: float, aspect: float = 360 / 270) -> float:
    """Camera distance at which `span` m across fills the picture's width."""
    half_fov = math.radians(model.vis.global_.fovy) / 2
    return span / (2 * math.tan(half_fov) * aspect)


def _render(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lookat: tuple[float, float, float],
    distance: float,
    elevation: float = -8.0,
    azimuth: float = 90.0,
    size: tuple[int, int] = (270, 360),
) -> np.ndarray:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    with mujoco.Renderer(model, *size) as renderer:
        renderer.update_scene(data, camera=cam)
        return renderer.render()


def fig_gallery(out: Path) -> None:
    """Each terrain feature with the test car standing before it.

    The features are the ones the RL agents are tested on (FEATURES in
    rl/experiments.py), plus a patch of ice. For the picture only, the
    course is PICTURE_WIDTH wide instead of 2 m, so the features show in
    profile, and its checkerboard is light with 10 cm squares.
    """
    asphalt = calibrate(MATERIALS["asphalt_dry"], ground=course)
    ice = calibrate(MATERIALS["ice"], ground=course)
    # label: (feature, lookat_x, lookat_z, distance, azimuth, elevation)
    features = {
        "step, 2.5 cm": (Step(0.025, run=0.6), 0.24, 0.025, 1.15, 66.0, -18.0),
        "slope, 12°, 8 cm high": (
            Slope(angle=0.21, height=0.08, top=0.3),
            0.40,
            0.04,
            1.46,
            70.0,
            -16.0,
        ),
        "gap, 8 cm": (Gap(0.08), 0.18, 0.01, 1.08, 66.0, -23.0),
        "rough ground, 4 cm": (Rough(0.04, run=0.9), 0.36, 0.02, 1.32, 66.0, -22.0),
        "pothole, 2 cm deep": (
            Pothole(0.02, diameter=0.3),
            0.22,
            0.01,
            1.12,
            66.0,
            -36.0,
        ),
        "patch of ice": (
            Patch(0.6, material=ice, appearance=APPEARANCES["ice"]),
            0.30,
            0.01,
            1.24,
            66.0,
            -26.0,
        ),
    }
    cols = 3
    rows = -(-len(features) // cols)
    panel_w, panel_h = 720, 480
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(WIDTH, WIDTH * rows / cols * (panel_h / panel_w) + 0.35),
        gridspec_kw={"wspace": 0.05, "hspace": 0.18},
    )
    fig.subplots_adjust(0.0, 0.01, 1.0, 0.93)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (label, (feature, lx, lz, distance, azimuth, elevation)) in zip(
        axes.flat, features.items()
    ):
        surface = course(asphalt, [feature], width=0.6, first=0.36, finish=1.0)
        for material in surface.materials:
            if material.name == "look_plain":
                material.texrepeat = [5, 5]  # per metre: 10 cm squares
        spec = build_scene(surface, build_car())
        spec.visual.global_.offwidth = panel_w
        spec.visual.global_.offheight = panel_h
        spec.visual.quality.shadowsize = 4096
        # Pure white background so all six panels blend cleanly onto the page.
        for tex in spec.textures:
            if tex.name == "sky":
                tex.rgb1 = [1.0, 1.0, 1.0]
                tex.rgb2 = [1.0, 1.0, 1.0]
        for geom in spec.geoms:
            if geom.name == "surface/floor":
                geom.group = 3  # hidden in the render (no horizon seam)
        # Keep the ice texture's blue tone crisp against the white studio backdrop.
        for mat in spec.materials:
            if "ice" in mat.name:
                mat.reflectance = 0.05
                mat.specular = 0.45
        # Angled key light to bring out step edges, rough ridges and pothole walls.
        for light in spec.lights:
            light.dir = [-0.55, 0.45, -0.70]
            light.diffuse = [0.80, 0.80, 0.80]
            light.ambient = [0.30, 0.30, 0.30]
            light.castshadow = True
        model = spec.compile()
        data = mujoco.MjData(model)
        for _ in range(250):  # let the car settle onto the course
            mujoco.mj_step(model, data)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (lx, 0.0, lz)
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        option.sitegroup[0] = 0
        with mujoco.Renderer(model, panel_h, panel_w) as renderer:
            renderer.update_scene(data, camera=cam, scene_option=option)
            ax.imshow(renderer.render(), interpolation="none")
        ax.set_title(label, fontsize=8, color=INK, pad=3)
    fig.savefig(out / "feature_gallery.pdf", dpi=300)
    plt.close(fig)


def _drive_and_stop(
    feature: Feature, contact: ContactMaterial, seconds: float = 6.0
) -> tuple[mujoco.MjModel, mujoco.MjData, float]:
    """Drive at full throttle over `feature` as `traversability.drive_course`
    does, on a picture-width course, and return the state after `seconds`
    together with the feature's start x."""
    surface = course(contact, [feature], width=PICTURE_WIDTH, finish=FINISH)
    model = _picture_model(surface)
    data = mujoco.MjData(model)
    data.ctrl[model.actuator("car/throttle").id] = 1.0
    steer = model.actuator("car/steer").id
    max_steer = CarParams().max_steer
    while data.time < seconds:
        y = data.sensor("car/pos").data[1]
        yaw = quat_yaw(data.sensor("car/quat").data)
        data.ctrl[steer] = np.clip(
            -(K_LATERAL * y + K_HEADING * yaw), -max_steer, max_steer
        )
        mujoco.mj_step(model, data)
    return model, data, float(model.site("surface/feature0").pos[0])


def fig_stops(out: Path) -> None:
    """Where the car stops just above its traversability limits on dry asphalt.

    Each feature is one bisection step larger than its limit in the table,
    so the picture shows what ends the run: the chassis against a step, on
    the crest of a slope, on the far edge of a gap, and the front wheels
    against the far wall of a pothole.
    """
    asphalt = calibrate(MATERIALS["asphalt_dry"], ground=course)
    # label: (feature, seconds driven, camera x relative to the chassis,
    # elevation, distance, azimuth). The camera aims at what stops the car.
    # The pothole is rendered at 2.5 s: on the narrow picture course the car,
    # stuck from 1.5 s on, wriggles out after about 3 s, which it does not
    # on the 2 m course of the measurement.
    panels = {
        "step, 32.4 mm": (Step(0.0324), 6.0, 0.12, -6, 0.75, 90),
        "slope, 20°": (Slope(math.radians(20.1), height=0.3), 6.0, 0.0, -6, 0.85, 90),
        "gap, 119 mm": (Gap(0.1188), 6.0, -0.12, -10, 0.75, 90),
        "pothole, 26 mm": (Pothole(0.0258, diameter=0.3), 2.5, 0.1, -35, 0.7, 150),
    }
    # Panel height from the 4:3 pictures, plus room for the titles above.
    fig, axes = plt.subplots(
        1, len(panels), figsize=(WIDTH, WIDTH / len(panels) * 270 / 360 + 0.25)
    )
    for ax, (label, (feature, seconds, dx, elevation, distance, azimuth)) in zip(
        axes, panels.items()
    ):
        model, data, x0 = _drive_and_stop(feature, asphalt, seconds)
        x, _, z = data.sensor("car/pos").data
        print(f"  {label}: chassis stops at x - x0 = {x - x0:+.2f} m", flush=True)
        lookat = (x + dx, 0.0, z - 0.03)
        image = _render(model, data, lookat, distance, elevation, azimuth, (270, 360))
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(label, fontsize=7, color=INK, pad=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "feature_stops.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def latex_table(out: Path) -> None:
    """The traversability limits of every sweep, per material."""
    wheel = wheel_contact()
    rows = []
    for name in TABLE_MATERIALS:
        material = MATERIALS[name]
        targets = material.targets(wheel)
        found = material_limits(material)
        cells = []
        for s in SWEEPS:
            value = found[s.label]
            # A soil in a pothole keeps its box calibration (1 cm grid).
            in_pothole = isinstance(s.make(s.lo), Pothole)
            mark = "$^\\dagger$" if material.soil is not None and in_pothole else ""
            if value is None:
                cells.append("--")
            elif value >= s.hi:
                cells.append(f"$\\geq${value * s.scale:.0f}{mark}")
            else:
                cells.append(f"{value * s.scale:.1f}{mark}")
        rows.append(
            f"{surface_name(name)} & {targets.friction:.2f} & "
            f"{targets.rolling_resistance:.3f} & " + " & ".join(cells) + " \\\\"
        )
        print(f"  {name}: " + ", ".join(cells), flush=True)

    p = CarParams()
    breakover = 2 * math.degrees(math.atan(2 * ground_clearance(p) / p.wheelbase))
    header = " & ".join(f"{s.label.split()[0]} ({_unit(s.unit)})" for s in SWEEPS)
    (out / "features_table.tex").write_text(
        "% Generated by scripts/feature_figures.py -- do not edit by hand.\n"
        "\\begin{table}[ht]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
        f"\\begin{{tabular}}{{lrr{'r' * len(SWEEPS)}}}\n\\toprule\n"
        f"material & $\\mu$ & $C_{{rr}}$ & {header} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\caption{Largest terrain feature the car gets past at full throttle "
        "after a 1\\,m run-up. Slope: a hill 30\\,cm high. Pothole: 30\\,cm "
        "across, wider than the car's track. Rough: peak-to-valley height of a "
        "2\\,m stretch. $\\geq$: even the largest value tried. $^\\dagger$: a "
        "soil in a pothole, whose 1\\,cm grid it cannot be calibrated on; "
        "indicative only. Car: wheel radius "
        f"{p.wheel_radius * 1e3:.0f}\\,mm, ground clearance "
        f"{ground_clearance(p) * 1e3:.0f}\\,mm, wheelbase {p.wheelbase * 1e3:.0f}\\,mm, "
        f"breakover angle {breakover:.0f}\\textdegree.}}\n"
        "\\label{tab:traversability}\n\\end{table}\n"
    )


def _unit(unit: str) -> str:
    return "\\textdegree" if unit == "deg" else unit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument(
        "--only", choices=["gallery", "stops", "table"], help="make one output only"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    makers = {"gallery": fig_gallery, "stops": fig_stops, "table": latex_table}
    for name, make in makers.items():
        if args.only in (None, name):
            make(out)
    print(f"wrote figures and table to {out}")


if __name__ == "__main__":
    main()
