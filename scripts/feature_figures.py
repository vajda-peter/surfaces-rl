"""Figures and tables for the thesis chapter on terrain features.

    uv run --group thesis python scripts/feature_figures.py --out results/figures

Writes a gallery of the terrain features (`feature_gallery.pdf`) and the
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
from figure_style import INK, WIDTH

from surfaces_rl.calibration import calibrate, ground_clearance, wheel_contact
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, Gap, Patch, Pothole, Rough, Slope, Step, course
from surfaces_rl.srf.textures import APPEARANCES
from surfaces_rl.traversability import SWEEPS, TABLE_MATERIALS, limits
from surfaces_rl.vehicles import CarParams, build_car


def fig_gallery(out: Path) -> None:
    """Each terrain feature with the test car standing before it.

    The features are the ones the RL agents are tested on (FEATURES in
    rl/experiments.py), plus a patch of ice. For the picture only, the track
    is 0.6 m wide instead of 2 m, so the features show in profile, and its
    checkerboard has 10 cm squares instead of 50 cm, so the relief shows.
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
        for _ in range(250):  # let the car settle onto the track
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


def latex_table(out: Path) -> None:
    """The traversability limits of every sweep, per material."""
    wheel = wheel_contact()
    rows = []
    for name in TABLE_MATERIALS:
        material = MATERIALS[name]
        targets = material.targets(wheel)
        found = limits(calibrate(material, ground=course))
        cells = []
        for s in SWEEPS:
            value = found[s.label]
            # Soils are calibrated on boxes, not on height fields.
            on_hfield = isinstance(s.make(s.lo), (Pothole, Rough))
            mark = "$^\\dagger$" if material.soil is not None and on_hfield else ""
            if value is None:
                cells.append("--")
            elif value >= s.hi:
                cells.append(f"$\\geq${value * s.scale:.0f}{mark}")
            else:
                cells.append(f"{value * s.scale:.1f}{mark}")
        rows.append(
            f"{name.replace('_', r'\_')} & {targets.friction:.2f} & "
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
        "soil on a height field, where its softness is not calibrated; "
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
        "--only", nargs="*", choices=("gallery", "table"), help="subset to generate"
    )
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if not args.only or "gallery" in args.only:
        fig_gallery(out)
    if not args.only or "table" in args.only:
        latex_table(out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
