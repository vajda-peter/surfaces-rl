"""Figures for the thesis chapter on MuJoCo and reinforcement learning.

    uv run --group thesis python scripts/background_figures.py --out results/figures

Writes the small cart of examples/cart.xml as MuJoCo shows it (`cart.pdf`)
and the thesis car seen from above, with its dimensions and the parts that
drive and steer it (`car.pdf`). It renders offscreen; on a headless Linux machine run with MUJOCO_GL=osmesa
(or egl).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from figure_style import AQUA, INK, WIDTH, YELLOW

from surfaces_rl.scene import build_scene
from surfaces_rl.srf import flat
from surfaces_rl.srf.textures import add_look
from surfaces_rl.vehicles import build_car

CART = Path(__file__).parent.parent / "examples" / "cart.xml"
DPI = 300
HEIGHT = 1.8  # in; with its listing, this figure has to fit on one page
# Where the axes start, on the corner of a checkerboard square, and their length.
# They span one 10 cm square, so the x and y arrows lie on the grid lines.
AXES_ORIGIN = np.array([-0.3, -0.3, 0.006])
AXES = {
    "x": (np.array([0.1, 0.0, 0.0]), (0.85, 0.15, 0.15, 1)),
    "y": (np.array([0.0, 0.1, 0.0]), (0.1, 0.65, 0.2, 1)),
    "z": (np.array([0.0, 0.0, 0.1]), (0.15, 0.3, 0.9, 1)),
}


def cart_for_the_picture() -> mujoco.MjModel:
    """The cart as written, with only visual additions.

    The file sets no colours or lights, so MuJoCo would draw grey parts on
    grey ground. For the picture only, the parts get the colours of the
    thesis car and the ground a checkerboard with 10 cm squares.
    """
    spec = mujoco.MjSpec.from_file(str(CART))
    spec.visual.global_.offwidth = round(WIDTH * DPI)
    spec.visual.global_.offheight = round(HEIGHT * DPI)
    spec.visual.quality.shadowsize = 8192
    spec.worldbody.add_light(
        pos=[0, 0, 10],
        dir=[0.3, 0.3, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=True,
    )
    floor = add_look(spec, "floor", rgb=(0.75, 0.77, 0.8))
    spec.material(floor).texrepeat = [10, 10]  # per metre: 10 cm squares
    for geom in spec.geoms:
        if geom.name == "ground":
            geom.material = floor
        else:
            is_chassis = geom.name == "box"
            geom.rgba = [0.8, 0.25, 0.2, 1] if is_chassis else [0.1, 0.1, 0.1, 1]
    return spec.compile()


def add_arrow(scene: mujoco.MjvScene, start, end, rgba) -> None:
    """Draw an arrow in this frame only; the model does not know about it."""
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        np.array(rgba, dtype=np.float32),
    )
    # MuJoCo draws an arrow at half the length it is given.
    tip = start + 2 * (end - start)
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.006, start, tip)
    scene.ngeom += 1


def in_picture(model, cam, point) -> tuple[float, float]:
    """Where a 3D point appears, as fractions from the lower left corner."""
    azimuth, elevation = np.radians(cam.azimuth), np.radians(cam.elevation)
    forward = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = point - (cam.lookat - cam.distance * forward)
    depth = relative @ forward
    half_height = np.tan(np.radians(model.vis.global_.fovy) / 2)
    return (
        0.5 + (relative @ right / depth) / (2 * half_height * WIDTH / HEIGHT),
        0.5 + (relative @ up / depth) / (2 * half_height),
    )


def fig_cart(out: Path) -> None:
    model = cart_for_the_picture()
    data = mujoco.MjData(model)
    for _ in range(250):  # let the cart settle onto the ground
        mujoco.mj_step(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.0, 0.0, 0.05)
    cam.distance, cam.azimuth, cam.elevation = 0.52, 125.0, -30.0
    height, width = round(HEIGHT * DPI), round(WIDTH * DPI)
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=cam)
        for direction, rgba in AXES.values():
            add_arrow(renderer.scene, AXES_ORIGIN, AXES_ORIGIN + direction, rgba)
        pixels = renderer.render()

    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.imshow(pixels, interpolation="none")
    for name, (direction, _) in AXES.items():
        # Just past the arrow tip, where the letter does not cover the arrow.
        x, y = in_picture(model, cam, AXES_ORIGIN + 1.25 * direction)
        ax.text(
            x,
            y,
            f"${name}$",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=10,
            color=INK,
        )
    fig.savefig(out / "cart.pdf", dpi=DPI)
    plt.close(fig)


CAR_HEIGHT = 2.1  # in
CAR_VIEW = 0.5  # m, the height of the ground the picture shows
CAR_STEER = 0.35  # rad, so that the steered front wheels show


def fig_car(out: Path) -> None:
    """The car from straight above, with front wheels steered to the left.

    The camera is orthographic, so the picture is a true-to-scale plan and
    the annotations can be drawn in metres on top of it.
    """
    surface = flat(rgb=(0.75, 0.77, 0.8))
    spec = build_scene(surface, build_car())
    spec.material("surface/ground").texrepeat = [10, 10]  # per metre: 10 cm squares
    spec.visual.global_.offwidth = round(WIDTH * DPI)
    spec.visual.global_.offheight = round(CAR_HEIGHT * DPI)
    spec.visual.global_.orthographic = True
    spec.visual.global_.fovy = CAR_VIEW  # orthographic: the view height in metres
    spec.visual.quality.shadowsize = 8192
    # Seen from straight above, the headlight's highlight would glare.
    spec.visual.headlight.specular = [0, 0, 0]
    model = spec.compile()
    data = mujoco.MjData(model)
    data.actuator("car/steer").ctrl = CAR_STEER
    for _ in range(500):  # settle onto the ground and steer
        mujoco.mj_step(model, data)

    centre = data.body("car/chassis").xpos.copy()
    cam = mujoco.MjvCamera()
    cam.lookat[:] = centre
    # Straight down, with x to the right of the picture and y up it.
    cam.distance, cam.azimuth, cam.elevation = 1.0, 90.0, -90.0
    height, width = round(CAR_HEIGHT * DPI), round(WIDTH * DPI)
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=cam)
        pixels = renderer.render()

    half_h = CAR_VIEW / 2
    half_w = half_h * WIDTH / CAR_HEIGHT
    fig = plt.figure(figsize=(WIDTH, CAR_HEIGHT))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.imshow(
        pixels,
        interpolation="none",
        extent=(-half_w, half_w, -half_h, half_h),  # metres from the chassis centre
    )
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-half_h, half_h)

    def wheel(name):
        return data.body(f"car/{name}").xpos[:2] - centre[:2]

    rl, rr = wheel("rear_left"), wheel("rear_right")
    fl, fr = wheel("front_left"), wheel("front_right")
    small = {"fontsize": 7.5, "color": INK}

    def dimension(a, b, text, offset, side):
        """A dimension line from a to b, moved by `offset`, labelled on `side`."""
        a, b = np.asarray(a) + offset, np.asarray(b) + offset
        ax.annotate(
            "",
            a,
            b,
            arrowprops={
                "arrowstyle": "<->",
                "color": INK,
                "lw": 0.7,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        mid = (a + b) / 2
        ha, va = side
        ax.text(*mid, text, ha=ha, va=va, **small)

    # Wheelbase below the car, track to its left, chassis length above it.
    dimension((rr[0], -0.175), (fr[0], -0.175), "wheelbase 30 cm", 0, ("center", "top"))
    dimension((-0.26, rr[1]), (-0.26, rl[1]), "", 0, ("right", "center"))
    ax.text(
        -0.275,
        0,
        "track\n24 cm",
        ha="right",
        va="center",
        multialignment="right",
        **small,
    )
    dimension((-0.2, 0.17), (0.2, 0.17), "chassis 40 × 20 cm", 0, ("center", "bottom"))
    for x in (rr[0], fr[0]):  # extension lines down from the axles
        ax.plot([x, x], [-0.14, -0.185], color=INK, lw=0.4)
    for y in (rr[1], rl[1]):  # and out from the rear wheels
        ax.plot([-0.27, rr[0] - 0.06], [y, y], color=INK, lw=0.4)
    for x in (-0.2, 0.2):
        ax.plot([x, x], [0.105, 0.18], color=INK, lw=0.4)

    # The tendon joins the two rear wheels; drawn over the chassis, which hides it.
    ax.plot(*np.array([rl, rr]).T, color=YELLOW, lw=1.6, ls=(0, (3, 1.5)))
    ax.plot(*np.array([rl, rr]).T, "o", color=YELLOW, ms=3)
    ax.annotate(
        "tendon: one motor\ndrives both rear wheels",
        xy=(rr[0], -0.04),
        xytext=(-0.36, -0.2),
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5},
        **small,
    )
    # The steering hinges sit where each front wheel turns.
    for w in (fl, fr):
        ax.plot(*w, "o", color=AQUA, ms=3.5)
    ax.annotate(
        "steering hinges:\na servo turns\nboth front wheels",
        xy=fl,
        xytext=(0.33, 0.06),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5},
        **small,
    )
    ax.annotate(
        "",
        xy=fr,
        xytext=(0.33, 0.06),
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.5},
    )
    # The sensors are read at the site in the middle of the chassis.
    ax.plot(0, 0, "+", color="white", ms=6, mew=1.2)
    ax.text(0.012, -0.012, "imu", ha="left", va="top", color="white", fontsize=7.5)
    ax.annotate(
        "",
        xy=(0.13, 0.0),
        xytext=(0.05, 0.0),
        arrowprops={"arrowstyle": "->", "color": "white", "lw": 0.9},
    )
    ax.text(0.09, 0.008, "forward", ha="center", va="bottom", color="white", fontsize=7)
    fig.savefig(out / "car.pdf", dpi=DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_cart(out)
    fig_car(out)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
