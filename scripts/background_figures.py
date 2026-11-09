"""Figure for the thesis chapter on MuJoCo and reinforcement learning.

    uv run --group thesis python scripts/background_figures.py --out results/figures

Writes the small cart of examples/cart.xml as MuJoCo shows it (`cart.pdf`).
It renders offscreen; on a headless Linux machine run with MUJOCO_GL=osmesa
(or egl).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from figure_style import INK, WIDTH

from surfaces_rl.srf.textures import add_look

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    fig_cart(out)
    print(f"wrote figure to {out}")


if __name__ == "__main__":
    main()
