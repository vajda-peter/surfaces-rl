"""Figures for the thesis chapter on MuJoCo and reinforcement learning.

    uv run --group thesis python scripts/background_figures.py --out results/figures

Writes the small cart of examples/cart.xml as MuJoCo shows it (`cart.pdf`),
the thesis car seen from above, with its dimensions and the parts that
drive and steer it (`car.pdf`), and the contacts of the cart's rear wheel
on a plane, a box and a height field (`contacts.pdf`), and a pothole in
cross-section as a height field and as a mesh (`pothole.pdf`). For the
section on RL, it draws the agent-environment loop of the driving task
(`agent_loop.pdf`), PPO's clipped objective (`ppo_clip.pdf`) and a loop
near the goal under a progress reward (`shaping.pdf`). `--only` draws a
subset. It renders offscreen; on a headless Linux machine run with
MUJOCO_GL=osmesa (or egl).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import mujoco
import numpy as np
from figure_style import AQUA, BLUE, GRID, INK, MUTED, ORANGE, WIDTH, YELLOW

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


CONTACTS_HEIGHT = 1.25  # in, the height of one panel
CELL = 0.025  # m, the height field's grid spacing and the checkerboard square
GROUND_HALF = 2.0  # m, half the side of the box and of the height field
REAR = (-0.15, 0.0, 0.0)  # where the cart's rear wheel touches the ground
CONTACT_RGBA = (0.92, 0.41, 0.2, 1)


def cart_on(kind: str, width: int, height: int) -> mujoco.MjModel:
    """The cart of examples/cart.xml with its ground replaced by `kind`.

    Only the rear wheel is drawn, half transparent, so that its contacts show.
    The other parts stay in the model, so the wheel carries its share of the
    cart's weight, but are moved to geom group 3, which the picture hides.
    """
    spec = mujoco.MjSpec.from_file(str(CART))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    # No shadows: the hidden parts would still cast them.
    spec.worldbody.add_light(
        pos=[0, 0, 10],
        dir=[0.3, 0.3, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=False,
    )
    floor = add_look(spec, "floor", rgb=(0.75, 0.77, 0.8))
    spec.material(floor).texrepeat = [1 / CELL, 1 / CELL]  # per metre
    ground = spec.geom("ground")
    ground.size = [GROUND_HALF, GROUND_HALF, 0.1]
    ground.material = floor
    if kind == "box":
        ground.type = mujoco.mjtGeom.mjGEOM_BOX
        ground.size = [GROUND_HALF, GROUND_HALF, 0.05]
        ground.pos = [0, 0, -0.05]  # top face at z = 0, where the plane was
    elif kind == "hfield":
        n = round(2 * GROUND_HALF / CELL) + 1
        field = spec.add_hfield(
            name="field", nrow=n, ncol=n, size=[GROUND_HALF, GROUND_HALF, 0.01, 0.05]
        )
        field.userdata = [0.0] * (n * n)  # flat, so only the shape differs
        ground.type = mujoco.mjtGeom.mjGEOM_HFIELD
        ground.hfieldname = "field"
    for geom in spec.geoms:
        if geom.name != "ground":
            geom.rgba = [0.1, 0.1, 0.1, 0.3]
            if geom.parent.name != "rear":
                geom.group = 3
    return spec.compile()


def fig_contacts(out: Path) -> None:
    width, height = round(WIDTH / 3 * DPI), round(CONTACTS_HEIGHT * DPI)
    fig, axes = plt.subplots(
        1, 3, figsize=(WIDTH, CONTACTS_HEIGHT + 0.18), gridspec_kw={"wspace": 0.04}
    )
    fig.subplots_adjust(0, 0, 1, 0.88)
    grounds = [("plane", "plane"), ("box", "box"), ("hfield", "height field")]
    for ax, (kind, title) in zip(axes, grounds, strict=True):
        model = cart_on(kind, width, height)
        data = mujoco.MjData(model)
        for _ in range(1000):  # two seconds: the cart settles
            mujoco.mj_step(model, data)
        rear = model.body("rear").id
        contacts = [
            c
            for c in data.contact
            if rear in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
        ]
        cam = mujoco.MjvCamera()
        cam.lookat[:] = REAR
        cam.distance, cam.azimuth, cam.elevation = 0.30, 30.0, -40.0
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        option.sitegroup[0] = 0
        with mujoco.Renderer(model, height, width) as renderer:
            renderer.update_scene(data, camera=cam, scene_option=option)
            for c in contacts:
                # MuJoCo puts a contact halfway into the overlap. On the box the
                # wheel sinks 9 mm, which would bury the dot, so it is drawn on
                # the ground surface, z = 0 for all three grounds.
                on_ground = np.array([c.pos[0], c.pos[1], 0.0])
                dot = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(
                    dot,
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.006),
                    on_ground,
                    np.eye(3).ravel(),
                    np.array(CONTACT_RGBA, dtype=np.float32),
                )
                renderer.scene.ngeom += 1
            pixels = renderer.render()
        ax.imshow(pixels, interpolation="none")
        ax.axis("off")
        n = len(contacts)
        ax.set_title(
            f"{title}: {n} contact{'s' if n > 1 else ''}", fontsize=8, color=INK
        )
    fig.savefig(out / "contacts.pdf", dpi=DPI)
    plt.close(fig)


# The pothole of pothole.pdf: a cosine dent in a height-field row with 0.5 m
# between samples. The units are only for drawing; the figure shows no scale.
POTHOLE_X = np.arange(13) * 0.5
POTHOLE_DEPTH, POTHOLE_HALF, POTHOLE_WHEEL = 0.6, 1.5, 0.62


def pothole_profile() -> np.ndarray:
    d = np.abs(POTHOLE_X - POTHOLE_X.mean())
    dent = 0.5 * POTHOLE_DEPTH * (1 + np.cos(np.pi * d / POTHOLE_HALF))
    return 1.0 - np.where(d < POTHOLE_HALF, dent, 0.0)


def wheel_at_rest(x, z, cx, r) -> tuple[float, np.ndarray]:
    """Height of a wheel of radius r centred above cx, lowered onto the
    piecewise-linear ground (x, z), and the points where it touches it."""
    xs = np.linspace(cx - r, cx + r, 20001)
    need = np.interp(xs, x, z) + np.sqrt(np.clip(r**2 - (xs - cx) ** 2, 0, None))
    i = np.argmax(need)
    touch = np.array([xs[i], 2 * cx - xs[i]])  # the dent is symmetric
    return need[i], np.stack([touch, np.interp(touch, x, z)], axis=1)


def fig_pothole(out: Path) -> None:
    x, z = POTHOLE_X, pothole_profile()
    cx, r = x.mean(), POTHOLE_WHEEL
    top = z.max()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.25), layout="constrained")
    for ax, title in zip(axes, ["height field", "mesh"]):
        if title == "height field":
            # A row of the grid in cross-section: one prism under each segment.
            for i in range(len(x) - 1):
                shade = "#e6e6e6" if i % 2 == 0 else "#cfcfcf"
                corners = [(x[i], 0), (x[i], z[i]), (x[i + 1], z[i + 1]), (x[i + 1], 0)]
                ax.add_patch(Polygon(corners, fc=shade, ec=MUTED, lw=0.4))
            ax.plot(x, z, color=INK, lw=1.2, solid_capstyle="butt")
            cz, touch = wheel_at_rest(x, z, cx, r)
        else:
            # The mesh itself, then what its convex hull adds above it.
            ax.add_patch(
                Polygon(
                    [(x[0], 0), *zip(x, z), (x[-1], 0)], fc="#e6e6e6", ec=MUTED, lw=0.4
                )
            )
            ax.add_patch(
                Polygon(
                    [*zip(x, z), (x[-1], top), (x[0], top)],
                    fc="none",
                    ec=MUTED,
                    lw=0,
                    hatch="////",
                )
            )
            ax.plot([x[0], x[-1]], [top, top], color=INK, lw=1.2, ls=(0, (3, 2)))
            cz, touch = top + r, np.array([[cx, top]])
        ax.add_patch(Circle((cx, cz), r, fc="white", ec=INK, lw=1.2, zorder=3))
        ax.plot(cx, cz, "o", color=INK, ms=1.5, zorder=4)
        ax.plot(*touch.T, "o", color=ORANGE, ms=4.5, zorder=5)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlim(x[0] - 0.05, x[-1] + 0.05)
        ax.set_ylim(-0.05, top + 2 * r + 0.1)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.savefig(out / "pothole.pdf")
    plt.close(fig)


def _box(ax, x, y, w, h, **style) -> None:
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", **style)
    )


def _arrow(ax, start, end) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": INK,
            "lw": 1.2,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
    )


def fig_agent_loop(out: Path) -> None:
    """The agent-environment loop of the RL task, with the surface hidden."""
    fig, ax = plt.subplots(figsize=(WIDTH, 1.55))
    ax.set_position((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)  # data units are inches
    ax.set_ylim(0, 1.55)
    ax.axis("off")
    left, right = 1.55, 2.95  # where the arrows start and end
    _box(ax, 0.02, 0.3, left - 0.02, 1.0, fc="#eef3fb", ec=BLUE, lw=1.2)
    ax.text(left / 2, 1.08, "agent", ha="center", weight="bold", fontsize=8.5)
    ax.text(
        left / 2, 0.84, r"policy network $\pi(a \mid o)$", ha="center", fontsize=7.5
    )
    ax.text(
        left / 2,
        0.55,
        "mean and spread\nof each action",
        ha="center",
        va="center",
        fontsize=7,
        color=MUTED,
    )
    _box(ax, right, 0.12, WIDTH - right - 0.02, 1.33, fc="#f6f6f4", ec=MUTED, lw=1.2)
    mid = (right + WIDTH) / 2
    ax.text(mid, 1.22, "environment (MuJoCo)", ha="center", weight="bold", fontsize=8.5)
    ax.text(mid, 1.0, "car on the ground", ha="center", fontsize=7.5)
    _box(
        ax,
        right + 0.18,
        0.27,
        WIDTH - right - 0.38,
        0.55,
        fc="#e4e3df",
        ec=MUTED,
        lw=0.8,
        ls=(0, (3, 2)),
    )
    ax.text(
        mid,
        0.545,
        "surface\nhidden from the agent",
        ha="center",
        va="center",
        fontsize=7,
        color=MUTED,
    )
    centre = (left + right) / 2
    _arrow(ax, (left, 1.12), (right, 1.12))
    ax.text(centre, 1.17, r"action $a_t$", ha="center", fontsize=7.5)
    ax.text(centre, 1.36, "throttle, steering", ha="center", fontsize=7, color=MUTED)
    _arrow(ax, (right, 0.72), (left, 0.72))
    ax.text(centre, 0.77, r"observation $o_{t+1}$", ha="center", fontsize=7.5)
    ax.text(centre, 0.66, "15 numbers", ha="center", va="top", fontsize=7, color=MUTED)
    _arrow(ax, (right, 0.38), (left, 0.38))
    ax.text(centre, 0.33, r"reward $r_t$", ha="center", va="top", fontsize=7.5)
    fig.savefig(out / "agent_loop.pdf")
    plt.close(fig)


PPO_EPSILON = 0.2


def fig_ppo_clip(out: Path) -> None:
    """PPO's clipped objective for one action against the probability ratio."""
    eps = PPO_EPSILON
    r = np.linspace(0.0, 2.0, 401)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.7), layout="constrained")
    for ax, adv in zip(axes, (1.0, -1.0)):
        clipped = np.minimum(r * adv, np.clip(r, 1 - eps, 1 + eps) * adv)
        ax.plot(r, r * adv, color=MUTED, lw=1, ls=(0, (3, 2)), label="unclipped")
        ax.plot(r, clipped, color=BLUE, label="PPO")
        for edge in (1 - eps, 1 + eps):
            ax.axvline(edge, color=MUTED, lw=0.6, ls=":")
        ax.plot(1, adv, "o", color=ORANGE, zorder=5)
        ax.set_xlim(0, 2)
        ax.set_xticks([0, 1 - eps, 1, 1 + eps, 2], ["0", "0.8", "1", "1.2", "2"])
        ax.set_yticks([])
        ax.set_xlabel(r"$\pi_\mathrm{new}(a \mid o)\,/\,\pi_\mathrm{old}(a \mid o)$")
        if adv > 0:
            ax.set_title("advantage $A > 0$", fontsize=8, color=INK)
            ax.set_ylabel("objective")
            ax.text(
                1.6,
                1.1,
                "no further gain",
                ha="center",
                va="top",
                fontsize=7,
                color=BLUE,
            )
            ax.legend(loc="upper left", fontsize=7, handlelength=1.6)
        else:
            ax.set_title("advantage $A < 0$", fontsize=8, color=INK)
            ax.text(
                0.4,
                -0.9,
                "no further gain",
                ha="center",
                va="top",
                fontsize=7,
                color=BLUE,
            )
            ax.text(
                1.62,
                -1.25,
                "counts in full",
                ha="center",
                va="bottom",
                fontsize=7,
                color=BLUE,
            )
    fig.savefig(out / "ppo_clip.pdf")
    plt.close(fig)


def fig_shaping(out: Path) -> None:
    """A loop near the goal, coloured by the sign of its progress reward."""
    goal = np.array([0.0, 0.0])
    t = np.linspace(0, 2 * np.pi, 400)
    loop = np.stack([1.9 + 0.65 * np.cos(t), 0.2 + 0.65 * np.sin(t)], axis=1)
    dist = np.linalg.norm(loop - goal, axis=1)
    progress = -np.diff(dist)  # the change of the potential -distance
    segments = np.stack([loop[:-1], loop[1:]], axis=1)
    colors = [ORANGE if p > 0 else BLUE for p in progress]

    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 1.8))
    for radius in np.arange(0.5, 3.1, 0.5):
        ax.add_patch(Circle(goal, radius, fc="none", ec=GRID, lw=0.8))
    ax.add_collection(LineCollection(segments, colors=colors, lw=2))
    for i in (100, 300):  # the car drives the loop counterclockwise
        ax.annotate(
            "",
            xy=loop[i + 8],
            xytext=loop[i],
            arrowprops={
                "arrowstyle": "-|>",
                "color": colors[i],
                "lw": 0,
                "mutation_scale": 11,
            },
        )
    ax.plot(*goal, "*", color=INK, ms=9)
    ax.text(0.0, -0.3, "goal", ha="center", va="top", fontsize=8)
    ax.text(1.9, 1.0, "closer: $+$", ha="center", fontsize=7, color=ORANGE)
    ax.text(1.9, -0.68, "further: $-$", ha="center", va="top", fontsize=7, color=BLUE)
    ax.text(
        2.75,
        0.2,
        "loop:\n$+$ and $-$\ncancel",
        ha="left",
        va="center",
        fontsize=7,
        color=MUTED,
    )
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-1.0, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out / "shaping.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument(
        "--only", nargs="*", help="names of figures to draw, e.g. ppo_clip"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    figures = {
        "cart": fig_cart,
        "car": fig_car,
        "contacts": fig_contacts,
        "pothole": fig_pothole,
        "agent_loop": fig_agent_loop,
        "ppo_clip": fig_ppo_clip,
        "shaping": fig_shaping,
    }
    for name, draw in figures.items():
        if not args.only or name in args.only:
            draw(args.out)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
