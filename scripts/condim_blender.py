"""The condim figure (`condim.pdf`) rendered in Blender: the directions a
contact of a wheel acts in for each value of condim.

    uv run --group thesis python scripts/condim_blender.py --out results/figures

The script runs twice. Started by Python, it calls Blender in the
background on itself, which renders one PNG per panel, and then sets the
panels side by side with matplotlib, so the titles use the same font as
the other figures. Set BLENDER if Blender is not at the macOS default.
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

PANELS = [
    ("condim 1", "normal"),
    ("condim 3", "+ sliding"),
    ("condim 4", "+ torsional"),
    ("condim 6", "+ rolling"),
]
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")

# Same palette as figure_style.py (which Blender's embedded Python cannot import).
INK, BLUE, AQUA, ORANGE = "#0b0b0b", "#2a78d6", "#1baf7a", "#eb6834"
OLD, GROUND, WHEEL, EDGE = "#b9b8b4", "#e9e8e4", "#f2f2f2", "#52514e"
PANEL_COLORS = (INK, BLUE, AQUA, ORANGE)

SHAFT_RADIUS = 0.038
HEAD_LENGTH = 0.24
HEAD_RADIUS = 0.095


# ---------------------------------------------------------------- Blender helpers


def _srgb_hex_to_linear(hex_color: str) -> tuple[float, float, float, float]:
    """Convert an sRGB hex string (#rrggbb) to the linear RGBA Blender expects."""
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return (linear[0], linear[1], linear[2], 1.0)


def _get_material(
    cache: dict[tuple[str, float], object],
    hex_color: str,
    alpha: float = 1.0,
    roughness: float = 0.55,
):
    import bpy

    key = (hex_color, alpha)
    if key not in cache:
        mat = bpy.data.materials.new(f"{hex_color}-{alpha}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = _srgb_hex_to_linear(hex_color)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Alpha"].default_value = alpha
        cache[key] = mat
    return cache[key]


def _add_tube(points, radius: float, mat, *, cyclic: bool = False):
    import bpy

    curve = bpy.data.curves.new("tube", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 6
    curve.use_fill_caps = True
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, coord in zip(spline.points, points):
        point.co = (*coord, 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new("tube", curve)
    obj.data.materials.append(mat)
    bpy.context.collection.objects.link(obj)
    return obj


def _add_arrowhead(tip, direction, mat) -> None:
    import bpy
    from mathutils import Vector

    unit_dir = Vector(direction).normalized()
    bpy.ops.mesh.primitive_cone_add(
        vertices=32,
        radius1=HEAD_RADIUS,
        depth=HEAD_LENGTH,
        location=Vector(tip) - unit_dir * HEAD_LENGTH / 2,
    )
    obj = bpy.context.object
    obj.rotation_euler = unit_dir.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(mat)


def _add_arrow(start, end, mat, *, both: bool = False) -> None:
    from mathutils import Vector

    a, b = Vector(start), Vector(end)
    unit_dir = (b - a).normalized()
    _add_tube(
        [a + unit_dir * HEAD_LENGTH * both, b - unit_dir * HEAD_LENGTH],
        SHAFT_RADIUS,
        mat,
    )
    _add_arrowhead(b, unit_dir, mat)
    if both:
        _add_arrowhead(a, -unit_dir, mat)


def _add_ring(center, u, v, radius: float, mat, start: float = -120, end: float = 170):
    """Draw a circular arc about the axis u x v with an arrowhead at its end."""
    from mathutils import Vector

    c, u_vec, v_vec = Vector(center), Vector(u), Vector(v)
    segments = 60
    pts = [
        c
        + radius
        * (
            math.cos(math.radians(start + (end - start) * i / segments)) * u_vec
            + math.sin(math.radians(start + (end - start) * i / segments)) * v_vec
        )
        for i in range(segments + 1)
    ]
    # Stop the tube where the arrowhead begins and aim the head along the chord
    # from there to the end of the arc (a tangent head would poke outside).
    keep = next(
        i for i in range(segments, -1, -1) if (pts[-1] - pts[i]).length >= HEAD_LENGTH
    )
    _add_tube(pts[: keep + 1], SHAFT_RADIUS, mat)
    _add_arrowhead(pts[-1], pts[-1] - pts[keep], mat)


def _configure_cycles_scene() -> None:
    import bpy

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 128
    sc.cycles.use_denoising = True
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = 1000, 820
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = 0.45
    sc.world = world


def _build_panel_scene(panel_idx: int, mat_cache: dict[tuple[str, float], object]):
    """Build one condim panel scene and return the background scenery objects."""
    import bpy
    from mathutils import Vector

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)

    scenery = []
    # Ground plate under the wheel.
    bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0, 0, 0))
    scenery.append(bpy.context.object)
    bpy.context.object.data.materials.append(
        _get_material(mat_cache, GROUND, roughness=0.9)
    )

    # Half-transparent wheel cylinder with outlined rims so interior arrows show.
    radius, width = 0.8, 0.45
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=128,
        radius=radius,
        depth=width,
        location=(0, 0, radius),
        rotation=(math.pi / 2, 0, 0),
    )
    wheel = bpy.context.object
    scenery.append(wheel)
    wheel.data.materials.append(
        _get_material(mat_cache, WHEEL, alpha=0.6, roughness=0.6)
    )
    for y in (-width / 2, width / 2):
        rim = [
            (radius * math.cos(t), y, radius + radius * math.sin(t))
            for t in (2 * math.pi * i / 128 for i in range(128))
        ]
        scenery.append(
            _add_tube(rim, 0.009, _get_material(mat_cache, EDGE), cyclic=True)
        )

    # Contact point sphere.
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, location=(0, 0, 0))
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(_get_material(mat_cache, ORANGE))

    def color_for(level: int):
        return _get_material(
            mat_cache, PANEL_COLORS[level] if level == panel_idx else OLD
        )

    ex, ey, ez = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    _add_arrow((0, 0, 0), (0, 0, 0.95), color_for(0))  # condim 1: normal
    if panel_idx >= 1:  # condim 3: sliding
        _add_arrow((-1.3, 0, 0), (1.3, 0, 0), color_for(1), both=True)
        _add_arrow((0, -1.45, 0), (0, 1.45, 0), color_for(1), both=True)
    if panel_idx >= 2:  # condim 4: torsional about normal
        _add_ring((0, 0, 0.62), ex, ey, 0.26, color_for(2), start=-250, end=20)
    if panel_idx >= 3:  # condim 6: rolling about ground axes
        _add_ring((0, -1.1, 0), ex, ez, 0.26, color_for(3))
        _add_ring((1.0, 0, 0), ey, ez, 0.26, color_for(3))

    # Sun light and orthographic camera from front-right, slightly above.
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.angle = 2.2, 0.35
    sun_obj = bpy.data.objects.new("sun", sun)
    sun_obj.rotation_euler = (0.75, -0.35, -0.4)
    bpy.context.collection.objects.link(sun_obj)

    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 3.5
    cam_obj = bpy.data.objects.new("cam", cam)
    target = Vector((0.05, 0, 0.45))
    cam_obj.location = target + Vector((3.2, -7.0, 3.6))
    cam_obj.rotation_euler = (
        (target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    )
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return scenery


def render_panels(out: Path) -> None:
    """Render each panel in two layers (full scene + arrows only) inside Blender."""
    import bpy

    _configure_cycles_scene()
    mat_cache: dict[tuple[str, float], object] = {}
    for k in range(len(PANELS)):
        scenery = _build_panel_scene(k, mat_cache)
        for layer in ("base", "top"):
            for ob in scenery:
                ob.hide_render = layer == "top"
            bpy.context.scene.render.filepath = str(out / f"condim_{k}_{layer}.png")
            bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- matplotlib


def compose(out: Path, tmp: Path) -> None:
    """Alpha-composite the rendered Blender layers and add matching titles."""
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from figure_style import INK as STYLE_INK
    from figure_style import WIDTH

    def over(top: np.ndarray, base: np.ndarray) -> np.ndarray:
        """Alpha-composite two straight-alpha RGBA images."""
        at, ab = top[..., 3:], base[..., 3:]
        alpha = at + ab * (1 - at)
        rgb = (top[..., :3] * at + base[..., :3] * ab * (1 - at)) / np.maximum(
            alpha, 1e-6
        )
        return np.concatenate([rgb, alpha], axis=-1)

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.5))
    fig.subplots_adjust(0, 0, 1, 0.8, wspace=0.02)
    for k, (ax, (title, sub)) in enumerate(zip(axes, PANELS)):
        img = over(
            plt.imread(tmp / f"condim_{k}_top.png"),
            plt.imread(tmp / f"condim_{k}_base.png"),
        )
        ax.imshow(img, interpolation="lanczos")
        ax.set_title(f"{title}\n{sub}", fontsize=8, color=STYLE_INK, linespacing=1.2)
        ax.axis("off")
    fig.savefig(out / "condim.pdf", dpi=600)
    plt.close(fig)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args(argv)
    tmp = args.out / "blender"
    try:
        import bpy  # noqa: F401

        render_panels(tmp.resolve())
    except ImportError:
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                BLENDER,
                "-b",
                "--factory-startup",
                "-P",
                __file__,
                "--",
                "--out",
                str(args.out),
            ],
            check=True,
        )
        compose(args.out, tmp)
        print(f"wrote {args.out / 'condim.pdf'}")


if __name__ == "__main__":
    main()
