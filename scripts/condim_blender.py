"""The condim figure (`condim.pdf`) rendered in Blender: the directions a
contact of a wheel acts in for each value of condim.

    uv run --group thesis python scripts/condim_blender.py --out results/figures

The script runs twice. Started by Python, it calls Blender in the
background on itself, which renders one PNG per panel, and then sets the
panels side by side with matplotlib, so the titles use the same font as
the other figures. Set BLENDER if Blender is not at the macOS default.
"""

import argparse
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

# ---------------------------------------------------------------- Blender


def render_panels(out: Path) -> None:
    import bpy
    from mathutils import Vector

    # Same palette as figure_style.py, which Blender's Python cannot import.
    INK, BLUE, AQUA, ORANGE = "#0b0b0b", "#2a78d6", "#1baf7a", "#eb6834"
    OLD, GROUND, WHEEL, EDGE = "#b9b8b4", "#e9e8e4", "#f2f2f2", "#52514e"

    def linear(hex_):
        """sRGB hex to the linear RGBA Blender expects."""
        c = [int(hex_[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return (*lin, 1.0)

    materials = {}

    def material(hex_, alpha=1.0, roughness=0.55):
        key = (hex_, alpha)
        if key not in materials:
            m = bpy.data.materials.new(f"{hex_}-{alpha}")
            m.use_nodes = True
            bsdf = m.node_tree.nodes["Principled BSDF"]
            bsdf.inputs["Base Color"].default_value = linear(hex_)
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Alpha"].default_value = alpha
            materials[key] = m
        return materials[key]

    def tube(points, radius, mat, cyclic=False):
        cu = bpy.data.curves.new("tube", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = radius
        cu.bevel_resolution = 6
        cu.use_fill_caps = True
        sp = cu.splines.new("POLY")
        sp.points.add(len(points) - 1)
        for p, q in zip(sp.points, points):
            p.co = (*q, 1.0)
        sp.use_cyclic_u = cyclic
        ob = bpy.data.objects.new("tube", cu)
        ob.data.materials.append(mat)
        bpy.context.collection.objects.link(ob)
        return ob

    def head(tip, direction, mat, length=0.24, radius=0.095):
        d = Vector(direction).normalized()
        bpy.ops.mesh.primitive_cone_add(
            vertices=32,
            radius1=radius,
            depth=length,
            location=Vector(tip) - d * length / 2,
        )
        ob = bpy.context.object
        ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        ob.data.materials.append(mat)

    SHAFT, HEAD = 0.038, 0.24

    def arrow(a, b, mat, both=False):
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        tube([a + d * HEAD * both, b - d * HEAD], SHAFT, mat)
        head(b, d, mat)
        if both:
            head(a, -d, mat)

    def ring(center, u, v, radius, mat, start=-120, end=170):
        """An arc about the axis u x v with an arrowhead at its end."""
        import math

        center, u, v = Vector(center), Vector(u), Vector(v)
        n = 60
        pts = []
        for i in range(n + 1):
            t = math.radians(start + (end - start) * i / n)
            pts.append(center + radius * (math.cos(t) * u + math.sin(t) * v))
        # Stop the tube where the arrowhead starts, and point the head
        # along the chord from there to the end of the arc; a head along
        # the tangent at the end would stick out of the arc and seem to
        # point backwards.
        keep = next(i for i in range(n, -1, -1) if (pts[-1] - pts[i]).length >= HEAD)
        tube(pts[: keep + 1], SHAFT, mat)
        head(pts[-1], pts[-1] - pts[keep], mat)

    def clear():
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)

    def scene_common():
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
        world.node_tree.nodes["Background"].inputs["Color"].default_value = (
            1,
            1,
            1,
            1,
        )
        world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
        sc.world = world

    def build(k):
        clear()
        scenery = []
        # Ground, a square plate under the wheel.
        bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0, 0, 0))
        scenery.append(bpy.context.object)
        bpy.context.object.data.materials.append(material(GROUND, roughness=0.9))
        # Wheel: axle along y, touching the ground at the origin.
        # Half transparent, so that the arrows inside it stay visible.
        # A plain cylinder with outlined rims, as in the flat version of
        # this figure, half transparent so the arrows inside show through.
        r, w = 0.8, 0.45
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=128, radius=r, depth=w, location=(0, 0, r), rotation=(1.5708, 0, 0)
        )
        wheel = bpy.context.object
        scenery.append(wheel)
        wheel.data.materials.append(material(WHEEL, alpha=0.6, roughness=0.6))
        import math

        for y in (-w / 2, w / 2):
            rim = [
                (r * math.cos(t), y, r + r * math.sin(t))
                for t in (2 * math.pi * i / 128 for i in range(128))
            ]
            scenery.append(tube(rim, 0.009, material(EDGE), cyclic=True))
        # The contact point.
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09, location=(0, 0, 0))
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(material(ORANGE))

        colors = [INK, BLUE, AQUA, ORANGE]

        def c(i):
            return material(colors[i] if i == k else OLD)

        ex, ey, ez = (1, 0, 0), (0, 1, 0), (0, 0, 1)
        arrow((0, 0, 0), (0, 0, 0.95), c(0))  # 1: normal
        if k >= 1:  # 3: the two sliding directions
            arrow((-1.3, 0, 0), (1.3, 0, 0), c(1), both=True)
            arrow((0, -1.45, 0), (0, 1.45, 0), c(1), both=True)
        # A ring around an arrow means turning about that arrow.
        if k >= 2:  # 4: twisting about the normal
            ring((0, 0, 0.62), ex, ey, 0.26, c(2), start=-250, end=20)
        if k >= 3:  # 6: rolling about the two axes in the ground
            ring((0, -1.1, 0), ex, ez, 0.26, c(3))  # about y: how the wheel rolls
            ring((1.0, 0, 0), ey, ez, 0.26, c(3))  # about x

        # Lights: a sun from the upper left front for soft shadows.
        sun = bpy.data.lights.new("sun", "SUN")
        sun.energy, sun.angle = 2.2, 0.35
        so = bpy.data.objects.new("sun", sun)
        so.rotation_euler = (0.75, -0.35, -0.4)
        bpy.context.collection.objects.link(so)
        # Orthographic camera from the front right, slightly above.
        cam = bpy.data.cameras.new("cam")
        cam.type = "ORTHO"
        cam.ortho_scale = 3.5
        co = bpy.data.objects.new("cam", cam)
        target = Vector((0.05, 0, 0.45))
        co.location = target + Vector((3.2, -7.0, 3.6))
        co.rotation_euler = (
            (target - co.location).to_track_quat("-Z", "Y").to_euler()
        )
        bpy.context.collection.objects.link(co)
        bpy.context.scene.camera = co
        return scenery

    scene_common()
    # Each panel twice: the whole scene, and the arrows alone, which
    # compose() lays on top so that the ground and the wheel never hide them.
    for k in range(len(PANELS)):
        scenery = build(k)
        for layer in ("base", "top"):
            for ob in scenery:
                ob.hide_render = layer == "top"
            bpy.context.scene.render.filepath = str(out / f"condim_{k}_{layer}.png")
            bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- matplotlib


def compose(out: Path, tmp: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    def over(top, base):
        """Alpha-composite two straight-alpha RGBA images."""
        at, ab = top[..., 3:], base[..., 3:]
        a = at + ab * (1 - at)
        rgb = (top[..., :3] * at + base[..., :3] * ab * (1 - at)) / np.maximum(a, 1e-6)
        return np.concatenate([rgb, a], axis=-1)

    sys.path.insert(0, str(Path(__file__).parent))
    from figure_style import INK, WIDTH

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.5))
    fig.subplots_adjust(0, 0, 1, 0.8, wspace=0.02)
    for k, (ax, (title, sub)) in enumerate(zip(axes, PANELS)):
        img = over(plt.imread(tmp / f"condim_{k}_top.png"), plt.imread(tmp / f"condim_{k}_base.png"))
        ax.imshow(img, interpolation="lanczos")
        ax.set_title(f"{title}\n{sub}", fontsize=8, color=INK, linespacing=1.2)
        ax.axis("off")
    fig.savefig(out / "condim.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args(argv)
    tmp = args.out / "blender"
    try:
        import bpy  # noqa: F401

        render_panels(tmp.resolve())
    except ImportError:
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [BLENDER, "-b", "--factory-startup", "-P", __file__, "--", "--out", str(args.out)],
            check=True,
        )
        compose(args.out, tmp)
        print(f"wrote {args.out / 'condim.pdf'}")
