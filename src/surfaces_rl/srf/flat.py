"""Flat ground: the simplest surface and the baseline for every comparison."""

import mujoco

from surfaces_rl.spec import new_spec
from surfaces_rl.srf.contact import ContactMaterial
from surfaces_rl.srf.textures import Appearance, add_look


def flat(
    material: ContactMaterial = ContactMaterial(),
    half_size: tuple[float, float] = (10.0, 10.0),
    rgb: tuple[float, float, float] = (0.35, 0.4, 0.45),
    appearance: Appearance | None = None,
) -> mujoco.MjSpec:
    """Return a spec containing a single infinite-collision plane.

    A MuJoCo plane collides as if it were infinite; `half_size` only sets
    how much of it is rendered. The third size element is the spacing of
    the rendered grid lines.

    Without `appearance` the plane gets a neutral checkerboard in `rgb`;
    with it, the material's procedural texture and gloss. Appearance is
    visual only and never changes contacts.
    """
    spec = new_spec("flat")
    geom = spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[*half_size, 0.5],
        material=add_look(spec, "ground", appearance, rgb),
    )
    material.apply(geom)
    return spec
