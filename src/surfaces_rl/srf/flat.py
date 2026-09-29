"""Flat ground: the simplest surface and the baseline for every comparison."""

import mujoco

from surfaces_rl.spec import new_spec
from surfaces_rl.srf.contact import ContactMaterial


def flat(
    material: ContactMaterial = ContactMaterial(),
    half_size: tuple[float, float] = (10.0, 10.0),
    rgb: tuple[float, float, float] = (0.35, 0.4, 0.45),
) -> mujoco.MjSpec:
    """Return a spec containing a single infinite-collision plane.

    A MuJoCo plane collides as if it were infinite; `half_size` only sets
    how much of it is rendered. The third size element is the spacing of
    the rendered grid lines.
    """
    spec = new_spec("flat")

    spec.add_texture(
        name="checker",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=rgb,
        rgb2=[c * 0.8 for c in rgb],
        width=512,
        height=512,
    )
    mat = spec.add_material(name="ground", texrepeat=[1, 1], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "checker"

    geom = spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[*half_size, 0.5],
        material="ground",
    )
    material.apply(geom)
    return spec
