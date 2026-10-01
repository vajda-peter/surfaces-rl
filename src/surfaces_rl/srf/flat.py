"""Flat ground: the simplest surface and the baseline for every comparison."""

import mujoco

from surfaces_rl.spec import new_spec
from surfaces_rl.srf.contact import ContactMaterial
from surfaces_rl.srf.textures import TILE_SIZE, Appearance, texture_rgb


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
    with it, the material's procedural texture (one tile per TILE_SIZE m)
    and gloss. Appearance is visual only and never changes contacts.
    """
    spec = new_spec("flat")

    if appearance is None:
        spec.add_texture(
            name="ground",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=rgb,
            rgb2=[c * 0.8 for c in rgb],
            width=512,
            height=512,
        )
        mat = spec.add_material(name="ground", texrepeat=[1, 1], texuniform=True)
    else:
        img = texture_rgb(appearance.texture)
        tex = spec.add_texture(
            name="ground",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=img.shape[1],
            height=img.shape[0],
            nchannel=3,
        )
        tex.data = img.tobytes()  # add_texture(data=...) rejects bytes in 3.3.7
        # With texuniform, texrepeat counts repetitions per metre.
        mat = spec.add_material(
            name="ground",
            texrepeat=[1 / TILE_SIZE, 1 / TILE_SIZE],
            texuniform=True,
            specular=appearance.specular,
            shininess=appearance.shininess,
            reflectance=appearance.reflectance,
        )
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ground"

    geom = spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[*half_size, 0.5],
        material="ground",
    )
    material.apply(geom)
    return spec
