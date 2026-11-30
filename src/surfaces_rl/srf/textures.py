"""How each material looks: a procedural texture plus MuJoCo material properties.

Appearance is purely visual; it never changes contact behaviour. Every
texture is generated from tileable noise (`srf.noise`) with a fixed seed, so
no image files are downloaded or stored and every scene renders the same on
every machine. Colours were picked by eye to be recognisable; they are not
measured reflectances.

Wet and icy surfaces also get MuJoCo's `specular`, `shininess` and
`reflectance` raised, so they look glossy in the viewer.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import mujoco
import numpy as np

from surfaces_rl.srf.noise import cellular, fbm

TEXTURE_SIZE = 512  # pixels; one texture tile covers TILE_SIZE metres
TILE_SIZE = 1.0  # m


@dataclass(frozen=True)
class Appearance:
    texture: str  # key into RECIPES
    # Matte by default; MuJoCo's own defaults are 0.5, 0.5 and 0.
    specular: float = 0.1
    shininess: float = 0.1
    reflectance: float = 0.0


RGB = tuple[float, float, float]


def _mix(a: np.ndarray, rgb0: RGB, rgb1: RGB) -> np.ndarray:
    """Map a [0, 1] field linearly onto a colour ramp from rgb0 to rgb1."""
    lo, hi = np.asarray(rgb0, float), np.asarray(rgb1, float)
    return lo + a[..., None] * (hi - lo)


def _grain(rng: np.random.Generator, size: int, amount: float) -> np.ndarray:
    """Per-pixel brightness jitter, the fine texture of sand or asphalt."""
    return 1 + amount * (rng.random((size, size)) - 0.5)


def _asphalt(rng: np.random.Generator, n: int, wet: bool = False) -> np.ndarray:
    base = _mix(fbm(rng, n, cells=8, octaves=5), (0.17, 0.17, 0.18), (0.29, 0.29, 0.3))
    img = base * _grain(rng, n, 0.5)[..., None]
    stones = rng.random((n, n)) > 0.985  # light aggregate chips
    img[stones] = (0.55, 0.54, 0.5)
    if wet:
        puddles = fbm(rng, n, cells=3, octaves=3) > 0.6
        img = img * 0.6
        img[puddles] *= 0.7
    return img


def _concrete_wet(rng: np.random.Generator, n: int) -> np.ndarray:
    mottling = fbm(rng, n, cells=4, octaves=6, persistence=0.6)
    img = _mix(mottling, (0.36, 0.36, 0.35), (0.5, 0.5, 0.48))
    return img * _grain(rng, n, 0.15)[..., None]


def _gravel(rng: np.random.Generator, n: int) -> np.ndarray:
    f1, f2, ids = cellular(rng, n, 40)  # ~2.5 cm stones
    shade = rng.random(ids.max() + 1)
    stone = _mix(shade[ids], (0.42, 0.4, 0.37), (0.7, 0.68, 0.64))
    edge = np.clip((f2 - f1) * 6, 0, 1)  # dark gaps between stones
    shading = 1 - 0.5 * f1  # rounder look: darker towards the stone's rim
    return stone * (shading * (0.35 + 0.65 * edge))[..., None]


def _earth(rng: np.random.Generator, n: int, wet: bool = False) -> np.ndarray:
    lo, hi = (
        ((0.2, 0.14, 0.09), (0.33, 0.24, 0.16))
        if wet
        else (
            (0.42, 0.32, 0.22),
            (0.6, 0.48, 0.34),
        )
    )
    img = _mix(fbm(rng, n, cells=6, octaves=6, persistence=0.55), lo, hi)
    clods = fbm(rng, n, cells=32, octaves=2) > 0.75
    img[clods] *= 0.8
    return img * _grain(rng, n, 0.2)[..., None]


def _snow_packed(rng: np.random.Generator, n: int) -> np.ndarray:
    img = _mix(fbm(rng, n, cells=4, octaves=5), (0.82, 0.85, 0.9), (0.97, 0.98, 1.0))
    return img * _grain(rng, n, 0.05)[..., None]


def _ice(rng: np.random.Generator, n: int) -> np.ndarray:
    img = _mix(fbm(rng, n, cells=3, octaves=4), (0.62, 0.76, 0.86), (0.8, 0.9, 0.96))
    f1, f2, _ = cellular(rng, n, 4)
    cracks = (f2 - f1) < 0.015  # thin white fracture lines along cell borders
    img[cracks] = (0.93, 0.97, 1.0)
    return img


def _sand(
    rng: np.random.Generator, n: int, lo: RGB, hi: RGB, ripples: bool = True
) -> np.ndarray:
    field = fbm(rng, n, cells=4, octaves=4)
    if ripples:
        y = np.arange(n)[:, None] / n
        wobble = fbm(rng, n, cells=2, octaves=3)
        field = 0.6 * field + 0.4 * (
            0.5 + 0.5 * np.sin(2 * np.pi * (12 * y + 2 * wobble))
        )
    return _mix(field, lo, hi) * _grain(rng, n, 0.35)[..., None]


def _loam(rng: np.random.Generator, n: int, wet: bool = False) -> np.ndarray:
    lo, hi = (
        ((0.18, 0.13, 0.09), (0.3, 0.22, 0.15))
        if wet
        else (
            (0.45, 0.36, 0.25),
            (0.6, 0.5, 0.36),
        )
    )
    img = _mix(fbm(rng, n, cells=8, octaves=5), lo, hi)
    pebbles = rng.random((n, n)) > 0.995
    img[pebbles] = (0.62, 0.6, 0.55)
    return img * _grain(rng, n, 0.25)[..., None]


def _clay(rng: np.random.Generator, n: int, wet: bool = False) -> np.ndarray:
    lo, hi = (
        ((0.3, 0.15, 0.08), (0.42, 0.22, 0.12))
        if wet
        else (
            (0.55, 0.32, 0.18),
            (0.7, 0.45, 0.28),
        )
    )
    img = _mix(fbm(rng, n, cells=5, octaves=6, persistence=0.45), lo, hi)
    return img * _grain(rng, n, 0.08)[..., None]


Recipe = Callable[[np.random.Generator, int], np.ndarray]

RECIPES: dict[str, Recipe] = {
    "asphalt_dry": _asphalt,
    "asphalt_wet": lambda rng, n: _asphalt(rng, n, wet=True),
    "concrete_wet": _concrete_wet,
    "gravel": _gravel,
    "earth_dry": _earth,
    "earth_wet": lambda rng, n: _earth(rng, n, wet=True),
    "snow_packed": _snow_packed,
    "ice": _ice,
    "dry_sand": lambda rng, n: _sand(rng, n, (0.76, 0.66, 0.46), (0.9, 0.81, 0.6)),
    "lete_sand": lambda rng, n: _sand(
        rng, n, (0.6, 0.56, 0.48), (0.74, 0.7, 0.6), ripples=False
    ),
    "sandy_loam": _loam,
    "loam_wet": lambda rng, n: _loam(rng, n, wet=True),
    "clay": _clay,
    "clay_wet": lambda rng, n: _clay(rng, n, wet=True),
}

_WET_FINISH = {"specular": 0.6, "shininess": 0.7, "reflectance": 0.15}

APPEARANCES: dict[str, Appearance] = (
    {name: Appearance(name) for name in RECIPES}
    | {
        name: Appearance(name, **_WET_FINISH)
        for name in ("asphalt_wet", "concrete_wet", "earth_wet", "loam_wet", "clay_wet")
    }
    | {
        "ice": Appearance("ice", specular=0.9, shininess=0.9, reflectance=0.3),
    }
)


@cache
def texture_rgb(name: str, size: int = TEXTURE_SIZE, seed: int = 0) -> np.ndarray:
    """The texture of material `name` as a (size, size, 3) uint8 image."""
    rng = np.random.default_rng([seed, *name.encode()])
    img = RECIPES[name](rng, size)
    img = np.clip(img, 0, 1)
    out = (img * 255).round().astype(np.uint8)
    out.flags.writeable = False  # cached: callers must not modify it
    return out


def add_look(
    spec: mujoco.MjSpec,
    name: str,
    appearance: Appearance | None = None,
    rgb: tuple[float, float, float] = (0.35, 0.4, 0.45),
) -> str:
    """Add a texture and a material, both called `name`, and return the name.

    Without `appearance` the look is a neutral checkerboard in `rgb`; with
    it, the material's procedural texture (one tile per TILE_SIZE m) and
    gloss. Assign it to a geom with `geom.material = name`.
    """
    if appearance is None:
        spec.add_texture(
            name=name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=rgb,
            rgb2=[c * 0.8 for c in rgb],
            width=512,
            height=512,
        )
        mat = spec.add_material(name=name, texrepeat=[1, 1], texuniform=True)
    else:
        img = texture_rgb(appearance.texture)
        tex = spec.add_texture(
            name=name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=img.shape[1],
            height=img.shape[0],
            nchannel=3,
        )
        tex.data = img.tobytes()  # add_texture(data=...) rejects bytes in 3.3.7
        # With texuniform, texrepeat counts repetitions per metre.
        mat = spec.add_material(
            name=name,
            texrepeat=[1 / TILE_SIZE, 1 / TILE_SIZE],
            texuniform=True,
            specular=appearance.specular,
            shininess=appearance.shininess,
            reflectance=appearance.reflectance,
        )
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
    return name
