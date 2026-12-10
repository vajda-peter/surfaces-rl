"""srf — parameterised surface library.

Each builder returns a fresh `mujoco.MjSpec` holding one surface: `flat`
ground or a `course` of terrain features. Surface geoms carry a
`ContactMaterial` with raised priority, so the surface alone decides
friction and softness of every contact made with it.
"""

from surfaces_rl.srf.contact import SURFACE_PRIORITY, ContactMaterial, Ground
from surfaces_rl.srf.features import (
    Feature,
    Gap,
    Patch,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
    level_hfield,
)
from surfaces_rl.srf.flat import flat
from surfaces_rl.srf.materials import MATERIALS, Material

__all__ = [
    "MATERIALS",
    "SURFACE_PRIORITY",
    "ContactMaterial",
    "Feature",
    "Gap",
    "Ground",
    "Material",
    "Patch",
    "Pothole",
    "Rough",
    "Slope",
    "Step",
    "course",
    "flat",
    "level_hfield",
]
