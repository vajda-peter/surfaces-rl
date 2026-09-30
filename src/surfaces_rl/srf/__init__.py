"""srf — parameterised surface library (Milestone M2).

Each builder returns a fresh `mujoco.MjSpec` holding one surface. Surface
geoms carry a `ContactMaterial` with raised priority, so the surface alone
decides friction and softness of every contact made with it.
"""

from surfaces_rl.srf.contact import SURFACE_PRIORITY, ContactMaterial
from surfaces_rl.srf.flat import flat
from surfaces_rl.srf.materials import MATERIALS, Material

__all__ = ["MATERIALS", "SURFACE_PRIORITY", "ContactMaterial", "Material", "flat"]
