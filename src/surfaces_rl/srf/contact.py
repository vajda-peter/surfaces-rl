"""Contact material: how a surface feels to anything that touches it.

How MuJoCo decides the parameters of a contact between geoms A and B:

- If A and B have different `priority`, the higher-priority geom's
  friction, solref, solimp and condim are used as-is.
- If priorities are equal, parameters are *mixed*: friction takes the
  element-wise **maximum**, solref/solimp are averaged (weighted by
  `solmix`), condim takes the maximum.

The max rule is a trap: a wheel with the default friction 1.0 on "ice"
with friction 0.05 would still get 1.0. We therefore give every surface
geom `SURFACE_PRIORITY`, which is higher than the default 0 that vehicle
geoms have. The surface then fully owns the contact model, and vehicles
stay surface-agnostic.

Reference: MuJoCo docs, Modeling -> Contact parameters.
"""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco

SURFACE_PRIORITY = 1


@dataclass(frozen=True)
class ContactMaterial:
    """Contact parameters imposed by a surface. Defaults equal MuJoCo's.

    friction: (sliding, torsional, rolling) coefficients. Torsional and
        rolling only take effect with condim >= 4 and 6 respectively.
    solref: (timeconst, dampratio) of the contact "spring". Larger
        timeconst = softer, slower contact; dampratio 1 = critically damped.
    solimp: (dmin, dmax, width, midpoint, power) impedance curve: how much
        constraint force is generated as a function of penetration depth.
    condim: 1 frictionless, 3 sliding, 4 +torsional, 6 +rolling friction.
    """

    friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    solref: tuple[float, float] = (0.02, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    condim: int = 3

    def apply(self, geom: mujoco.MjsGeom) -> None:
        """Write these parameters onto a surface geom and give it priority."""
        geom.friction = self.friction
        geom.solref = self.solref
        geom.solimp = self.solimp
        geom.condim = self.condim
        geom.priority = SURFACE_PRIORITY


# A ground builder turns a ContactMaterial into a surface MjSpec (e.g. `flat` or `course`).
Ground = Callable[[ContactMaterial], mujoco.MjSpec]
