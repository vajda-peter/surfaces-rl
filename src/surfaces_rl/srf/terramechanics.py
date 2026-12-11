"""Bekker terramechanics: how deep a rigid wheel sinks into soft soil.

MuJoCo has no notion of soil. We use the classical Bekker model only to
compute *targets* (sinkage, rolling resistance, traction limit) that a
MuJoCo contact is then calibrated to reproduce (see `surfaces_rl.calibration`).

All formulas are for a rigid wheel of diameter D and width b carrying a
vertical load W, as given in Wong, *Theory of Ground Vehicles*, ch. 2
(pressure-sinkage relation of Bekker 1969):

    pressure-sinkage     p = (k_c / b + k_phi) * z**n
    static sinkage       z0 = (3 W / ((3 - n) (k_c + b k_phi) sqrt(D))) ** (2 / (2n + 1))
    compaction resistance R_c = (k_c + b k_phi) * z0**(n + 1) / (n + 1)
    max thrust (Mohr-Coulomb)  F_max = A c + W tan(phi),  A = b * l,  l = sqrt(D z0)

Caveat, also noted by Wong: the model was fitted on full-size wheels and is
less accurate for wheels much smaller than ~0.5 m, like an RC car's 10 cm.
Meirion-Griffith and Spenko (J. Terramechanics 50(1), 2013) give a
diameter-dependent correction. We use Bekker for the *relative* ordering and
magnitude of soils, not exact values.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BekkerSoil:
    """Bekker soil parameters in the units they are tabulated in.

    n: sinkage exponent (-)
    k_c: cohesive modulus, kN/m^(n+1)
    k_phi: frictional modulus, kN/m^(n+2)
    c: cohesion, kPa
    phi_deg: internal friction angle, degrees
    """

    n: float
    k_c: float
    k_phi: float
    c: float
    phi_deg: float

    def _k_eq(self, width: float) -> float:
        """k_c + b k_phi in SI units, N/m^(n+1)."""
        return 1e3 * (self.k_c + width * self.k_phi)

    def static_sinkage(self, load: float, width: float, diameter: float) -> float:
        """Sinkage z0 (m) of a rigid wheel under `load` (N), width/diameter in m."""
        base = 3 * load / ((3 - self.n) * self._k_eq(width) * math.sqrt(diameter))
        return base ** (2 / (2 * self.n + 1))

    def compaction_resistance(self, sinkage: float, width: float) -> float:
        """Force (N) needed to plough the rut of depth `sinkage` (m)."""
        return self._k_eq(width) * sinkage ** (self.n + 1) / (self.n + 1)

    def traction_coefficient(
        self, load: float, width: float, diameter: float, sinkage: float
    ) -> float:
        """Max thrust / load: an equivalent Coulomb friction coefficient."""
        area = width * math.sqrt(diameter * sinkage)
        return (
            area * 1e3 * self.c + load * math.tan(math.radians(self.phi_deg))
        ) / load


# Wong, Theory of Ground Vehicles, 3rd ed. (2001), Table 2.3, p. 136, also
# reproduced in Table 1 of Schepelmann et al., NASA/TM-20250006958 (2025).
# Moisture content in names. FIRM_SAND is the row Wong labels "LETE sand".
# Its name here describes it: it sinks a tenth as deep as DRY_SAND.
DRY_SAND = BekkerSoil(n=1.1, k_c=0.99, k_phi=1528.43, c=1.04, phi_deg=28)
FIRM_SAND = BekkerSoil(n=0.79, k_c=102, k_phi=5301, c=1.3, phi_deg=31.1)
SANDY_LOAM_15 = BekkerSoil(n=0.7, k_c=5.27, k_phi=1515.04, c=1.72, phi_deg=29)
SANDY_LOAM_32 = BekkerSoil(n=0.5, k_c=0.77, k_phi=51.91, c=5.17, phi_deg=11)
CLAYEY_SOIL_38 = BekkerSoil(n=0.5, k_c=13.19, k_phi=692.15, c=4.14, phi_deg=13)
CLAYEY_SOIL_55 = BekkerSoil(n=0.7, k_c=16.03, k_phi=1262.53, c=2.07, phi_deg=10)
SNOW_US = BekkerSoil(n=1.6, k_c=4.37, k_phi=196.72, c=1.03, phi_deg=19.7)
SNOW_SWEDEN = BekkerSoil(n=1.44, k_c=10.55, k_phi=66.08, c=6, phi_deg=20.7)
