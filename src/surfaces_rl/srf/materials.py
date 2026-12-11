"""Real-world surface materials, described by measurable properties.

A `Material` does not store MuJoCo parameters. It stores what the literature
reports about a surface, and turns that into physical `Targets` for a given
wheel: friction coefficient, rolling resistance coefficient and static
sinkage. `surfaces_rl.calibration` then finds the `ContactMaterial` that
makes the simulated vehicle hit those targets.

Why the detour: MuJoCo's contact softness is defined in acceleration space,
so the same `solref` makes a 0.1 kg box and a 10 kg box sink equally deep,
while a real soil lets a heavier wheel sink deeper. Softness and rolling
resistance therefore only have a meaning *relative to a wheel*, and the
mapping has to be calibrated per vehicle.

Sources (full references in the thesis, `sources.md`):
    [Wong]  J. Y. Wong, Theory of Ground Vehicles, 3rd ed. (Wiley, 2001).
            Peak/sliding tyre-road friction: Table 1.2, p. 29. Rolling
            resistance: Table 1.1, p. 18, reproduced from [Bosch].
    [Bosch] Bosch Automotive Handbook, 4th ed. (1996).
    [Bekker] soil parameters: Wong (2001), Table 2.3, p. 136, also
            reproduced in Schepelmann et al., NASA/TM-20250006958, Table 1.

Dry pavement uses C_rr = 0.015, a round value between Wong's empirical
formulas for passenger-car tyres on a smooth road at low speed: 0.0136 for
radial-ply (Eq. 1.1) and 0.0169 for bias-ply tyres (Eq. 1.2), p. 17.
Table 1.1 gives 0.013 for car tyres on concrete or asphalt. The value was
first read from a quotation of the 2nd edition (see `sources.md`), which was
not checked in the book. Every result uses 0.015.
"""

import math
from dataclasses import dataclass

from surfaces_rl.srf import terramechanics as tm
from surfaces_rl.srf.contact import ContactMaterial

# MuJoCo's default torsional friction (m). Kept for every material: tyre
# spin resistance is not what the thesis studies.
TORSIONAL_FRICTION = 0.005


@dataclass(frozen=True)
class WheelContact:
    """What touches the surface: one wheel of the vehicle being calibrated."""

    load: float  # N, static vertical load on one wheel
    width: float  # m
    radius: float  # m

    @property
    def diameter(self) -> float:
        return 2 * self.radius


@dataclass(frozen=True)
class Targets:
    """Physical behaviour a calibrated contact must reproduce."""

    friction: float  # Coulomb coefficient (-)
    rolling_resistance: float  # C_rr = resisting force / normal force (-)
    sinkage: float | None  # m under static load; None = rigid ground


@dataclass(frozen=True)
class Material:
    """A surface as the literature describes it.

    Rigid surfaces use tabulated tyre-road values. Real tyre friction depends
    on slip: it peaks (mu_peak) at a few percent of slip and drops to
    mu_sliding once the wheel spins or locks [Wong]. A MuJoCo contact has a
    single Coulomb coefficient, so the targets use mu_peak, the most grip a
    wheel can get. mu_sliding is kept as data for the thesis: a spinning
    wheel in the simulation keeps mu_peak, 5-43 % more grip than a real one
    (ice: 0.10 instead of 0.07).

    Deformable surfaces derive all targets from Bekker soil parameters.
    """

    name: str
    description: str
    source: str
    # Paved / rigid surfaces: tabulated tyre-road values.
    mu_peak: float | None = None
    mu_sliding: float | None = None
    crr: float | None = None
    # Deformable surfaces: everything derived from Bekker soil parameters.
    soil: tm.BekkerSoil | None = None

    def __post_init__(self) -> None:
        if self.soil is None:
            if self.mu_peak is None or self.crr is None:
                raise ValueError(
                    f"{self.name}: rigid material requires mu_peak and crr"
                )
        elif self.mu_peak is not None or self.crr is not None:
            raise ValueError(
                f"{self.name}: specify either Bekker soil or rigid mu_peak/crr, not both"
            )

    def targets(self, wheel: WheelContact) -> Targets:
        if self.soil is None:
            if self.mu_peak is None or self.crr is None:
                raise ValueError(f"{self.name}: missing mu_peak or crr")
            return Targets(self.mu_peak, self.crr, None)
        z = self.soil.static_sinkage(wheel.load, wheel.width, wheel.diameter)
        return Targets(
            friction=self.soil.traction_coefficient(
                wheel.load, wheel.width, wheel.diameter, z
            ),
            rolling_resistance=self.soil.compaction_resistance(z, wheel.width)
            / wheel.load,
            sinkage=z,
        )


def contact_material(
    targets: Targets, wheel_radius: float, solref: tuple[float, float] = (0.02, 1.0)
) -> ContactMaterial:
    """Map targets to MuJoCo parameters, with softness given by `solref`.

    - friction[0] is the Coulomb coefficient directly.
    - friction[2] is MuJoCo's rolling friction, a *length*: resisting torque
      = friction[2] * normal force. A rolling resistance force C_rr * N at a
      wheel of radius r is the torque C_rr * N * r, so friction[2] = C_rr * r.
      Rolling friction is only active with condim = 6.
    - friction[2] is then divided by sqrt(1 - (C_rr / mu)**2). With elliptic
      cones MuJoCo bounds all friction components of a contact together:
      (f_t / mu)**2 + (tau_roll / friction[2])**2 + (torsion term) <= N**2.
      A freely rolling wheel carries a tangential force of about C_rr * N,
      so its rolling torque can only reach sqrt(1 - (C_rr / mu)**2) of
      friction[2] * N. Without the correction dry sand coasts 6 % too far.
      (MuJoCo docs: Computation -> Contact -> condim, Friction cones.)
    - solref is found by `calibration.calibrate` to hit `targets.sinkage`.
    """
    ratio = targets.rolling_resistance / targets.friction
    if ratio >= 1:
        raise ValueError(
            f"rolling resistance {targets.rolling_resistance:.3f} is not below "
            f"friction {targets.friction:.3f}: a wheel could not roll"
        )
    return ContactMaterial(
        friction=(
            targets.friction,
            TORSIONAL_FRICTION,
            targets.rolling_resistance * wheel_radius / math.sqrt(1 - ratio**2),
        ),
        solref=solref,
        condim=6,
    )


_WONG = "Wong 2001, Table 1.2 (friction)"
_BOSCH = "C_rr Wong 2001, Table 1.1, from Bosch"
_ASSUMED_CRR = "C_rr not tabulated; assumed equal to dry pavement (0.015)"

MATERIALS: dict[str, Material] = {
    m.name: m
    for m in (
        # --- Rigid surfaces: friction from Wong's table, softness = MuJoCo default.
        Material(
            "asphalt_dry",
            "Dry asphalt or concrete",
            f"{_WONG}; C_rr chosen between Wong 2001, Eqs. 1.1 and 1.2, p. 17 "
            "(0.0136 and 0.0169; Table 1.1: 0.013)",
            mu_peak=0.85,  # 0.80-0.90
            mu_sliding=0.75,
            crr=0.015,
        ),
        Material(
            "asphalt_wet",
            "Wet asphalt",
            f"{_WONG}; {_ASSUMED_CRR}",
            mu_peak=0.60,  # 0.50-0.70
            mu_sliding=0.525,  # 0.45-0.60
            crr=0.015,
        ),
        Material(
            "concrete_wet",
            "Wet concrete",
            f"{_WONG}; {_ASSUMED_CRR}",
            mu_peak=0.80,
            mu_sliding=0.70,
            crr=0.015,
        ),
        Material(
            "gravel",
            "Rolled gravel",
            f"{_WONG}; {_BOSCH} (rolled gravel)",
            mu_peak=0.60,
            mu_sliding=0.55,
            crr=0.02,
        ),
        Material(
            "earth_dry",
            "Dry earth road",
            f"{_WONG}; {_BOSCH} (unpaved road)",
            mu_peak=0.68,
            mu_sliding=0.65,
            crr=0.05,
        ),
        Material(
            "earth_wet",
            "Wet earth road",
            f"{_WONG}; {_BOSCH} (unpaved road)",
            mu_peak=0.55,
            mu_sliding=0.45,  # 0.40-0.50
            crr=0.05,
        ),
        Material(
            "snow_packed",
            "Hard-packed snow",
            f"{_WONG}; {_ASSUMED_CRR}",
            mu_peak=0.20,
            mu_sliding=0.15,
            crr=0.015,
        ),
        Material(
            "ice",
            "Ice",
            f"{_WONG}; {_ASSUMED_CRR}",
            mu_peak=0.10,
            mu_sliding=0.07,
            crr=0.015,
        ),
        # --- Deformable surfaces: all targets derived from Bekker parameters.
        Material("dry_sand", "Dry sand", "Bekker/Wong: dry sand", soil=tm.DRY_SAND),
        # Key kept from Wong's row name: DriveToGoal draws surfaces by index into the
        # sorted keys, so renaming it would change which surface each episode gets.
        Material("lete_sand", "Firm sand", "Bekker/Wong: LETE sand", soil=tm.FIRM_SAND),
        Material(
            "sandy_loam",
            "Sandy loam, 15 % moisture",
            "Bekker/Wong: sandy loam 15 %",
            soil=tm.SANDY_LOAM_15,
        ),
        Material(
            "loam_wet",
            "Sandy loam, 32 % moisture",
            "Bekker/Wong: sandy loam 32 %",
            soil=tm.SANDY_LOAM_32,
        ),
        Material(
            "clay",
            "Clayey soil, 38 % moisture",
            "Bekker/Wong: clayey soil 38 %",
            soil=tm.CLAYEY_SOIL_38,
        ),
        Material(
            "clay_wet",
            "Clayey soil, 55 % moisture",
            "Bekker/Wong: clayey soil 55 %",
            soil=tm.CLAYEY_SOIL_55,
        ),
    )
}

# Soils whose Bekker sinkage for the RC car exceeds its ground clearance.
# Kept out of MATERIALS (the car would be high-centred), but listed so the
# thesis can report why.
TOO_SOFT: dict[str, Material] = {
    m.name: m
    for m in (
        Material(
            "snow_fresh_us", "Fresh snow (US)", "Bekker/Wong: snow US", soil=tm.SNOW_US
        ),
        Material(
            "snow_fresh_sweden",
            "Fresh snow (Sweden)",
            "Bekker/Wong: snow Sweden",
            soil=tm.SNOW_SWEDEN,
        ),
    )
}
