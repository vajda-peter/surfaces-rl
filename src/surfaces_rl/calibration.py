"""Calibrate MuJoCo contact parameters so a vehicle feels a real material.

Given a `Material` (literature values) and a vehicle, this module finds the
`ContactMaterial` that reproduces the material's `Targets` on that vehicle,
and provides the virtual experiments used to find and verify it:

    sinkage     car resting on the surface; mean wheel penetration
    coast-down  car rolling with a lossless drivetrain; deceleration -> C_rr
    pull test   plate dragged with a slowly growing force; slip onset -> mu
    drop test   car dropped from a height; rebound and peak penetration

Friction and rolling resistance map onto MuJoCo analytically (see
`srf.materials.contact_material`) and the experiments only verify them.
Softness has no closed-form mapping that holds for a whole vehicle, so the
solref time constant is found by bisection on the measured sinkage.

Softness also depends on the ground's geometry. MuJoCo softens each contact
on its own, and a wheel gets 2 contacts on a plane but 1 on a box, so the
same solref sinks twice as deep on a box. The experiments therefore take a
`ground` builder (default `flat`); use `ground=course` to calibrate for the
box track of `srf.features`. On a height field the many contacts also move
the rolling resistance off its analytic mapping, so
`calibrate(..., ground=level_hfield, fit_rolling=True)` finds the rolling
friction by bisection on the coast-down as well. A soil whose wheel reaches
MuJoCo's cap of contacts per geom pair is refused: beyond it MuJoCo drops
contacts, and the softness is no longer the one calibrated.

Like `scene`, this module knows both surfaces and vehicles.
"""

import math
from dataclasses import dataclass, replace
from functools import cache

import mujoco
import numpy as np

from surfaces_rl.scene import TIMESTEP, apply_simulation_options, build_scene
from surfaces_rl.spec import new_spec
from surfaces_rl.srf import ContactMaterial, Ground, flat
from surfaces_rl.srf.materials import Material, Targets, WheelContact, contact_material
from surfaces_rl.vehicles import WHEELS, CarParams, build_car

GRAVITY = 9.81
# Rigid surfaces keep MuJoCo's default solref. It cannot be made much stiffer:
# MuJoCo clamps the time constant to >= 2 * timestep (the "refsafe" rule).
RIGID_SOLREF = (0.02, 1.0)
# Critically damped: the drop test shows dampratio < 1 bounces off the
# ground, which no surface in the library should do.
DAMPRATIO = 1.0
# Pull test: speed (m/s) above which the plate counts as sliding.
SLIP_SPEED = 0.01
BISECTION_STEPS = 30
# Rolling-friction fit on height fields: search friction[2] between 0 and
# this multiple of its analytic value.
ROLL_SCALE_MAX = 3.0
ROLL_BISECTION_STEPS = 12


def wheel_contact(p: CarParams = CarParams()) -> WheelContact:
    """Static load and size of one wheel of the car (load shared by 4 wheels)."""
    model = build_car(p).compile()
    mass = float(model.body_subtreemass[0])
    return WheelContact(
        load=mass * GRAVITY / len(WHEELS),
        width=2 * p.wheel_half_width,
        radius=p.wheel_radius,
    )


def ground_clearance(p: CarParams = CarParams()) -> float:
    """Distance between the chassis bottom and the ground at rest (m)."""
    return p.wheel_radius - p.chassis_half_size[2]


# ---------------------------------------------------------------- experiments


def measure_sinkage(
    contact: ContactMaterial,
    p: CarParams = CarParams(),
    seconds: float = 3.0,
    ground: Ground = flat,
) -> float:
    """Mean over the four wheels of their deepest penetration at rest (m)."""
    deepest, _ = _wheels_at_rest(contact, p, seconds, ground)
    return float(np.mean(deepest))


def wheel_contacts(
    contact: ContactMaterial,
    p: CarParams = CarParams(),
    seconds: float = 3.0,
    ground: Ground = flat,
) -> int:
    """Largest number of contacts any wheel has with the ground at rest."""
    _, counts = _wheels_at_rest(contact, p, seconds, ground)
    return max(counts)


def _wheels_at_rest(
    contact: ContactMaterial, p: CarParams, seconds: float, ground: Ground
) -> tuple[list[float], list[int]]:
    """Per wheel: deepest penetration (m) and number of contacts, at rest."""
    model = build_scene(ground(contact), build_car(p)).compile()
    data = mujoco.MjData(model)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    wheel_ids = [model.geom(f"car/{w}").id for w in WHEELS]
    deepest = dict.fromkeys(wheel_ids, 0.0)
    counts = dict.fromkeys(wheel_ids, 0)
    for c in data.contact[: data.ncon]:
        g = c.geom1 if c.geom1 in deepest else c.geom2
        if g in deepest:
            deepest[g] = max(deepest[g], -c.dist)
            counts[g] += 1
    return list(deepest.values()), list(counts.values())


def coast_down(
    contact: ContactMaterial,
    p: CarParams = CarParams(),
    speed: float = 1.0,
    seconds: float = 0.2,
    ground: Ground = flat,
) -> float:
    """Rolling resistance coefficient C_rr measured from free deceleration.

    Drivetrain and bearing damping are switched off, so the only losses are
    in the contact. Spinning wheels store energy too, so the measured
    deceleration a relates to C_rr through the effective mass:
        C_rr * m * g = a * (m + sum(I_wheel / r**2)).

    The car is launched already rolling (wheel spin = speed / r). Driving it
    up to speed with the motor would leave the rear wheels slipping when the
    throttle is cut. The launch speed of 1 m/s is a compromise. Below about
    0.6 m/s the car on dry sand stops before the window ends (0.6 m/s reads
    0.209 against a target of 0.239). Launched at 2 m/s, its wheels briefly
    leave the ground, and C_rr reads 0.242. MuJoCo pairs slip with motion
    along the contact normal, so a wheel that rolls against rolling friction
    is pushed out of soft ground: the car's sinkage exists only at rest.
    (MuJoCo docs: Computation -> Physical realism and soft contacts.)
    """
    p = replace(p, drive_damping=0.0, bearing_damping=0.0)
    model = build_scene(ground(contact), build_car(p)).compile()
    data = mujoco.MjData(model)
    for _ in range(round(1.0 / model.opt.timestep)):  # settle into the ground
        mujoco.mj_step(model, data)
    data.qvel[0] = speed
    for w in WHEELS:
        data.qvel[model.jnt_dofadr[model.joint(f"car/{w}_spin").id]] = (
            speed / p.wheel_radius
        )
    for _ in range(25):  # let contact forces adjust to the rolling state
        mujoco.mj_step(model, data)
    v0 = float(data.sensor("car/vel").data[0])
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    v1 = float(data.sensor("car/vel").data[0])

    mass = float(model.body_subtreemass[model.body("car/chassis").id])
    wheel_inertia = sum(
        float(model.body_inertia[model.body(f"car/{w}").id].max()) for w in WHEELS
    )
    effective_mass = mass + wheel_inertia / p.wheel_radius**2
    return (v0 - v1) / seconds * effective_mass / (mass * GRAVITY)


def pull_test(contact: ContactMaterial, rate: float = 0.05) -> float:
    """Friction coefficient: horizontal force / weight at which a plate slides.

    A thin plate (10 x 10 x 1 cm, 1 kg) rests on the surface and is pulled by
    a force that grows by `rate` * weight per second. Slip is declared once
    the plate moves faster than SLIP_SPEED. A lower threshold would catch the
    creep that soft contacts show below mu * N.

    Two details keep the reading unbiased:

    - The plate is thin, so the pull hardly tips it. A 10 cm cube tilted by
      ~9 degrees on wet loam before it slid, and the tilting alone moved its
      centre faster than SLIP_SPEED: it read 0.93 instead of 1.00.
    - Once sliding starts at the force mu * W, the net force keeps growing
      at rate * W per second, so the plate reaches SLIP_SPEED only after
      dt = sqrt(2 * SLIP_SPEED / (rate * g)). The force grew by rate * dt in
      the meantime, and that is subtracted (0.010 at the defaults).
    """
    plate = new_spec("plate")
    body = plate.worldbody.add_body(name="plate", pos=[0, 0, 0.005])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.005], mass=1.0)
    spec = flat(contact)
    spec.attach(plate, prefix="plate/", frame=spec.worldbody.add_frame())
    apply_simulation_options(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    bid = model.body("plate/plate").id
    weight = float(model.body_subtreemass[bid]) * GRAVITY
    for _ in range(round(3.0 / model.opt.timestep)):  # settle into soft ground
        mujoco.mj_step(model, data)
    latency = math.sqrt(2 * SLIP_SPEED * rate / GRAVITY)
    t = 0.0
    while t < 4.0 / rate:
        data.xfrc_applied[bid, 0] = rate * t * weight
        mujoco.mj_step(model, data)
        t += model.opt.timestep
        if data.qvel[0] > SLIP_SPEED:
            return rate * t - latency
    return math.inf


@dataclass(frozen=True)
class DropResult:
    rebound: float  # peak height after first lift-off / drop height (0 = no bounce)
    max_penetration: float  # m
    rest_penetration: float  # m


def drop_test(
    contact: ContactMaterial, p: CarParams = CarParams(), height: float = 0.1
) -> DropResult:
    """Drop the car from `height` (m) and watch the first impact."""
    model = build_scene(
        flat(contact), build_car(p), spawn_pos=(0.0, 0.0, height)
    ).compile()
    data = mujoco.MjData(model)
    touching, z, pen = [], [], []
    for _ in range(round(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        touching.append(data.ncon > 0)
        z.append(float(data.qpos[2]))
        pen.append(max((-c.dist for c in data.contact[: data.ncon]), default=0.0))
    touching_a, z_a = np.array(touching), np.array(z)
    first = int(np.argmax(touching_a))
    lifted = ~touching_a[first:]
    rebound = 0.0
    if lifted.any():
        liftoff = first + int(np.argmax(lifted))
        rebound = max(0.0, (z_a[liftoff:].max() - z_a[-1]) / height)
    return DropResult(rebound, max(pen), pen[-1])


# ---------------------------------------------------------------- calibration


def calibrate_timeconst(
    target_sinkage: float,
    p: CarParams = CarParams(),
    dampratio: float = DAMPRATIO,
    rtol: float = 0.02,
    ground: Ground = flat,
) -> float:
    """Bisect log(timeconst) until the car's sinkage matches the target.

    Sinkage grows monotonically with the time constant (roughly with its
    square once penetration exceeds the solimp width).
    """
    probe = contact_material(Targets(1.0, 0.0, None), p.wheel_radius)

    def sinkage(tc: float) -> float:
        c = ContactMaterial(probe.friction, (tc, dampratio), probe.solimp, 3)
        return measure_sinkage(c, p, ground=ground)

    lo, hi = math.log(2 * TIMESTEP), math.log(2.0)
    mid = (lo + hi) / 2
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        z = sinkage(math.exp(mid))
        if abs(z - target_sinkage) <= rtol * target_sinkage:
            break
        lo, hi = (mid, hi) if z < target_sinkage else (lo, mid)
    return math.exp(mid)


def calibrate_rolling(
    contact: ContactMaterial,
    target_crr: float,
    p: CarParams = CarParams(),
    rtol: float = 0.03,
    ground: Ground = flat,
) -> ContactMaterial:
    """Bisect the rolling friction friction[2] until the coast-down hits C_rr.

    The search runs between no rolling friction and ROLL_SCALE_MAX times the
    analytic value already in `contact`. On a height field part of the
    resistance comes from the damping of the many contacts: dry sand
    calibrated on a 2 cm level_hfield (t_c 0.55 s) coasts with C_rr 0.240
    without any rolling friction, its whole target. Raises ValueError
    if the target lies outside what the search range reaches.
    """
    base = contact.friction[2]

    def with_roll(roll: float) -> ContactMaterial:
        slide, torsion, _ = contact.friction
        return replace(contact, friction=(slide, torsion, roll))

    def crr(scale: float) -> float:
        return coast_down(with_roll(base * scale), p, ground=ground)

    lo, hi = 0.0, ROLL_SCALE_MAX
    at_lo = crr(lo)
    if at_lo > target_crr * (1 + rtol):
        raise ValueError(
            f"C_rr {at_lo:.3f} without rolling friction already exceeds {target_crr:.3f}"
        )
    if at_lo >= target_crr * (1 - rtol):
        return with_roll(0.0)
    if crr(hi) < target_crr * (1 - rtol):
        raise ValueError(f"C_rr {target_crr:.3f} not reached on this ground")
    mid = hi
    for _ in range(ROLL_BISECTION_STEPS):
        mid = (lo + hi) / 2
        c = crr(mid)
        if abs(c - target_crr) <= rtol * target_crr:
            break
        lo, hi = (mid, hi) if c < target_crr else (lo, mid)
    return with_roll(base * mid)


@cache
def calibrate(
    material: Material,
    p: CarParams = CarParams(),
    ground: Ground = flat,
    fit_rolling: bool = False,
) -> ContactMaterial:
    """The `ContactMaterial` that makes car `p` feel like `material` on `ground`.

    `ground` matters for soils, whose softness is calibrated on it, and with
    `fit_rolling`, which also fits the rolling friction on it by coast-down
    (for height fields; see the module docstring). Raises ValueError for
    soils the car would sink into beyond its ground clearance, and for soils
    whose resting wheel reaches MuJoCo's cap of contacts per geom pair.
    """
    wheel = wheel_contact(p)
    targets = material.targets(wheel)
    if targets.sinkage is None:
        contact = contact_material(targets, wheel.radius, RIGID_SOLREF)
    else:
        if targets.sinkage >= ground_clearance(p):
            raise ValueError(
                f"{material.name}: sinkage {targets.sinkage * 1e3:.0f} mm exceeds "
                f"ground clearance {ground_clearance(p) * 1e3:.0f} mm"
            )
        tc = calibrate_timeconst(targets.sinkage, p, ground=ground)
        contact = contact_material(targets, wheel.radius, (tc, DAMPRATIO))
        if wheel_contacts(contact, p, ground=ground) >= mujoco.mjMAXCONPAIR:
            raise ValueError(
                f"{material.name}: a wheel reaches MuJoCo's cap of "
                f"{mujoco.mjMAXCONPAIR} contacts per geom pair on this ground"
            )
    if fit_rolling:
        contact = calibrate_rolling(
            contact, targets.rolling_resistance, p, ground=ground
        )
    return contact


@dataclass(frozen=True)
class Verification:
    """Targets next to what the calibrated contact actually produces."""

    material: Material
    targets: Targets
    contact: ContactMaterial
    sinkage: float
    rolling_resistance: float
    friction: float


def verify(material: Material, p: CarParams = CarParams()) -> Verification:
    contact = calibrate(material, p)
    return Verification(
        material=material,
        targets=material.targets(wheel_contact(p)),
        contact=contact,
        sinkage=measure_sinkage(contact, p),
        rolling_resistance=coast_down(contact, p),
        friction=pull_test(contact),
    )
