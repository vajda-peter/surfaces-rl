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
same solref sinks twice as deep on a box. The sinkage experiments therefore
take a `ground` builder (default `flat`); use `ground=course` to calibrate
for the box track of `srf.features`.

Like `scene`, this module knows both surfaces and vehicles.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import mujoco
import numpy as np

from surfaces_rl.scene import IMPRATIO, TIMESTEP, build_scene
from surfaces_rl.spec import new_spec
from surfaces_rl.srf import ContactMaterial, flat
from surfaces_rl.srf.materials import Material, Targets, WheelContact, contact_material
from surfaces_rl.vehicles import CarParams, build_car

# Builds a ground surface from contact parameters, e.g. `flat` or `course`.
Ground = Callable[[ContactMaterial], mujoco.MjSpec]

GRAVITY = 9.81
# Rigid surfaces keep MuJoCo's default solref. It cannot be made much stiffer:
# MuJoCo clamps the time constant to >= 2 * timestep (the "refsafe" rule).
RIGID_SOLREF = (0.02, 1.0)
# Critically damped: the drop test shows dampratio < 1 bounces off the
# ground, which no surface in the library should do.
DAMPRATIO = 1.0
WHEELS = ("rear_left", "rear_right", "front_left", "front_right")
# Pull test: speed (m/s) above which the plate counts as sliding.
SLIP_SPEED = 0.01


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
    model = build_scene(ground(contact), build_car(p)).compile()
    data = mujoco.MjData(model)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    wheel_ids = {model.geom(f"car/{w}").id for w in WHEELS}
    deepest: dict[int, float] = {}
    for c in data.contact[: data.ncon]:
        g = c.geom1 if c.geom1 in wheel_ids else c.geom2
        if g in wheel_ids:
            deepest[g] = max(deepest.get(g, 0.0), -c.dist)
    return float(np.mean([deepest.get(g, 0.0) for g in wheel_ids]))


def coast_down(
    contact: ContactMaterial,
    p: CarParams = CarParams(),
    speed: float = 1.0,
    seconds: float = 0.2,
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
    p = CarParams(**{**p.__dict__, "drive_damping": 0.0, "bearing_damping": 0.0})
    model = build_scene(flat(contact), build_car(p)).compile()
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
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = IMPRATIO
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
    for _ in range(30):
        mid = (lo + hi) / 2
        z = sinkage(math.exp(mid))
        if abs(z - target_sinkage) <= rtol * target_sinkage:
            break
        lo, hi = (mid, hi) if z < target_sinkage else (lo, mid)
    return math.exp(mid)


@cache
def calibrate(
    material: Material, p: CarParams = CarParams(), ground: Ground = flat
) -> ContactMaterial:
    """The `ContactMaterial` that makes car `p` feel like `material` on `ground`.

    `ground` only matters for soils: their softness is calibrated on it
    (see the module docstring). Raises ValueError for soils the car would
    sink into beyond its ground clearance.
    """
    wheel = wheel_contact(p)
    targets = material.targets(wheel)
    if targets.sinkage is None:
        return contact_material(targets, wheel.radius, RIGID_SOLREF)
    if targets.sinkage >= ground_clearance(p):
        raise ValueError(
            f"{material.name}: sinkage {targets.sinkage * 1e3:.0f} mm exceeds "
            f"ground clearance {ground_clearance(p) * 1e3:.0f} mm"
        )
    tc = calibrate_timeconst(targets.sinkage, p, ground=ground)
    return contact_material(targets, wheel.radius, (tc, DAMPRATIO))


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
