"""Calibrate MuJoCo contact parameters so a vehicle feels a real material.

Given a `Material` (literature values) and a vehicle, this module finds the
`ContactMaterial` that reproduces the material's `Targets` on that vehicle,
and provides the virtual experiments used to find and verify it:

    sinkage     car resting on the surface; mean wheel penetration
    coast-down  car rolling with a lossless drivetrain; deceleration -> C_rr
    pull test   box dragged with a slowly growing force; slip onset -> mu
    drop test   car dropped from a height; rebound and peak penetration

Friction and rolling resistance map onto MuJoCo analytically (see
`srf.materials.contact_material`) and the experiments only verify them.
Softness has no closed-form mapping that holds for a whole vehicle, so the
solref time constant is found by bisection on the measured sinkage.

Like `scene`, this module knows both surfaces and vehicles.
"""

import math
from dataclasses import dataclass
from functools import cache

import mujoco
import numpy as np

from surfaces_rl.scene import IMPRATIO, TIMESTEP, build_scene
from surfaces_rl.spec import new_spec
from surfaces_rl.srf import ContactMaterial, flat
from surfaces_rl.srf.materials import Material, Targets, WheelContact, contact_material
from surfaces_rl.vehicles import CarParams, build_car

GRAVITY = 9.81
# Rigid surfaces keep MuJoCo's default solref. It cannot be made much stiffer:
# MuJoCo clamps the time constant to >= 2 * timestep (the "refsafe" rule).
RIGID_SOLREF = (0.02, 1.0)
# Critically damped: the drop test shows dampratio < 1 bounces off the
# ground, which no surface in the library should do.
DAMPRATIO = 1.0
WHEELS = ("rear_left", "rear_right", "front_left", "front_right")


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
    contact: ContactMaterial, p: CarParams = CarParams(), seconds: float = 3.0
) -> float:
    """Mean over the four wheels of their deepest penetration at rest (m)."""
    model = build_scene(flat(contact), build_car(p)).compile()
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
    speed: float = 2.0,
    seconds: float = 0.25,
) -> float:
    """Rolling resistance coefficient C_rr measured from free deceleration.

    Drivetrain and bearing damping are switched off, so the only losses are
    in the contact. Spinning wheels store energy too, so the measured
    deceleration a relates to C_rr through the effective mass:
        C_rr * m * g = a * (m + sum(I_wheel / r**2)).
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
    """Friction coefficient: horizontal force / weight when a box starts sliding.

    The force grows by `rate` * weight per second; slip is declared when the
    box moves faster than 1 cm/s. The ramp is slow because slip is detected
    late on low friction, where the box accelerates slowly. The threshold is
    not lower because soft contacts creep at a few mm/s below mu * N.
    """
    box = new_spec("box")
    body = box.worldbody.add_body(name="box", pos=[0, 0, 0.05])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05], mass=1.0)
    spec = flat(contact)
    spec.attach(box, prefix="box/", frame=spec.worldbody.add_frame())
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = IMPRATIO
    model = spec.compile()
    data = mujoco.MjData(model)
    bid = model.body("box/box").id
    weight = float(model.body_subtreemass[bid]) * GRAVITY
    for _ in range(round(3.0 / model.opt.timestep)):  # settle into soft ground
        mujoco.mj_step(model, data)
    t = 0.0
    while t < 4.0 / rate:
        data.xfrc_applied[bid, 0] = rate * t * weight
        mujoco.mj_step(model, data)
        t += model.opt.timestep
        if data.qvel[0] > 0.01:
            return rate * t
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
) -> float:
    """Bisect log(timeconst) until the car's sinkage matches the target.

    Sinkage grows monotonically with the time constant (roughly with its
    square once penetration exceeds the solimp width).
    """
    probe = contact_material(Targets(1.0, 0.0, None), p.wheel_radius)

    def sinkage(tc: float) -> float:
        c = ContactMaterial(probe.friction, (tc, dampratio), probe.solimp, 3)
        return measure_sinkage(c, p)

    lo, hi = math.log(2 * TIMESTEP), math.log(2.0)
    for _ in range(30):
        mid = (lo + hi) / 2
        z = sinkage(math.exp(mid))
        if abs(z - target_sinkage) <= rtol * target_sinkage:
            break
        lo, hi = (mid, hi) if z < target_sinkage else (lo, mid)
    return math.exp(mid)


@cache
def calibrate(material: Material, p: CarParams = CarParams()) -> ContactMaterial:
    """The `ContactMaterial` that makes car `p` feel like `material`.

    Raises ValueError for soils the car would sink into beyond its ground
    clearance.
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
    tc = calibrate_timeconst(targets.sinkage, p)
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
