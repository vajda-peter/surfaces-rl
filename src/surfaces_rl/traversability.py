"""Which terrain features a vehicle can drive over: measured, not assumed.

`drive_course` drives the car down a course at full throttle while a simple
steering controller holds the centre line, and reports whether it got past
the features. `limit` bisects one feature parameter (step height, slope
angle, gap width, ...) for the largest value the car still gets past, and
`limits` runs the standard SWEEPS for one surface material.
`material_limits` first calibrates a library material for each feature.

Results are specific to the vehicle and the surface material. For the RC car
they are best read relative to its geometry: wheel radius 5 cm, ground
clearance 2.5 cm, wheelbase 30 cm. On grippy ground the slope limit is the
car's breakover angle (the chassis grounds on the crest), on ice it is
traction. Like `calibration`, this module knows both surfaces and vehicles.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from surfaces_rl.calibration import calibrate
from surfaces_rl.scene import build_scene, quat_upright, quat_yaw
from surfaces_rl.srf import ContactMaterial, Material
from surfaces_rl.srf.features import (
    Feature,
    Gap,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
    level_hfield,
)
from surfaces_rl.vehicles import CarParams, build_car

FINISH = 2.0  # m of flat track after the last feature
CLEARED = 0.5  # m past the last feature the chassis must reach: the whole car
STUCK_AFTER = 3.0  # s without PROGRESS_EPS of progress ends a run early
PROGRESS_EPS = 0.01  # m, minimum forward gain that resets the stuck timer
UPRIGHT_THRESHOLD = 0.5  # z of chassis up-axis below which the car has tipped
MIN_SPEED = 0.1  # m/s; the default time limit lets the car crawl this slowly
# Steering controller: steer = -(K_LATERAL * y + K_HEADING * yaw), clipped.
K_LATERAL = 1.0  # rad per m off the centre line
K_HEADING = 1.0  # rad per rad of heading error


@dataclass(frozen=True)
class Run:
    passed: bool  # the chassis got CLEARED m past the last feature
    time: float  # s until it did, or until the run ended
    furthest: float  # m, largest chassis x reached
    tipped: bool  # the chassis rolled or pitched over
    stopped_at: int | None = None  # index of the feature the car did not get past


def drive_course(
    features: Sequence[Feature],
    contact: ContactMaterial = ContactMaterial(),
    p: CarParams = CarParams(),
    seconds: float | None = None,
) -> Run:
    """Drive over `features` on a course of `contact` at full throttle.

    The run ends when the car has passed, tipped over, made no progress for
    STUCK_AFTER seconds, or used up `seconds` (default: enough to cover the
    course at MIN_SPEED).
    """
    model = build_scene(
        course(contact, features, finish=FINISH), build_car(p)
    ).compile()
    data = mujoco.MjData(model)
    goal = float(model.site("surface/finish").pos[0]) - FINISH + CLEARED
    if seconds is None:
        seconds = goal / MIN_SPEED
    throttle = model.actuator("car/throttle").id
    steer = model.actuator("car/steer").id
    data.ctrl[throttle] = 1.0

    ends = [
        float(model.site(f"surface/feature{i}").pos[0]) + f.length
        for i, f in enumerate(features)
    ]

    def stopped(furthest: float, tipped: bool) -> Run:
        at = next((i for i, end in enumerate(ends) if furthest < end), None)
        return Run(False, data.time, furthest, tipped, at)

    furthest, last_progress = -math.inf, 0.0
    while data.time < seconds:
        x, y = data.sensor("car/pos").data[:2]
        quat = data.sensor("car/quat").data
        yaw = quat_yaw(quat)
        data.ctrl[steer] = np.clip(
            -(K_LATERAL * y + K_HEADING * yaw), -p.max_steer, p.max_steer
        )
        mujoco.mj_step(model, data)

        if x > goal:
            return Run(True, data.time, float(x), False)
        if quat_upright(quat) < UPRIGHT_THRESHOLD:
            return stopped(max(furthest, float(x)), tipped=True)
        if x > furthest + PROGRESS_EPS:
            furthest, last_progress = float(x), data.time
        elif data.time - last_progress > STUCK_AFTER:
            break
    return stopped(furthest, tipped=False)


def limit(
    make: Callable[[float], Feature],
    lo: float,
    hi: float,
    contact: ContactMaterial = ContactMaterial(),
    p: CarParams = CarParams(),
    tol: float | None = None,
) -> float:
    """Largest value in [lo, hi] for which the car gets past `make(value)`.

    Assumes passing is monotonic in the value, e.g. `make = lambda h: Step(h)`.
    Returns hi if even hi passes and raises ValueError if lo does not.
    """
    tol = (hi - lo) / 64 if tol is None else tol

    def passes(value: float) -> bool:
        return drive_course([make(value)], contact, p).passed

    if not passes(lo):
        raise ValueError(f"the car does not pass even at {lo}")
    if passes(hi):
        return hi
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if passes(mid) else (lo, mid)
    return lo


@dataclass(frozen=True)
class Sweep:
    """One feature parameter to find the limit of, with its search range."""

    label: str
    unit: str
    scale: float  # value * scale is printed in `unit`
    make: Callable[[float], Feature]
    lo: float
    hi: float


SWEEPS = (
    Sweep("step height", "mm", 1e3, lambda h: Step(h), 0.002, 0.05),
    Sweep("gap width", "mm", 1e3, lambda w: Gap(w), 0.01, 0.3),
    # A 30 cm hill: its flanks are longer than the car, so the car has to
    # climb rather than coast up on momentum.
    Sweep(
        "slope angle", "deg", 180 / math.pi, lambda a: Slope(a, height=0.3), 0.01, 1.0
    ),
    # 30 cm across: wider than the car's track, so both wheels drop in. A
    # narrower hole under one wheel leaves the car standing on the other
    # three, because the car has no suspension.
    Sweep("pothole depth", "mm", 1e3, lambda d: Pothole(d, diameter=0.3), 0.002, 0.08),
    Sweep("rough height", "mm", 1e3, lambda h: Rough(h), 0.002, 0.08),
)

# The materials the traversability table covers (`surfaces-rl features`,
# scripts/feature_figures.py): rigid ground from grippy to slippery, and soils.
TABLE_MATERIALS = (
    "asphalt_dry",
    "gravel",
    "earth_dry",
    "snow_packed",
    "ice",
    "sandy_loam",
    "dry_sand",
)


def limits(
    contact: ContactMaterial,
    p: CarParams = CarParams(),
    rough: ContactMaterial | None = None,
) -> dict[str, float | None]:
    """The limit of every sweep in SWEEPS; None if even its lower bound fails.

    rough: material of the rough ground alone, e.g. a soil calibrated on a
        height field; by default the rough ground is made of `contact`.
    """
    out: dict[str, float | None] = {}
    for sweep in SWEEPS:
        make = sweep.make
        if rough is not None and isinstance(make(sweep.lo), Rough):
            make = lambda h: Rough(h, material=rough)  # noqa: E731
        try:
            out[sweep.label] = limit(make, sweep.lo, sweep.hi, contact, p)
        except ValueError:
            out[sweep.label] = None
    return out


def material_limits(
    material: Material, p: CarParams = CarParams()
) -> dict[str, float | None]:
    """`limits` of `material`, calibrated for the geometry of each feature.

    The course is calibrated on boxes. A soil on rough ground is calibrated
    on a level height field with the same 2 cm grid, softness and rolling
    friction both. Potholes keep the box calibration: on their 1 cm grid a
    wheel in a soil can reach MuJoCo's cap of contacts per geom pair, so
    their soil limits are indicative only.
    """
    contact = calibrate(material, p, ground=course)
    rough = None
    if material.soil is not None:
        rough = calibrate(material, p, ground=level_hfield, fit_rolling=True)
    return limits(contact, p, rough)
