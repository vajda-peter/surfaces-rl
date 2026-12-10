"""Terrain features: geometry where it belongs, the surface owns the contact,
and what the RC car can and cannot drive over."""

import functools

import mujoco
import numpy as np
import pytest

from surfaces_rl.calibration import (
    calibrate,
    coast_down,
    measure_sinkage,
    wheel_contact,
)
from surfaces_rl.srf import (
    MATERIALS,
    SURFACE_PRIORITY,
    ContactMaterial,
    Gap,
    Patch,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
    level_hfield,
)
from surfaces_rl.srf.features import FLOOR_DEPTH
from surfaces_rl.traversability import drive_course

ICE = ContactMaterial(friction=(0.1, 0.005, 0.0001))
ALL = (
    Step(0.01),
    Slope(0.15, 0.05),
    Gap(0.04),
    Rough(0.02),
    Pothole(0.03, 0.2, y=0.12),
    Patch(1.0, material=ICE),
)


@pytest.fixture(scope="module")
def built():
    model = course(features=ALL).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.fixture(scope="module")
def asphalt():
    return calibrate(MATERIALS["asphalt_dry"], ground=course)


def surface_height(built, x: float, y: float = 0.0) -> float:
    """Height of the first surface below (x, y), found with a downward ray."""
    model, data = built
    geom = np.zeros(1, np.int32)
    start, down = np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0])
    return 1.0 - mujoco.mj_ray(model, data, start, down, None, 1, -1, geom)


def test_sites_mark_where_features_start_and_the_track_ends(built):
    model, _ = built
    x = [float(model.site(f"feature{i}").pos[0]) for i in range(len(ALL))]
    assert x[0] == pytest.approx(1.0)
    for i in range(1, len(ALL)):
        assert x[i] == pytest.approx(x[i - 1] + ALL[i - 1].length + 1.0)
    assert model.site("finish").pos[0] == pytest.approx(x[-1] + ALL[-1].length + 2.0)


def test_surface_owns_every_contact(built):
    model, _ = built
    assert (model.geom_priority == SURFACE_PRIORITY).all()
    assert model.geom("step0").friction[0] == ContactMaterial().friction[0]
    assert model.geom("patch5").friction[0] == ICE.friction[0]


def test_surface_heights(built):
    model, _ = built
    x = [float(model.site(f"feature{i}").pos[0]) for i in range(len(ALL))]
    step, slope, _, rough, pothole, _ = ALL

    def h(px: float, py: float = 0.0) -> float:
        return surface_height(built, px, py)

    assert h(0.0) == pytest.approx(0.0, abs=1e-9)
    assert h(x[0] + step.run / 2) == pytest.approx(step.height)
    assert h(x[1] + slope.ramp / 2) == pytest.approx(slope.height / 2)
    assert h(x[1] + slope.ramp + slope.top / 2) == pytest.approx(slope.height)
    assert h(x[2] + 0.02) == pytest.approx(-FLOOR_DEPTH)  # a gap: only floor below
    # Sample 1 mm inside the stretch: a ray exactly on a height field's edge
    # hits its end face instead of the top.
    ends = (x[3] + 1e-3, x[3] + rough.length - 1e-3)
    profile = [h(px) for px in np.linspace(*ends, 101)]
    assert abs(profile[0]) < 1e-4 and abs(profile[-1]) < 1e-4  # no step at the ends
    assert max(np.abs(profile)) <= rough.height / 2 + 1e-9
    centre = x[4] + pothole.length / 2
    assert h(centre, pothole.y) == pytest.approx(-pothole.depth)
    assert h(centre, pothole.y + pothole.diameter) == pytest.approx(0.0, abs=1e-9)


def test_slope_angle_is_checked():
    with pytest.raises(ValueError, match="angle"):
        Slope(angle=1.2)


@pytest.mark.parametrize(
    ("feature", "passes"),
    [
        (Step(0.02), True),
        (Step(0.04), False),  # limit ~32 mm, 0.63 of the wheel radius
        (Gap(0.05), True),
        (Gap(0.2), False),  # limit ~114 mm, crossed at full speed
        (Slope(0.2, 0.3), True),
        (Slope(0.45, 0.3), False),  # limit ~19 deg: the breakover angle
        (Pothole(0.01, 0.3), True),
        (Pothole(0.04, 0.3), False),  # wider than the track: both wheels drop
        (Pothole(0.08, 0.2, y=0.12), True),  # under one wheel: stands on three
        (Rough(0.02), True),
        (Patch(1.0, material=ICE), True),
    ],
    ids=[
        "step-2cm",
        "step-4cm",
        "gap-5cm",
        "gap-20cm",
        "slope-11deg",
        "slope-26deg",
        "pothole-1cm",
        "pothole-4cm",
        "pothole-one-wheel",
        "rough-2cm",
        "ice-patch",
    ],
)
def test_what_the_car_can_drive_over(asphalt, feature, passes):
    assert drive_course([feature], asphalt).passed == passes


def test_car_drives_the_whole_course(asphalt):
    run = drive_course(ALL, asphalt)
    assert run.passed and not run.tipped


def test_softness_depends_on_the_ground_geometry():
    """MuJoCo softens each contact on its own; a wheel gets 2 contacts on a
    plane but 1 on a box, so a plane calibration sinks twice as deep on the
    box track. Calibrating on the track itself fixes that."""
    sand = MATERIALS["dry_sand"]
    target = sand.targets(wheel_contact()).sinkage
    assert target is not None
    assert measure_sinkage(calibrate(sand), ground=course) > 1.8 * target
    on_track = calibrate(sand, ground=course)
    assert measure_sinkage(on_track, ground=course) == pytest.approx(target, rel=0.03)


def test_soil_calibrated_on_a_height_field():
    """A wheel gets about ten contacts on a 2 cm height field, so the box
    calibration barely sinks there. Calibrating softness on the height field
    fixes the sinkage but moves the rolling resistance off its analytic
    mapping, so the rolling friction is fitted there as well."""
    loam = MATERIALS["sandy_loam"]
    t = loam.targets(wheel_contact())
    assert t.sinkage is not None
    on_boxes = calibrate(loam, ground=course)
    assert measure_sinkage(on_boxes, ground=level_hfield) < 0.5 * t.sinkage
    on_hfield = calibrate(loam, ground=level_hfield, fit_rolling=True)
    sinkage = measure_sinkage(on_hfield, ground=level_hfield)
    assert sinkage == pytest.approx(t.sinkage, rel=0.03)
    crr = coast_down(on_hfield, ground=level_hfield)
    assert crr == pytest.approx(t.rolling_resistance, rel=0.05)


def test_soil_is_refused_where_a_wheel_reaches_the_contact_cap():
    """On a 1 cm grid a wheel in dry sand reaches MuJoCo's 50 contacts per
    geom pair, beyond which contacts are dropped."""
    fine = functools.partial(level_hfield, cell=0.01)
    with pytest.raises(ValueError, match="contacts per geom pair"):
        calibrate(MATERIALS["dry_sand"], ground=fine)
