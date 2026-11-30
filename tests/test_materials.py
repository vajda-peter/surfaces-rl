"""Material library and calibration: targets are physical, the sim reproduces them."""

from dataclasses import replace

import mujoco
import pytest

from surfaces_rl.calibration import (
    calibrate,
    coast_down,
    ground_clearance,
    measure_sinkage,
    pull_test,
    wheel_contact,
)
from surfaces_rl.cli import run_check
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, ContactMaterial, flat
from surfaces_rl.srf import terramechanics as tm
from surfaces_rl.spec import new_spec
from surfaces_rl.srf.materials import TOO_SOFT
from surfaces_rl.vehicles import build_car


def test_bekker_sinkage_hand_computed():
    """Dry sand under 6 N on a 3 cm x 10 cm wheel, computed by hand: ~10 mm."""
    z = tm.DRY_SAND.static_sinkage(load=6.0, width=0.03, diameter=0.1)
    assert z == pytest.approx(0.0101, rel=0.01)


def test_bekker_rolling_resistance_matches_wong_order_of_magnitude():
    """Compaction resistance on sand is ~0.2-0.3, as Wong tabulates for cars (0.3)."""
    wheel = wheel_contact()
    t = MATERIALS["dry_sand"].targets(wheel)
    assert 0.15 < t.rolling_resistance < 0.35


def test_mujoco_softness_is_mass_independent():
    """Why softness must be calibrated per vehicle: solref is acceleration-level."""

    def box_sinkage(mass: float) -> float:
        box = new_spec("box")
        body = box.worldbody.add_body(name="b", pos=[0, 0, 0.05])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05] * 3, mass=mass)
        model = build_scene(flat(ContactMaterial(solref=(0.1, 1.0))), box).compile()
        data = mujoco.MjData(model)
        for _ in range(1500):
            mujoco.mj_step(model, data)
        return max(-c.dist for c in data.contact[: data.ncon])

    assert box_sinkage(0.1) == pytest.approx(box_sinkage(10.0), rel=1e-3)


@pytest.mark.parametrize("name", sorted(MATERIALS))
def test_calibrated_material_hits_targets(name):
    material = MATERIALS[name]
    contact = calibrate(material)
    t = material.targets(wheel_contact())
    if t.sinkage is not None:
        assert measure_sinkage(contact) == pytest.approx(t.sinkage, rel=0.03)
    # Rolling resistance maps analytically; worst case clay_wet reads -4.4 %.
    assert coast_down(contact) == pytest.approx(t.rolling_resistance, rel=0.05)
    assert pull_test(contact) == pytest.approx(t.friction, abs=0.01)


@pytest.mark.parametrize("name", sorted(MATERIALS))
def test_car_drives_on_every_material(name):
    model = build_scene(flat(calibrate(MATERIALS[name])), build_car()).compile()
    report = run_check(model, seconds=2.0)
    assert report.ok


def test_rolling_friction_lifts_the_car_only_briefly():
    """Known limitation: rolling friction makes the car hop, a little.

    MuJoCo's contact model pairs slip with motion along the contact normal
    ("the only way to initiate slip is to generate some motion in the normal
    direction", docs: Computation -> Physical realism and soft contacts). A
    rolling wheel always slips in the rolling direction, so with condim 6 the
    car leaves the ground for single time steps: on a dry earth road ~11 % of
    the steps at full throttle, with ~0.2 mm of vertical motion. Neither the
    solver nor cone type nor impratio changes that. Without rolling friction
    the car never leaves the ground.
    """
    contact = calibrate(MATERIALS["earth_dry"])
    rolling = run_check(build_scene(flat(contact), build_car()).compile(), 3.0)
    no_rolling = run_check(
        build_scene(flat(replace(contact, condim=3)), build_car()).compile(), 3.0
    )
    assert no_rolling.airborne == 0.0
    assert rolling.airborne < 0.15


def test_softer_ground_is_slower():
    def distance(name: str) -> float:
        model = build_scene(flat(calibrate(MATERIALS[name])), build_car()).compile()
        return run_check(model, seconds=2.0).distance

    assert distance("asphalt_dry") > distance("sandy_loam") > distance("dry_sand")


@pytest.mark.parametrize("name", sorted(TOO_SOFT))
def test_too_soft_soils_are_rejected(name):
    sinkage = TOO_SOFT[name].targets(wheel_contact()).sinkage
    assert sinkage is not None and sinkage > ground_clearance()
    with pytest.raises(ValueError, match="ground clearance"):
        calibrate(TOO_SOFT[name])
