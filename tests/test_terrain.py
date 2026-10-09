"""Terrain features: exact geometry where it matters, and a drivable course."""

import mujoco
import numpy as np
import pytest

from surfaces_rl.cli import run_check
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import ContactMaterial, Gap, Hole, Rough, Slope, Steps, terrain
from surfaces_rl.srf.terrain import course_length
from surfaces_rl.vehicles import build_car

PROBE_RADIUS = 0.01


def rest_height(feature, x: float, y: float = 0.0, near: float = 0.0) -> float:
    """Drop a small ball onto the feature at (x, y); return where it settles.

    The ball starts 1 cm above `near`, the expected height. Dropped from high
    up, a 1 cm ball hits fast enough to sink through box seams and the
    heightfield before the soft contact stops it, which tests the probe,
    not the terrain.
    """
    spec = terrain([feature])
    probe = spec.worldbody.add_body(
        name="probe", pos=[x, y, near + PROBE_RADIUS + 0.01]
    )
    probe.add_freejoint()
    probe.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[PROBE_RADIUS, 0, 0])
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return float(data.body("probe").xpos[2]) - PROBE_RADIUS


@pytest.mark.parametrize(
    ("feature", "x", "y", "expected"),
    [
        (Slope(), Slope().length / 2, 0.0, Slope().rise),
        (Steps(), Steps().length / 2, 0.0, Steps().count * Steps().rise),
        (Steps(), 1.5 * Steps().tread, 0.0, Steps().rise),
        (Hole(), Hole().length / 2, Hole().y, -Hole().depth),
        (Hole(), Hole().length / 2, -0.3, 0.0),
        (Gap(), Gap().length / 2, 0.0, -Gap().depth),
    ],
    ids=["slope-plateau", "steps-landing", "steps-first", "hole", "beside-hole", "gap"],
)
def test_feature_heights(feature, x, y, expected):
    assert rest_height(feature, x, y, near=expected) == pytest.approx(
        expected, abs=2e-3
    )


def test_segments_start_and_end_at_ground_level():
    for feature in (Slope(), Steps(), Rough(), Hole(), Gap()):
        assert rest_height(feature, 0.005) == pytest.approx(0.0, abs=2e-3)
        assert rest_height(feature, feature.length - 0.005) == pytest.approx(
            0.0, abs=2e-3
        )


def test_rough_ground_statistics():
    rough = Rough(rms_height=0.01, seed=3)
    z = rough.heights(width=1.0)
    middle = z[:, round(rough.fade / rough.grid) : -round(rough.fade / rough.grid)]
    assert middle.std() == pytest.approx(0.01, rel=0.2)
    np.testing.assert_allclose(z[:, [0, -1]], 0.0, atol=1e-12)
    np.testing.assert_array_equal(z, Rough(rms_height=0.01, seed=3).heights(1.0))
    assert not np.array_equal(z, Rough(rms_height=0.01, seed=4).heights(1.0))


def test_heightfield_keeps_elevations_in_metres():
    """MuJoCo normalises hfield data; the compiled field must give back z."""
    rough = Rough()
    model = terrain([rough]).compile()
    hid = model.hfield("0_rough_rough").id
    size = model.hfield_size[hid]
    gid = model.geom("0_rough_rough").id
    nrow, ncol = model.hfield_nrow[hid], model.hfield_ncol[hid]
    stored = model.geom_pos[gid][2] + size[2] * model.hfield_data.reshape(nrow, ncol)
    np.testing.assert_allclose(stored, rough.heights(width=1.0), atol=1e-6)


def test_terrain_carries_the_material():
    ice = ContactMaterial(friction=(0.05, 0.005, 0.0001))
    model = terrain(material=ice).compile()
    np.testing.assert_allclose(model.geom_friction[:, 0], 0.05)


def test_car_drives_over_default_course():
    """At full throttle the car crosses every default feature and stays upright."""
    features = [Slope(), Steps(), Rough(), Hole(), Gap()]
    model = build_scene(terrain(features), build_car()).compile()
    seconds = 8.0
    report = run_check(model, seconds)
    assert report.finite
    assert report.distance > course_length(features)


def test_car_cannot_climb_a_wall():
    """A step taller than the wheel radius stops the car."""
    model = build_scene(terrain([Steps(rise=0.06, count=1)]), build_car()).compile()
    report = run_check(model, 3.0)
    assert report.distance < Steps().tread
