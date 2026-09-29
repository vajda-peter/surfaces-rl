"""The car compiles on its own and exposes the controls/sensors the RL side relies on."""

import numpy as np
import pytest

from surfaces_rl.vehicles import CarParams, build_car


@pytest.fixture(scope="module")
def car_model():
    return build_car().compile()


def test_controls(car_model):
    assert [car_model.actuator(i).name for i in range(car_model.nu)] == [
        "throttle",
        "steer",
    ]


def test_steer_range_is_in_radians(car_model):
    """Regression: a fresh MjSpec reads angles as degrees (0.5 -> 0.0087 rad)."""
    max_steer = CarParams().max_steer
    np.testing.assert_allclose(
        car_model.joint("steer_left").range, [-max_steer, max_steer]
    )


def test_sensors(car_model):
    names = {car_model.sensor(i).name for i in range(car_model.nsensor)}
    assert {
        "pos",
        "quat",
        "vel",
        "gyro",
        "rear_left_speed",
        "front_right_speed",
    } <= names


def test_wheels_touch_ground_plane(car_model):
    """Chassis spawns at wheel_radius, so wheel bottoms are at z = 0."""
    p = CarParams()
    assert car_model.body("chassis").pos[2] == pytest.approx(p.wheel_radius)
    assert car_model.body("rear_left").pos[2] == 0.0


def test_builder_returns_fresh_specs():
    """MuJoCo 3.3.7 segfaults when one child spec is attached twice; builders must not share."""
    assert build_car() is not build_car()
