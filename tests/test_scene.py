"""Surface + vehicle assembled into one world: contacts, spawn pose, driving."""

import mujoco
import numpy as np
import pytest

from surfaces_rl.cli import run_check
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import ContactMaterial, flat
from surfaces_rl.vehicles import build_car

ICE = ContactMaterial(friction=(0.05, 0.005, 0.0001))


def settled(model: mujoco.MjModel, seconds: float = 0.2) -> mujoco.MjData:
    data = mujoco.MjData(model)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return data


def test_surface_owns_contact_friction():
    """With priority, contacts use the surface's friction, not max(wheel, surface)."""
    model = build_scene(flat(ICE), build_car()).compile()
    data = settled(model)
    assert data.ncon > 0
    for contact in data.contact:
        assert contact.friction[0] == pytest.approx(ICE.friction[0])


def test_vehicle_only_touches_ground():
    """Vehicle geoms never collide with each other, even while steering hard."""
    model = build_scene(flat(), build_car()).compile()
    data = mujoco.MjData(model)
    data.ctrl[model.actuator("car/steer").id] = model.actuator_ctrlrange[1][1]
    ground = model.geom("surface/ground").id
    for _ in range(250):
        mujoco.mj_step(model, data)
        assert all(ground in (c.geom1, c.geom2) for c in data.contact)


def test_spawn_pose():
    model = build_scene(
        flat(), build_car(), spawn_pos=(1.0, 2.0, 0.0), spawn_yaw=np.pi / 2
    ).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.sensor("car/pos").data[:2], [1.0, 2.0])
    np.testing.assert_allclose(
        data.sensor("car/quat").data, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)], atol=1e-9
    )


def test_specs_are_reusable_across_scenes():
    """build_scene copies children; attaching the same spec twice would segfault."""
    car, ground = build_car(), flat()
    for _ in range(2):
        build_scene(ground, car).compile()


def test_drives_forward_on_asphalt():
    report = run_check(build_scene(flat(), build_car()).compile(), seconds=2.0)
    assert report.ok
    assert report.distance > 1.0
    assert report.rear_wheel_slip < 0.05


def test_wheels_spin_on_ice():
    asphalt = run_check(build_scene(flat(), build_car()).compile(), seconds=2.0)
    ice = run_check(build_scene(flat(ICE), build_car()).compile(), seconds=2.0)
    assert ice.ok
    assert ice.distance < 0.5 * asphalt.distance
    assert ice.rear_wheel_slip > 0.3
