"""The small cart of thesis Chapter 2 does what the chapter says it does.

examples/ holds the chapter's listings word for word: cart.xml (Listing 2.1),
drive_cart.py (Listing 2.2) and cart_contacts.py (Listing 2.3). cart_spec.py
builds the same cart in code; the chapter no longer prints it.
library_example.py is the listing of Chapter 6, the car on calibrated ice.
"""

import runpy
from pathlib import Path

import mujoco
import numpy as np
import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"


@pytest.fixture(scope="module")
def xml_model():
    return mujoco.MjModel.from_xml_path(str(EXAMPLES / "cart.xml"))


@pytest.fixture(scope="module")
def code_model():
    return runpy.run_path(str(EXAMPLES / "cart_spec.py"))["model"]


def assert_same_fields(actual, expected, fields):
    for field in fields:
        np.testing.assert_allclose(
            getattr(actual, field), getattr(expected, field), atol=1e-9, err_msg=field
        )


def test_time_step_and_mass_quoted_in_the_text(xml_model):
    assert xml_model.opt.timestep == 0.002
    assert mujoco.mj_getTotalmass(xml_model) == pytest.approx(2.2)


def test_full_throttle_reaches_the_quoted_speed(monkeypatch, capsys):
    """About 2.6 m/s, as the comment in the listing of Chapter 2 says."""
    monkeypatch.chdir(EXAMPLES)
    runpy.run_path("drive_cart.py")
    speed = float(capsys.readouterr().out)
    assert speed == pytest.approx(2.6, abs=0.05)
    assert speed < 6.0 / 2.2  # 0.3 N*m on a 5 cm wheel is 6 N, for one second


def test_resting_cart_prints_the_contacts_quoted_in_the_listing(monkeypatch, capsys):
    """Four contacts, two per wheel, 0.2 mm deep: the comments of Listing 2.3."""
    monkeypatch.chdir(EXAMPLES)
    runpy.run_path("cart_contacts.py")
    printed = capsys.readouterr().out.splitlines()
    source = (EXAMPLES / "cart_contacts.py").read_text().splitlines()
    quoted = [line[2:].split("    ")[0].rstrip() for line in source if line[:2] == "# "]
    assert printed == quoted
    assert len(printed) == 4


def test_library_example_spins_on_ice_as_quoted(monkeypatch, capsys):
    """0.71 m in 2 s on ice, 2.3 m on dry asphalt: the comment of Chapter 6."""
    monkeypatch.chdir(EXAMPLES)
    globals_ = runpy.run_path("library_example.py")
    assert float(capsys.readouterr().out) == pytest.approx(0.71, abs=0.005)

    from surfaces_rl.calibration import calibrate
    from surfaces_rl.srf import MATERIALS

    asphalt = calibrate(MATERIALS["asphalt_dry"])
    model = globals_["build_scene"](globals_["flat"](asphalt), globals_["build_car"]())
    model = model.compile()
    data = mujoco.MjData(model)
    data.ctrl[model.actuator("car/throttle").id] = 1.0
    mujoco.mj_step(model, data, nstep=1000)
    assert data.sensor("car/pos").data[0] == pytest.approx(2.3, abs=0.05)


@pytest.mark.parametrize("name", ["chassis", "rear", "front"])
def test_code_builds_the_same_bodies_as_the_xml(xml_model, code_model, name):
    assert_same_fields(
        code_model.body(name),
        xml_model.body(name),
        ("pos", "quat", "mass", "inertia", "ipos", "iquat"),
    )


@pytest.mark.parametrize("name", ["chassis", "rear", "front"])
def test_code_builds_the_same_geoms_as_the_xml(xml_model, code_model, name):
    """A wheel left without its rotation would stand on its flat side."""
    assert_same_fields(
        code_model.geom(code_model.body(name).geomadr[0]),
        xml_model.geom(xml_model.body(name).geomadr[0]),
        ("type", "size", "pos", "quat"),
    )


@pytest.mark.parametrize("name", ["root", "rear_spin", "front_spin"])
def test_code_builds_the_same_joints_as_the_xml(xml_model, code_model, name):
    assert_same_fields(
        code_model.joint(name), xml_model.joint(name), ("type", "pos", "axis")
    )
