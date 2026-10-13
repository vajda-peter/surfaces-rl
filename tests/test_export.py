"""The XML in models/ is a faithful, up-to-date view of the Python builders."""

import numpy as np
import pytest

from surfaces_rl.cli import run_check
from surfaces_rl.export import EXAMPLE_COURSE, DEFAULT_DIR, load_exported, render_models
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import course, flat
from surfaces_rl.vehicles import build_car


@pytest.mark.parametrize("name", sorted(render_models()))
def test_committed_xml_is_up_to_date(name):
    committed = (DEFAULT_DIR / name).read_text()
    assert (
        committed == render_models()[name]
    ), f"models/{name} is stale; run: uv run surfaces-rl export"


def test_xml_scene_matches_python_scene():
    """Loading the XML gives the same compiled model as building it in Python."""
    from_python = build_scene(flat(), build_car()).compile()
    from_xml = load_exported(DEFAULT_DIR / "scene.xml")
    for field in (
        "opt.timestep",
        "body_pos",
        "body_mass",
        "geom_size",
        "geom_friction",
        "geom_solref",
        "geom_priority",
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        obj_py, obj_xml = from_python, from_xml
        for part in field.split("."):
            obj_py, obj_xml = getattr(obj_py, part), getattr(obj_xml, part)
        np.testing.assert_allclose(obj_xml, obj_py, err_msg=field)


def test_xml_scene_drives_identically():
    from_python = run_check(build_scene(flat(), build_car()).compile(), seconds=1.0)
    from_xml = run_check(load_exported(DEFAULT_DIR / "scene.xml"), seconds=1.0)
    assert from_xml.distance == pytest.approx(from_python.distance, rel=1e-6)


def test_xml_course_matches_python_course():
    """Same geometry, to the 6 significant digits that MJCF numbers keep."""
    from_python = course(features=EXAMPLE_COURSE).compile()
    from_xml = load_exported(DEFAULT_DIR / "course.xml")
    for field in ("geom_pos", "geom_quat", "geom_size", "geom_friction", "site_pos"):
        np.testing.assert_allclose(
            getattr(from_xml, field),
            getattr(from_python, field),
            atol=1e-5,
            err_msg=field,
        )
