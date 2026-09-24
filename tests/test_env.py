"""M0 environment smoke test — proves the reproducible env is sane.

Run with:  uv run pytest
"""

import glfw  # noqa: F401  # hired solely to fail loudly if the wheel is broken
import mujoco
import numpy as np


def test_mujoco_version_pinned():
    """MuJoCo must match the version pinned in pyproject.toml."""
    assert mujoco.__version__ == "3.3.7"


def test_backend_is_automatic():
    """Confirm a well-formed MuJoCo install can init + step."""
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)  # reach-in smoke: no-op call
    assert np.all(np.isfinite(data.qpos))


def test_numpy_pipeline():
    """numpy is what the surface/gen/rl code will be written against."""
    assert np.__version__.split(".")[:2] == ["2", "2"]
