"""Procedural noise: in range, deterministic, and seamless when tiled."""

import numpy as np
import pytest

from surfaces_rl.srf.noise import cellular, fbm, value_noise


def _seam_jump(a: np.ndarray) -> float:
    """Step across the wrap-around edge relative to the typical neighbour step."""
    inner = np.abs(np.diff(a, axis=1)).mean()
    seam = np.abs(a[:, 0] - a[:, -1]).mean()
    return seam / inner


@pytest.mark.parametrize(
    "make",
    [
        lambda rng: value_noise(rng, 128, 8),
        lambda rng: fbm(rng, 128, cells=4, octaves=4),
        lambda rng: cellular(rng, 128, 8)[0],
    ],
)
def test_noise_tiles_without_seam(make):
    a = make(np.random.default_rng(0))
    assert _seam_jump(a) < 2.0
    assert _seam_jump(a.T) < 2.0


def test_fbm_range_and_determinism():
    a = fbm(np.random.default_rng(1), 64)
    b = fbm(np.random.default_rng(1), 64)
    assert a.min() == 0.0 and a.max() == 1.0
    np.testing.assert_array_equal(a, b)


def test_cellular_f2_not_below_f1():
    f1, f2, ids = cellular(np.random.default_rng(2), 64, 4)
    assert (f2 >= f1).all()
    assert len(np.unique(ids)) == 16
