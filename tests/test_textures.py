"""Every library material has a deterministic texture and an appearance."""

import numpy as np
import pytest

from surfaces_rl.srf import MATERIALS
from surfaces_rl.srf.textures import APPEARANCES, RECIPES, texture_rgb


def test_every_material_has_a_look():
    assert set(MATERIALS) == set(RECIPES) == set(APPEARANCES)


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_texture_shape_and_determinism(name):
    img = texture_rgb(name, 64)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    texture_rgb.cache_clear()
    np.testing.assert_array_equal(img, texture_rgb(name, 64))


def test_materials_look_different():
    means = {n: texture_rgb(n, 64).mean(axis=(0, 1)) for n in RECIPES}
    names = sorted(means)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert np.abs(means[a] - means[b]).max() > 3, (a, b)


def test_wet_surfaces_are_glossier_than_dry():
    assert (
        APPEARANCES["asphalt_wet"].reflectance > APPEARANCES["asphalt_dry"].reflectance
    )
    assert APPEARANCES["ice"].specular > APPEARANCES["snow_packed"].specular
