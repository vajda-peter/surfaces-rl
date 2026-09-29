"""Shared MjSpec conventions for every builder in this package."""

import mujoco


def new_spec(name: str) -> mujoco.MjSpec:
    """Return an empty spec that uses radians for all angles.

    A fresh `mujoco.MjSpec()` interprets angles (joint ranges, euler
    rotations, ...) in *degrees*, like MJCF files do. Mixing that up
    silently shrinks a 0.5 rad steering range to 0.5 degrees, so all
    builders go through this function instead.
    """
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.compiler.degree = False
    return spec
