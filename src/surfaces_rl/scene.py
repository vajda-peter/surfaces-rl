"""Combine a surface and a vehicle into one compiled-ready MuJoCo world.

This is the only module that knows about both sides. Everything global
(timestep, integrator, lighting) lives here, so surface and vehicle
specs stay small and reusable.
"""

import math

import mujoco
import numpy as np

from surfaces_rl.spec import new_spec

TIMESTEP = 0.002  # s
# Ratio of frictional to normal constraint impedance. MuJoCo softens friction
# with the same solref as the normal direction, so on soft ground (large
# timeconst) bodies creep sideways below mu * N: with impratio 1 on dry sand,
# a 1 kg cube with 10 cm edges starts sliding at 0.47 instead of 0.70, and
# the thin plate of the pull test at 0.68. impratio = 10 makes friction stiff
# again (0.70 for both) without changing sinkage; needs elliptic cones.
IMPRATIO = 10.0


def apply_simulation_options(spec: mujoco.MjSpec) -> None:
    """Apply the library's standard solver options to a spec.

    Every simulation and calibration experiment uses these settings:
    - 2 ms timestep with `implicitfast` (keeps stiff wheels and servos stable);
    - elliptic friction cones (model tyre friction more faithfully than the
      default pyramidal approximation) with `IMPRATIO` to prevent sideways creep
      on soft soils.
    """
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = IMPRATIO


def quat_yaw(quat: np.ndarray) -> float:
    """Heading angle (rad) about +z from a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_upright(quat: np.ndarray) -> float:
    """World z-component of the body's up-axis (1 = level, <= 0 = inverted)."""
    _, x, y, _ = quat
    return float(1 - 2 * (x * x + y * y))


def build_scene(
    surface: mujoco.MjSpec,
    vehicle: mujoco.MjSpec,
    spawn_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spawn_yaw: float = 0.0,
) -> mujoco.MjSpec:
    """Attach `surface` at the origin and `vehicle` at the spawn pose.

    Names from the children get prefixed ("surface/ground", "car/throttle"),
    so any surface can be combined with any vehicle without name clashes.
    Children are copied before attaching: MuJoCo 3.3.7 crashes when the
    same child spec is attached twice, and copying keeps the caller's specs
    reusable.
    """
    spec = new_spec("scene")
    apply_simulation_options(spec)

    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.55, 0.7, 0.85],
        rgb2=[0.1, 0.12, 0.15],
        width=512,
        height=512,
    )
    spec.worldbody.add_light(
        name="sun",
        pos=[0, 0, 10],
        dir=[0.3, 0.3, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=True,
    )

    spec.attach(
        surface.copy(),
        prefix="surface/",
        frame=spec.worldbody.add_frame(name="surface_mount"),
    )
    spawn = spec.worldbody.add_frame(
        name="spawn",
        pos=spawn_pos,
        quat=[np.cos(spawn_yaw / 2), 0, 0, np.sin(spawn_yaw / 2)],
    )
    spec.attach(vehicle.copy(), prefix="car/", frame=spawn)
    return spec
