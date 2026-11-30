"""Interactive MuJoCo viewer for manual driving and trained RL policies.

On macOS, MuJoCo's passive viewer requires `mjpython`:

    uv run mjpython -m surfaces_rl view --material gravel
    uv run mjpython -m surfaces_rl view --policy results/rl/e1_asphalt/seed0 --material ice
"""

from __future__ import annotations

import functools
import sys
import time
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from surfaces_rl.srf import MATERIALS, flat
from surfaces_rl.srf.textures import APPEARANCES

# GLFW key codes delivered to the passive viewer's key_callback.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_END = 262, 263, 264, 265, 269
THROTTLE_STEP = 0.25
STEER_STEP = 0.1  # rad
VIEWER_FPS = 60


def _launch_passive(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    key_callback: Callable[[int], None] | None = None,
    macos_hint: str,
) -> mujoco.viewer.Handle:
    """Launch MuJoCo's passive viewer with a helpful macOS `mjpython` hint."""
    import mujoco.viewer

    try:
        return mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
    except RuntimeError as err:
        if sys.platform == "darwin":
            print(f"On macOS the viewer must run under mjpython:\n  {macos_hint}")
        raise SystemExit(str(err)) from err


def view(model: mujoco.MjModel) -> int:
    """Open the interactive viewer and drive the car with the arrow keys."""
    data = mujoco.MjData(model)
    throttle_id = model.actuator("car/throttle").id
    steer_id = model.actuator("car/steer").id
    max_steer = model.actuator_ctrlrange[steer_id][1]

    def on_key(key: int) -> None:
        if key == KEY_UP:
            data.ctrl[throttle_id] = min(data.ctrl[throttle_id] + THROTTLE_STEP, 1.0)
        elif key == KEY_DOWN:
            data.ctrl[throttle_id] = max(data.ctrl[throttle_id] - THROTTLE_STEP, -1.0)
        elif key == KEY_LEFT:
            data.ctrl[steer_id] = min(data.ctrl[steer_id] + STEER_STEP, max_steer)
        elif key == KEY_RIGHT:
            data.ctrl[steer_id] = max(data.ctrl[steer_id] - STEER_STEP, -max_steer)
        elif key == KEY_END:
            data.ctrl[:] = 0
        else:
            return
        print(
            f"throttle {data.ctrl[throttle_id]:+.2f}  steer {data.ctrl[steer_id]:+.2f} rad"
        )

    print(
        "arrows: up/down throttle, left/right steer, End: stop. Close window to quit."
    )
    viewer = _launch_passive(
        model,
        data,
        key_callback=on_key,
        macos_hint="uv run mjpython -m surfaces_rl view",
    )
    with viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("car/chassis").id
        viewer.cam.distance = 1.5
        viewer.cam.azimuth = 0.0  # look along +x, i.e. from behind the car
        viewer.cam.elevation = -20.0

        frame = 1.0 / VIEWER_FPS
        steps_per_frame = max(1, round(frame / model.opt.timestep))
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, frame - (time.perf_counter() - start)))
    return 0


def view_policy(run: str, material: str) -> int:
    """Let a trained RL agent drive on `material`; a new goal after every episode."""
    try:
        from surfaces_rl.rl.env import DriveToGoal
        from surfaces_rl.rl.evaluate import deterministic
        from surfaces_rl.rl.train import load
    except ImportError as err:
        raise SystemExit(
            f"{err}\nViewing a trained policy needs the RL dependencies: uv sync --extra rl"
        ) from err
    from surfaces_rl.calibration import calibrate

    path = Path(run)
    policy = deterministic(load(path.parent if path.suffix == ".zip" else path))
    env = DriveToGoal(
        {material: calibrate(MATERIALS[material])},
        ground=functools.partial(flat, appearance=APPEARANCES[material]),
    )
    obs, _ = env.reset(seed=0)
    print(f"{run} driving on {material}; the green disc is the goal. Close to quit.")
    viewer = _launch_passive(
        env.model,
        env.data,
        macos_hint="uv run mjpython -m surfaces_rl view --policy ...",
    )
    with viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.model.body("car/chassis").id
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 0.0, -30.0
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                obs, _, terminated, truncated, info = env.step(policy(obs))
                if terminated or truncated:
                    outcome = (
                        "stopped at the goal"
                        if info["success"]
                        else info["failure"] or "time out"
                    )
                    print(
                        f"  {outcome} after {info['time']:.2f} s, overshoot {info['overshoot']:.2f} m"
                    )
                    obs, _ = env.reset()
                _draw_goal(viewer.user_scn, env.goal, env.task.goal_radius)
            viewer.sync()
            time.sleep(
                max(0.0, env.task.control_period - (time.perf_counter() - start))
            )
    return 0


def _draw_goal(scene: mujoco.MjvScene, goal: np.ndarray, radius: float) -> None:
    """Draw a flat green disc of `radius` on top of the ground at `goal`."""
    mujoco.mjv_initGeom(
        scene.geoms[0],
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, 0.001, 0.0]),
        np.array([goal[0], goal[1], 0.001]),
        np.eye(3).flatten(),
        np.array([0.1, 0.8, 0.3, 0.5], np.float32),
    )
    scene.ngeom = 1
