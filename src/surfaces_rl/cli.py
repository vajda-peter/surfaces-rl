"""Command line entry point: `surfaces-rl check | view | export`.

check   compile the scene, drive straight at full throttle, report and
        fail loudly if anything is non-finite or the car tipped over
view    interactive viewer; drive with the arrow keys (macOS: run under
        `mjpython`, see README)
export  write the models as plain MJCF into models/ for reading
"""

import argparse
import sys
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from surfaces_rl.scene import build_scene
from surfaces_rl.srf import ContactMaterial, flat, terrain
from surfaces_rl.vehicles import build_car

# GLFW key codes, as delivered to the passive viewer's key_callback.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_END = 262, 263, 264, 265, 269
THROTTLE_STEP = 0.25
STEER_STEP = 0.1  # rad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="surfaces-rl", description=__doc__)
    parser.add_argument("command", choices=["check", "view", "export"])
    parser.add_argument(
        "--friction",
        type=float,
        default=ContactMaterial().friction[0],
        help="sliding friction of the ground (1.0 ~ dry asphalt, 0.05 ~ ice)",
    )
    parser.add_argument(
        "--terrain",
        action="store_true",
        help="drive the obstacle course (slope, steps, rough, hole, gap) instead of flat ground",
    )
    parser.add_argument("--seconds", type=float, default=3.0, help="check duration")
    args = parser.parse_args(argv)

    if args.command == "export":
        from surfaces_rl.export import export_models

        for path in export_models():
            print(f"wrote {path}")
        return 0

    base = ContactMaterial()
    material = ContactMaterial(friction=(args.friction, *base.friction[1:]))
    ground = terrain(material=material) if args.terrain else flat(material)
    model = build_scene(ground, build_car()).compile()

    if args.command == "check":
        return check(model, args.seconds)
    return view(model)


@dataclass(frozen=True)
class CheckReport:
    distance: float  # m travelled forward
    speed: float  # m/s forward, at the end
    rear_wheel_slip: float  # 0 = pure rolling, 1 = spinning in place
    upright: float  # z-component of the chassis up-axis; 1 = level
    finite: bool

    @property
    def ok(self) -> bool:
        return self.finite and self.upright > 0.9 and self.distance > 0


def run_check(model: mujoco.MjModel, seconds: float) -> CheckReport:
    data = mujoco.MjData(model)
    data.ctrl[model.actuator("car/throttle").id] = 1.0
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)

    speed = float(data.sensor("car/vel").data[0])
    wheel_radius = float(model.geom("car/rear_left").size[0])
    wheel_speed = wheel_radius * float(
        np.mean([data.sensor(f"car/rear_{s}_speed").data[0] for s in ("left", "right")])
    )
    slip = (wheel_speed - speed) / max(abs(wheel_speed), abs(speed), 1e-6)
    quat = data.sensor("car/quat").data
    upright = 1 - 2 * (quat[1] ** 2 + quat[2] ** 2)
    return CheckReport(
        distance=float(data.sensor("car/pos").data[0]),
        speed=speed,
        rear_wheel_slip=slip,
        upright=float(upright),
        finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
    )


def check(model: mujoco.MjModel, seconds: float) -> int:
    r = run_check(model, seconds)
    friction = model.geom_friction[model.body_geomadr[0], 0]
    print(f"ground friction  {friction:.3f}")
    print(f"after {seconds:.1f} s of full throttle:")
    print(f"  distance       {r.distance:7.3f} m")
    print(f"  speed          {r.speed:7.3f} m/s")
    print(f"  rear slip      {r.rear_wheel_slip:7.3f}   (0 rolling, 1 spinning)")
    print(f"  upright        {r.upright:7.3f}   (1 level)")
    print("OK" if r.ok else "FAILED")
    return 0 if r.ok else 1


def view(model: mujoco.MjModel) -> int:
    import mujoco.viewer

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
    try:
        viewer = mujoco.viewer.launch_passive(model, data, key_callback=on_key)
    except RuntimeError as err:
        if sys.platform == "darwin":
            print(
                "On macOS the viewer must run under mjpython:\n  uv run mjpython -m surfaces_rl view"
            )
        raise SystemExit(str(err)) from err

    with viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("car/chassis").id
        viewer.cam.distance = 1.5
        viewer.cam.azimuth = 0.0  # look along +x, i.e. from behind the car
        viewer.cam.elevation = -20.0

        frame = 1 / 60
        steps_per_frame = max(1, round(frame / model.opt.timestep))
        while viewer.is_running():
            start = time.perf_counter()
            with viewer.lock():
                for _ in range(steps_per_frame):
                    mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0.0, frame - (time.perf_counter() - start)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
