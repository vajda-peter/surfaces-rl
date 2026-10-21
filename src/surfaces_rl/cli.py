"""Command line entry point: `surfaces-rl check|view|materials|features|export`.

check      compile the scene, drive straight at full throttle, report and
           fail loudly if anything is non-finite or the car tipped over
view       interactive viewer; drive with the arrow keys (macOS: run under
           `mjpython`, see README)
materials  calibrate every library material for the car and print its
           targets next to what the simulation measures
features   measure the largest step, gap, slope, ... the car gets past on
           several materials (takes a few minutes)
export     write the models as plain MJCF into models/ for reading
train      train PPO for an RL experiment (--experiment), one run per seed
evaluate   evaluate the trained runs of an experiment on its test surfaces
           and print success, time to goal and overshoot per surface

check and view drive on flat ground, or with --course on a course with
every terrain feature once. view --policy lets a trained agent drive.
train and evaluate need the RL dependencies: uv sync --extra rl.
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from surfaces_rl.scene import build_scene
from surfaces_rl.srf import (
    MATERIALS,
    ContactMaterial,
    Feature,
    Gap,
    Patch,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
    flat,
)
from surfaces_rl.srf.textures import APPEARANCES
from surfaces_rl.vehicles import build_car

if TYPE_CHECKING:
    from surfaces_rl.rl.evaluate import Estimate
    from surfaces_rl.rl.experiments import Experiment

# GLFW key codes, as delivered to the passive viewer's key_callback.
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_END = 262, 263, 264, 265, 269
THROTTLE_STEP = 0.25
STEER_STEP = 0.1  # rad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="surfaces-rl",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=[
            "check",
            "view",
            "materials",
            "features",
            "export",
            "train",
            "evaluate",
        ],
    )
    ground = parser.add_mutually_exclusive_group()
    ground.add_argument(
        "--friction",
        type=float,
        help="sliding friction of a MuJoCo-default ground (1.0 ~ asphalt, 0.05 ~ ice)",
    )
    ground.add_argument(
        "--material",
        choices=sorted(MATERIALS),
        help="calibrated library material to drive on (see `materials`)",
    )
    parser.add_argument(
        "--course",
        action="store_true",
        help="drive over every terrain feature instead of flat ground",
    )
    parser.add_argument("--seconds", type=float, default=3.0, help="check duration")
    rl = parser.add_argument_group("RL (train, evaluate, view --policy)")
    rl.add_argument(
        "--experiment",
        default="e1_asphalt",
        help="e1_asphalt, e2_mixture or e2_all (see surfaces_rl/rl/experiments.py)",
    )
    rl.add_argument("--seeds", type=int, nargs="+", help="runs to train or evaluate")
    rl.add_argument("--steps", type=int, help="environment steps per training run")
    rl.add_argument(
        "--policy",
        help="view: a run directory (results/rl/<experiment>/seed<k>) to drive",
    )
    args = parser.parse_args(argv)

    if args.command in ("train", "evaluate"):
        return rl_command(args)
    if args.command == "view" and args.policy:
        return view_policy(args.policy, args.material or "asphalt_dry")

    if args.command == "materials":
        return materials()
    if args.command == "features":
        return features()
    if args.command == "export":
        from surfaces_rl.export import export_models

        for path in export_models():
            print(f"wrote {path}")
        return 0

    appearance = None
    if args.material:
        from surfaces_rl.calibration import calibrate

        # Soft soils are calibrated on the geometry they are driven on.
        contact = calibrate(
            MATERIALS[args.material], ground=course if args.course else flat
        )
        appearance = APPEARANCES[args.material]
    else:
        base = ContactMaterial()
        friction = base.friction[0] if args.friction is None else args.friction
        contact = ContactMaterial(friction=(friction, *base.friction[1:]))

    if args.command == "check" and args.course:
        return check_course(contact)
    if args.course:
        surface = course(contact, demo_features(), appearance=appearance)
    else:
        surface = flat(contact, appearance=appearance)
    model = build_scene(surface, build_car()).compile()
    if args.command == "check":
        return check(model, args.seconds)
    return view(model)


def demo_features() -> tuple[Feature, ...]:
    """Every terrain feature once, each small enough for the car to pass."""
    from surfaces_rl.calibration import calibrate

    ice = calibrate(MATERIALS["ice"], ground=course)
    return (
        Step(0.02),
        Slope(angle=0.2, height=0.1),
        Gap(0.05),
        Rough(0.02),
        Pothole(depth=0.02, diameter=0.3),
        Patch(1.0, material=ice, appearance=APPEARANCES["ice"]),
    )


def check_course(contact: ContactMaterial) -> int:
    """Drive the demo course; fail only if the car tipped over.

    Getting stopped by a feature is a result, not an error: no car climbs
    an 11 degree slope on ice.
    """
    from surfaces_rl.traversability import drive_course

    features = demo_features()
    run = drive_course(features, contact)
    print("demo course: " + ", ".join(type(f).__name__.lower() for f in features))
    if run.passed:
        print(f"  passed every feature in {run.time:.2f} s")
    elif run.stopped_at is not None:
        name = type(features[run.stopped_at]).__name__.lower()
        print(
            f"  stopped by feature {run.stopped_at} ({name}) at x = {run.furthest:.2f} m"
        )
    print(f"  tipped over    {run.tipped}")
    print("FAILED" if run.tipped else "OK")
    return 1 if run.tipped else 0


@dataclass(frozen=True)
class CheckReport:
    distance: float  # m travelled forward
    speed: float  # m/s forward, at the end
    rear_wheel_slip: float  # 0 = pure rolling, 1 = spinning in place
    upright: float  # z-component of the chassis up-axis; 1 = level
    # Share of time steps in which the car touched nothing. Rolling friction
    # makes it hop for single steps (see tests/test_materials.py).
    airborne: float
    finite: bool

    @property
    def ok(self) -> bool:
        return self.finite and self.upright > 0.9 and self.distance > 0


def run_check(model: mujoco.MjModel, seconds: float) -> CheckReport:
    data = mujoco.MjData(model)
    data.ctrl[model.actuator("car/throttle").id] = 1.0
    steps = round(seconds / model.opt.timestep)
    airborne = 0
    for _ in range(steps):
        mujoco.mj_step(model, data)
        airborne += data.ncon == 0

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
        airborne=airborne / steps,
        finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
    )


def check(model: mujoco.MjModel, seconds: float) -> int:
    r = run_check(model, seconds)
    friction = model.geom("surface/ground").friction[0]
    print(f"ground friction  {friction:.3f}")
    print(f"after {seconds:.1f} s of full throttle:")
    print(f"  distance       {r.distance:7.3f} m")
    print(f"  speed          {r.speed:7.3f} m/s")
    print(f"  rear slip      {r.rear_wheel_slip:7.3f}   (0 rolling, 1 spinning)")
    print(f"  upright        {r.upright:7.3f}   (1 level)")
    print(f"  airborne       {r.airborne:7.3f}   (share of steps touching nothing)")
    print("OK" if r.ok else "FAILED")
    return 0 if r.ok else 1


def materials() -> int:
    from surfaces_rl.calibration import verify

    print(
        f"{'material':<13} {'timeconst':>9} | {'sinkage mm':^15} | "
        f"{'C_rr':^13} | {'friction':^13} | {'2 s drive':^14}"
    )
    print(
        f"{'':<13} {'s':>9} | {'target':>7} {'sim':>7} | {'target':>6} {'sim':>6} "
        f"| {'target':>6} {'sim':>6} | {'m':>5} {'airb.':>8}"
    )
    for material in MATERIALS.values():
        v = verify(material)
        t = v.targets
        z_target = "rigid" if t.sinkage is None else f"{t.sinkage * 1e3:.2f}"
        drive = run_check(build_scene(flat(v.contact), build_car()).compile(), 2.0)
        print(
            f"{material.name:<13} {v.contact.solref[0]:>9.4f} | {z_target:>7} "
            f"{v.sinkage * 1e3:>7.2f} | {t.rolling_resistance:>6.3f} "
            f"{v.rolling_resistance:>6.3f} | {t.friction:>6.3f} {v.friction:>6.3f} "
            f"| {drive.distance:>5.2f} {drive.airborne:>8.1%}"
        )
    return 0


FEATURE_MATERIALS = (
    "asphalt_dry",
    "gravel",
    "earth_dry",
    "snow_packed",
    "ice",
    "sandy_loam",
    "dry_sand",
)


def features() -> int:
    from surfaces_rl.calibration import calibrate
    from surfaces_rl.traversability import SWEEPS, limits

    print("Largest feature the car gets past at full throttle. '-': not even the")
    print("smallest; '>=': even the largest tried. Slope: a 30 cm hill. Pothole:")
    print("30 cm across, wider than the car's track. Rough: peak-to-valley of a")
    print("2 m stretch.\n")
    print(f"{'material':<13}" + "".join(f"{s.label:>15}" for s in SWEEPS))
    print(f"{'':<13}" + "".join(f"{'(' + s.unit + ')':>15}" for s in SWEEPS))
    for name in FEATURE_MATERIALS:
        found = limits(calibrate(MATERIALS[name], ground=course))
        cells = []
        for s in SWEEPS:
            value = found[s.label]
            if value is None:
                cells.append("-")
            else:
                at_most = ">=" if value >= s.hi else ""
                cells.append(f"{at_most}{value * s.scale:.1f}")
        print(f"{name:<13}" + "".join(f"{c:>15}" for c in cells), flush=True)
    return 0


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


# ---------------------------------------------------------------- RL


def rl_command(args: argparse.Namespace) -> int:
    """train / evaluate: dispatch to `surfaces_rl.rl`, which needs the rl extra."""
    try:
        from surfaces_rl.rl.experiments import EXPERIMENTS
    except ImportError as err:
        raise SystemExit(
            f"{err}\nThe RL commands need the RL dependencies: uv sync --extra rl"
        ) from err
    if args.experiment not in EXPERIMENTS:
        raise SystemExit(f"--experiment must be one of: {', '.join(EXPERIMENTS)}")
    experiment = EXPERIMENTS[args.experiment]
    seeds = tuple(args.seeds) if args.seeds else experiment.seeds
    if args.command == "train":
        from surfaces_rl.rl.train import train

        for seed in seeds:
            train(experiment, seed, steps=args.steps)
        return 0
    return evaluate_experiment(experiment, seeds)


def evaluate_experiment(experiment: "Experiment", seeds: tuple[int, ...]) -> int:
    """Evaluate every trained run and both baselines in parallel; print a table."""
    from concurrent.futures import ProcessPoolExecutor

    from surfaces_rl.rl import evaluate as ev

    trained = [s for s in seeds if (experiment.run_dir(s) / "model.zip").exists()]
    if not trained:
        print(
            f"no trained runs in {experiment.run_dir(seeds[0]).parent}; "
            f"run: surfaces-rl train --experiment {experiment.name}"
        )
        return 1
    with ProcessPoolExecutor(max_workers=len(trained) + len(ev.BASELINES)) as pool:
        runs = [
            pool.submit(ev.evaluate_run, experiment.run_dir(s), experiment.name)
            for s in trained
        ]
        baselines = {
            label: pool.submit(ev.evaluate_baseline, label, experiment.name)
            for label in ev.BASELINES
        }
        runs = [r.result() for r in runs]
        baselines = {k: v.result() for k, v in baselines.items()}

    conditions = experiment.conditions()
    summary = ev.summarize(runs, conditions)
    reference = {k: ev.summarize([v], conditions) for k, v in baselines.items()}
    print(
        f"{experiment.name}, {experiment.title}: {len(runs)} runs (seeds "
        f"{', '.join(map(str, trained))}), {ev.EPISODES} goals per condition"
    )
    print(
        "PPO: mean over runs [95 % bootstrap CI]. Baselines: braking for "
        + " and ".join(f"{a} m/s^2" for a in ev.BASELINES.values())
    )
    print(
        f"{'condition':<21} {'set':<13} {'success':^17} {'time to goal (s)':^19} "
        f"{'overshoot':>9} | {'late':^11} | {'early':^11}"
    )
    for condition in conditions:
        m = summary[condition]
        surface, ground = condition
        label = surface if ground == "flat" else f"{surface} + {ground}"
        cells = [
            f"{label:<21} {experiment.group(*condition):<13}",
            _estimate(m["success"], "{:>4.0%}"),
            _estimate(m["time"], "{:>5.2f}"),
            f"{m['overshoot'].mean:>8.2f}m",
        ]
        for baseline in ev.BASELINES:
            b = reference[baseline][condition]
            time_ = "    -" if math.isnan(b["time"].mean) else f"{b['time'].mean:>5.2f}"
            cells.append(f"| {b['success'].mean:>4.0%} {time_}s")
        print(" ".join(cells))
    groups = sorted({experiment.group(*c) for c in conditions})
    if len(groups) > 1:
        print("mean over the conditions of each set:")
        for group in groups:
            members = [c for c in conditions if experiment.group(*c) == group]
            g = ev.summarize_group(runs, members)
            print(
                f"{'':<21} {group:<13} {_estimate(g['success'], '{:>4.0%}')} "
                f"{_estimate(g['time'], '{:>5.2f}')} {g['overshoot'].mean:>8.2f}m"
            )
    return 0


def _estimate(e: "Estimate", fmt: str) -> str:
    """'mean [low, high]' of an evaluate.Estimate, '-' if no run contributed."""
    if e.runs == 0:
        return f"{'-':^17}"
    return f"{fmt.format(e.mean)} [{fmt.format(e.low).strip()}, {fmt.format(e.high).strip()}]"


def view_policy(run: str, material: str) -> int:
    """Let a trained agent drive on `material`; a new goal after every episode."""
    import functools
    from pathlib import Path

    import mujoco.viewer

    from surfaces_rl.calibration import calibrate
    from surfaces_rl.rl.env import DriveToGoal
    from surfaces_rl.rl.evaluate import deterministic
    from surfaces_rl.rl.train import load

    path = Path(run)
    policy = deterministic(load(path.parent if path.suffix == ".zip" else path))
    env = DriveToGoal(
        {material: calibrate(MATERIALS[material])},
        ground=functools.partial(flat, appearance=APPEARANCES[material]),
    )
    obs, _ = env.reset(seed=0)
    print(f"{run} driving on {material}; the green disc is the goal. Close to quit.")
    try:
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
    except RuntimeError as err:
        if sys.platform == "darwin":
            print(
                "On macOS the viewer must run under mjpython:\n  uv run mjpython -m surfaces_rl view --policy ..."
            )
        raise SystemExit(str(err)) from err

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
    """A flat green disc of the goal radius, drawn on top of the ground."""
    mujoco.mjv_initGeom(
        scene.geoms[0],
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, 0.001, 0.0]),
        np.array([goal[0], goal[1], 0.001]),
        np.eye(3).flatten(),
        np.array([0.1, 0.8, 0.3, 0.5], np.float32),
    )
    scene.ngeom = 1


if __name__ == "__main__":
    sys.exit(main())
