"""Drive to a goal and stop there: the task of the RL evaluation.

The agent is the RC car of `vehicles.car`. Every episode it starts at rest at
the origin, facing +x, and has to come to a stop within `Task.goal_radius` of
a goal a few metres ahead before `Task.time_limit` runs out. The surface
changes between episodes: `DriveToGoal` takes a set of calibrated surfaces
and draws one per episode, but never tells the agent which. The agent has to
infer what it drives on from how the car responds. The observation holds
where the goal is and what the car's own sensors measure, nothing about the
ground (see `observation_labels`).

Why stopping at a goal: it is the simplest task in which the surface changes
what the agent should do, not only how fast it gets there. Driving to a goal
without stopping would be solved by full throttle on every surface. Stopping
makes the agent decide when to brake, and that depends on the ground: from
1.3 m/s the car brakes to a stop in 0.24 m on dry asphalt, 0.77 m on packed
snow and about 1.3 m on ice, while on dry sand it never gets faster than
0.36 m/s and stops within 3 cm.

The ground can be flat or a course with terrain features, and several
grounds can be drawn from too, e.g. a step, a slope and flat ground.

Episodes do not recompile the scene. Each ground is compiled once, and the
drawn surface's contact parameters are written into the compiled model's
ground geoms, which gives the same simulation as compiling the scene with
that material (tests/test_rl_env.py checks it). The car starts settled into
the ground: the first time a surface is used on a ground, the car rests on
it for SETTLE seconds and the state is cached.

Reward per control step:

    progress     distance to the goal before the step - after it (m)
    time         -Task.time_penalty
    success      +Task.success_bonus once the car has stopped at the goal
    failure      -Task.failure_penalty if the car tips over, falls off the
                 track or ends up further from the goal than it started + 1 m

The progress terms of an episode add up to how much closer the car got. This
is reward shaping with the distance to the goal as the potential (Ng et al.,
ICML 1999), undiscounted: it tells the agent after every step whether it got
closer, so it does not have to stumble on the success bonus by chance.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Self

import gymnasium as gym
import mujoco
import numpy as np

from surfaces_rl.scene import build_scene, quat_upright, quat_yaw
from surfaces_rl.srf import ContactMaterial, Ground, flat
from surfaces_rl.vehicles import WHEELS, CarParams, build_car

SETTLE = 0.5  # s at rest on a new surface before the first episode on it
LOST = 1.0  # m further from the goal than at the start ends the episode
FELL = -0.1  # m; a chassis below this height has fallen off the track
UPRIGHT = 0.5  # z of the chassis up-axis below which the car has tipped over

# Typical magnitudes that scale the observation to roughly [-1, 1].
DISTANCE_SCALE = 4.0  # m, the furthest goals
SPEED_SCALE = 1.5  # m/s, about the car's top speed
YAW_RATE_SCALE = 4.0  # rad/s
ACCELERATION_SCALE = 5.0  # m/s^2, about full throttle on asphalt

# Indices into the observation vector (matching `observation_labels()`).
OBS_GOAL_X = 0
OBS_GOAL_Y = 1
OBS_FORWARD_SPEED = 2


@dataclass(frozen=True)
class Task:
    """Episode layout, success criterion and reward weights."""

    control_period: float = 0.05  # s, the agent acts at 20 Hz
    time_limit: float = 15.0  # s; on dry sand the car crawls at 0.36 m/s
    goal_distance: tuple[float, float] = (2.0, 4.0)  # m ahead (+x), uniform
    goal_lateral: tuple[float, float] = (-0.5, 0.5)  # m to the left (+y), uniform
    goal_radius: float = 0.15  # m
    stop_speed: float = 0.05  # m/s; slower than this counts as stopped
    time_penalty: float = 0.01  # per control step
    success_bonus: float = 10.0
    failure_penalty: float = 10.0


def observation_labels() -> tuple[str, ...]:
    """Names of the observation entries, in order (for the thesis and plots)."""
    return (
        "goal x (car frame)",
        "goal y (car frame)",
        "forward speed",
        "lateral speed",
        "yaw rate",
        *(f"{w} wheel speed" for w in WHEELS),
        "steering angle",
        "previous throttle",
        "previous steering command",
        "forward acceleration over the last control step",
        "gravity x (car frame)",
        "gravity y (car frame)",
    )


def _other(material: ContactMaterial) -> ContactMaterial:
    """`material` with every friction coefficient changed."""
    return replace(material, friction=tuple(2 * f + 0.1 for f in material.friction))


@dataclass(frozen=True)
class _Scene:
    """One ground compiled with the car on it, and the ids the env reads."""

    model: mujoco.MjModel
    data: mujoco.MjData
    ground_geoms: list[int]
    throttle: int
    steer: int
    steer_qpos: int
    wheel_qvel: list[int]

    @classmethod
    def build(cls, ground: Ground, material: ContactMaterial, car: CarParams) -> Self:
        model = build_scene(ground(material), build_car(car)).compile()
        # The geoms that carry the material the builder is given. Compiling
        # the ground again with another material finds them: they change, and
        # geoms with a material of their own (an ice patch on a course, the
        # floor plane that only catches falls) do not.
        probe = build_scene(ground(_other(material)), build_car(car)).compile()
        geoms = [
            g
            for g in range(model.ngeom)
            if model.geom(g).name.startswith("surface/")
            and not np.array_equal(model.geom_friction[g], probe.geom_friction[g])
        ]
        return cls(
            model=model,
            data=mujoco.MjData(model),
            ground_geoms=geoms,
            throttle=model.actuator("car/throttle").id,
            steer=model.actuator("car/steer").id,
            steer_qpos=int(model.jnt_qposadr[model.joint("car/steer_left").id]),
            wheel_qvel=[
                int(model.jnt_dofadr[model.joint(f"car/{w}_spin").id]) for w in WHEELS
            ],
        )


class DriveToGoal(gym.Env):
    """Stop the car at a goal on a surface drawn from `surfaces` every episode.

    surfaces: name -> calibrated contact material. One is drawn uniformly per
        episode; `reset(options={"surface": name})` picks one instead.
    ground: builds the ground from a contact material; `flat` by default, or
        e.g. `functools.partial(course, features=[Step(0.02)])`. Soft soils
        must be calibrated on the same kind of ground (see `calibration`).
        The drawn surface replaces the material the builder was given; a
        feature with a material of its own, e.g. `Patch(1.0, material=ice)`,
        keeps it in every episode. A mapping name -> builder makes every episode draw a ground too;
        `reset(options={"ground": name})` picks one instead.
    task: episode layout, success criterion and reward.

    `reset(options={"goal": (x, y)})` places the goal instead of drawing it.
    `info` reports the surface and ground, whether the car succeeded or
    failed, the distance to the goal and how far it drove past it
    ("overshoot").
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        surfaces: Mapping[str, ContactMaterial],
        ground: Ground | Mapping[str, Ground] = flat,
        task: Task = Task(),
        car: CarParams = CarParams(),
        render_mode: str | None = None,
    ) -> None:
        if not surfaces:
            raise ValueError("need at least one surface")
        self.surfaces = dict(surfaces)
        self.names = sorted(self.surfaces)
        self.task, self.car = task, car
        self.render_mode = render_mode

        grounds = dict(ground) if isinstance(ground, Mapping) else {"default": ground}
        if not grounds:
            raise ValueError("need at least one ground")
        self.grounds = list(grounds)
        first = self.surfaces[self.names[0]]
        self._scenes = {
            name: _Scene.build(build, first, car) for name, build in grounds.items()
        }
        self._use(self.grounds[0])
        self._substeps = round(task.control_period / self.model.opt.timestep)
        if self._substeps < 1:
            raise ValueError("control period is shorter than the time step")
        self._settled: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._renderers: dict[str, mujoco.Renderer] = {}

        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (len(observation_labels()),), np.float32
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.surface = self.names[0]
        self.goal = np.zeros(2)
        self._previous_action = np.zeros(2)
        self._previous_speed = 0.0
        self._start_distance = 0.0
        self._distance = 0.0
        self._furthest = 0.0
        self._start_time = 0.0

    # ------------------------------------------------------------ gym API

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        self.surface = (
            options.get("surface")
            or self.names[int(self.np_random.integers(len(self.names)))]
        )
        ground = options.get("ground")
        if ground is None and len(self.grounds) > 1:
            ground = self.grounds[int(self.np_random.integers(len(self.grounds)))]
        self._use(ground or self.grounds[0])
        if "goal" in options:
            self.goal = np.asarray(options["goal"], dtype=float)
        else:
            self.goal = np.array(
                [
                    self.np_random.uniform(*self.task.goal_distance),
                    self.np_random.uniform(*self.task.goal_lateral),
                ]
            )

        self._apply(self.surfaces[self.surface])
        qpos, qvel = self._settled_state()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, self.data)

        self._start_time = self.data.time
        self._previous_action = np.zeros(2)
        self._previous_speed = self._forward_speed()
        self._start_distance = self._distance = self._goal_distance()
        self._furthest = 0.0
        return self._observe(), self._info(success=False, failure=None)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.data.ctrl[self._scene.throttle] = action[0]
        self.data.ctrl[self._scene.steer] = action[1] * self.car.max_steer
        self._previous_speed = self._forward_speed()
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)
        self._previous_action = action

        distance = self._goal_distance()
        reward = self._distance - distance - self.task.time_penalty
        self._distance = distance
        self._furthest = max(self._furthest, self._progress())

        speed = float(np.linalg.norm(self.data.sensor("car/vel").data[:2]))
        success = distance < self.task.goal_radius and speed < self.task.stop_speed
        failure = self._failure()
        if success:
            reward += self.task.success_bonus
        elif failure is not None:
            reward -= self.task.failure_penalty
        terminated = success or failure is not None
        truncated = (
            not terminated
            and self.data.time - self._start_time
            >= self.task.time_limit - 0.5 * self.task.control_period
        )
        return (
            self._observe(),
            float(reward),
            terminated,
            truncated,
            self._info(success, failure),
        )

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self.ground not in self._renderers:
            self._renderers[self.ground] = mujoco.Renderer(self.model, 360, 480)
        renderer = self._renderers[self.ground]
        renderer.update_scene(self.data, camera="car/chase")
        return renderer.render()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    # ------------------------------------------------------------ helpers

    def _use(self, ground: str) -> None:
        """Make `ground`'s compiled scene the one the env steps."""
        self.ground, self._scene = ground, self._scenes[ground]
        self.model, self.data = self._scene.model, self._scene.data
        self.ground_geoms = self._scene.ground_geoms

    def _apply(self, contact: ContactMaterial) -> None:
        """Write a contact material into the ground geoms of the compiled model.

        Geoms with a material of their own keep it (see `_Scene.build`).
        """
        for g in self.ground_geoms:
            self.model.geom_friction[g] = contact.friction
            self.model.geom_solref[g] = contact.solref
            self.model.geom_solimp[g] = contact.solimp
            self.model.geom_condim[g] = contact.condim

    def _settled_state(self) -> tuple[np.ndarray, np.ndarray]:
        """The car at rest on the current ground and surface (cached)."""
        key = (self.ground, self.surface)
        if key not in self._settled:
            mujoco.mj_resetData(self.model, self.data)
            mujoco.mj_step(
                self.model, self.data, nstep=round(SETTLE / self.model.opt.timestep)
            )
            self._settled[key] = (self.data.qpos.copy(), self.data.qvel.copy())
        return self._settled[key]

    def _forward_speed(self) -> float:
        return float(self.data.sensor("car/vel").data[0])

    def _yaw(self) -> float:
        return quat_yaw(self.data.sensor("car/quat").data)

    def _goal_distance(self) -> float:
        return float(np.linalg.norm(self.goal - self.data.sensor("car/pos").data[:2]))

    def _progress(self) -> float:
        """How far the car has driven towards the goal, along the start-goal line."""
        direction = self.goal / np.linalg.norm(self.goal)
        return float(self.data.sensor("car/pos").data[:2] @ direction)

    def _failure(self) -> str | None:
        if quat_upright(self.data.sensor("car/quat").data) < UPRIGHT:
            return "tipped"
        if self.data.sensor("car/pos").data[2] < FELL:
            return "fell"
        if self._distance > self._start_distance + LOST:
            return "lost"
        return None

    def _observe(self) -> np.ndarray:
        """Build the 15-element observation vector matching `observation_labels()`."""
        d = self.data
        position = d.sensor("car/pos").data
        yaw = self._yaw()
        cos, sin = math.cos(yaw), math.sin(yaw)
        dx, dy = self.goal - position[:2]
        goal_local = np.array([cos * dx + sin * dy, -sin * dx + cos * dy])
        velocity = d.sensor("car/vel").data
        # World gravity direction (0, 0, -1) expressed in the car's frame.
        gravity = np.zeros(3)
        mujoco.mju_rotVecQuat(
            gravity,
            np.array([0.0, 0.0, -1.0]),
            self._inverse_quat(d.sensor("car/quat").data),
        )
        wheel_speeds = d.qvel[self._scene.wheel_qvel] * self.car.wheel_radius
        acceleration = (velocity[0] - self._previous_speed) / self.task.control_period
        obs = np.concatenate(
            [
                goal_local / DISTANCE_SCALE,  # 0..1: goal x, y (car frame)
                velocity[:2] / SPEED_SCALE,  # 2..3: forward, lateral speed
                [d.sensor("car/gyro").data[2] / YAW_RATE_SCALE],  # 4: yaw rate
                wheel_speeds / SPEED_SCALE,  # 5..8: 4 wheel linear speeds
                [d.qpos[self._scene.steer_qpos] / self.car.max_steer],  # 9: steer angle
                self._previous_action,  # 10..11: previous throttle, steer cmd
                [acceleration / ACCELERATION_SCALE],  # 12: forward acceleration
                gravity[:2],  # 13..14: gravity x, y (car frame)
            ]
        )
        return obs.astype(np.float32)

    @staticmethod
    def _inverse_quat(quat: np.ndarray) -> np.ndarray:
        inverse = np.zeros(4)
        mujoco.mju_negQuat(inverse, quat)
        return inverse

    def _info(self, success: bool, failure: str | None) -> dict[str, Any]:
        return {
            "surface": self.surface,
            "ground": self.ground,
            "success": success,
            "failure": failure,
            "time": self.data.time - self._start_time,
            "distance": self._distance,
            "start_distance": self._start_distance,
            "overshoot": max(0.0, self._furthest - float(np.linalg.norm(self.goal))),
        }
