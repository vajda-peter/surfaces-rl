"""A hand-written controller for `DriveToGoal`, the baseline for the agents.

`BrakingController` steers at the goal, drives at full throttle and brakes
fully once the stopping distance reaches the goal. The stopping distance
v^2 / (2 a) needs a deceleration `a`, and that is a property of the surface,
which the controller does not know. It has to be assumed:

- `BrakingController(3.5)` brakes as late as dry asphalt allows. It is fast
  on grippy ground and overshoots on ice, then backs up to the goal.
- `BrakingController(0.6)` expects ice. It stops at the goal everywhere,
  but slower than necessary on grippy ground.

This is the trade-off a learned policy faces too, without being told the
deceleration. The controller reads the same observation as the agent.
"""

from dataclasses import dataclass

import numpy as np

from surfaces_rl.rl.env import (
    DISTANCE_SCALE,
    OBS_FORWARD_SPEED,
    OBS_GOAL_X,
    OBS_GOAL_Y,
    SPEED_SCALE,
)

STEER_GAIN = 2.0  # steering command per rad of bearing to the goal
MARGIN = 0.05  # m; brake this much before the computed stopping point
REVERSE_THROTTLE = 0.3  # back up slowly after overshooting
STOP_SPEED = 0.05  # m/s; below this release the brake


@dataclass(frozen=True)
class BrakingController:
    deceleration: float  # m/s^2 the controller assumes the car brakes with

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        gx = obs[OBS_GOAL_X] * DISTANCE_SCALE
        gy = obs[OBS_GOAL_Y] * DISTANCE_SCALE
        speed = obs[OBS_FORWARD_SPEED] * SPEED_SCALE
        steer = float(np.clip(STEER_GAIN * np.arctan2(gy, max(gx, 1e-3)), -1, 1))
        if gx < 0:  # past the goal: reverse, steering the other way
            return np.array([-REVERSE_THROTTLE, -steer])
        if np.hypot(gx, gy) > speed**2 / (2 * self.deceleration) + MARGIN:
            return np.array([1.0, steer])
        return np.array([-1.0 if speed > STOP_SPEED else 0.0, steer])
