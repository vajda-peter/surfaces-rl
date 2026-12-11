"""The RL task: Gymnasium API, surfaces swapped per episode, what the agent sees."""

import functools
import warnings

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium", reason="RL deps: uv sync --extra rl")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from surfaces_rl.calibration import calibrate  # noqa: E402
from surfaces_rl.rl.env import DriveToGoal, Task, observation_labels  # noqa: E402
from surfaces_rl.rl.scripted import BrakingController  # noqa: E402
from surfaces_rl.srf import MATERIALS, Patch, Step, course, flat  # noqa: E402

NAMES = ("asphalt_dry", "ice", "dry_sand")


@pytest.fixture(scope="module")
def surfaces():
    return {name: calibrate(MATERIALS[name]) for name in NAMES}


@pytest.fixture(scope="module")
def env(surfaces):
    return DriveToGoal(surfaces)


def drive(env: DriveToGoal, surface: str, policy, goal=(3.0, 0.0)) -> dict:
    obs, info = env.reset(seed=0, options={"surface": surface, "goal": goal})
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
    return info


def test_follows_the_gymnasium_api(env):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # unbounded Box observations
        check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (len(observation_labels()),)


def test_swapping_the_surface_equals_compiling_it(surfaces):
    """Writing a material into the compiled model gives the same simulation
    as compiling the scene with that material."""
    swapped = DriveToGoal(surfaces)  # compiled with asphalt_dry, sorted first
    assert swapped.names[0] == "asphalt_dry"
    actions = np.random.default_rng(0).uniform(-1, 1, (40, 2))
    for name in ("ice", "dry_sand"):
        compiled = DriveToGoal({name: surfaces[name]})
        for e in (swapped, compiled):
            e.reset(seed=0, options={"surface": name, "goal": (3.0, 0.5)})
            for a in actions:
                e.step(a)
        np.testing.assert_allclose(swapped.data.qpos, compiled.data.qpos, atol=1e-12)


def test_the_observation_hides_the_surface(env):
    """At the start the agent cannot tell asphalt, ice and sand apart."""
    first = [
        env.reset(options={"surface": name, "goal": (3.0, 0.5)})[0] for name in NAMES
    ]
    for obs in first[1:]:
        np.testing.assert_allclose(obs, first[0], atol=1e-3)


def test_reset_draws_surface_and_goal_from_the_seed(env):
    _, first = env.reset(seed=1)
    goal = env.goal.copy()
    _, again = env.reset(seed=1)
    assert again["surface"] == first["surface"]
    np.testing.assert_array_equal(env.goal, goal)
    task = env.task
    seen = set()
    for s in range(30):
        _, info = env.reset(seed=s)
        seen.add(info["surface"])
        assert task.goal_distance[0] <= env.goal[0] <= task.goal_distance[1]
        assert task.goal_lateral[0] <= env.goal[1] <= task.goal_lateral[1]
    assert seen == set(NAMES)


def test_the_surface_changes_where_to_brake(env):
    """Braking as late as dry asphalt allows overshoots the goal on ice; a
    controller that expects ice stops at the goal on both surfaces."""
    late, early = BrakingController(3.5), BrakingController(0.6)
    assert drive(env, "asphalt_dry", late)["overshoot"] < 0.05
    on_ice = drive(env, "ice", late)
    assert on_ice["overshoot"] > 0.3
    careful = drive(env, "ice", early)
    assert careful["success"] and careful["overshoot"] < 0.05
    assert careful["time"] < on_ice["time"]


def test_driving_away_fails(env):
    info = drive(env, "asphalt_dry", lambda obs: np.array([-1.0, 0.0]))
    assert info["failure"] == "lost" and not info["success"]


def test_standing_still_runs_into_the_time_limit(surfaces):
    task = Task(time_limit=1.0)
    env = DriveToGoal(surfaces, task=task)
    env.reset(seed=0)
    steps, truncated, terminated = 0, False, False
    while not (truncated or terminated):
        _, _, terminated, truncated, info = env.step(np.zeros(2))
        steps += 1
    assert truncated and not terminated
    assert steps == round(task.time_limit / task.control_period)


def test_several_grounds_are_drawn_per_episode():
    asphalt = calibrate(MATERIALS["asphalt_dry"], ground=course)
    grounds = {"flat": flat, "step": functools.partial(course, features=[Step(0.02)])}
    env = DriveToGoal({"asphalt_dry": asphalt}, ground=grounds)
    seen = {env.reset(seed=s)[1]["ground"] for s in range(20)}
    assert seen == {"flat", "step"}
    env.reset(options={"ground": "step"})
    assert env.model.geom("surface/step0") is not None
    env.reset(options={"ground": "flat"})
    assert env.model.geom("surface/ground") is not None


def test_courses_carry_the_material_but_not_the_floor():
    ice = calibrate(MATERIALS["ice"], ground=course)
    env = DriveToGoal(
        {"ice": ice}, ground=functools.partial(course, features=[Step(0.02)])
    )
    env.reset(seed=0)
    floor = env.model.geom("surface/floor").id
    assert floor not in env.ground_geoms
    assert env.model.geom_friction[floor][0] == 1.0
    assert all(
        env.model.geom_friction[g][0] == ice.friction[0] for g in env.ground_geoms
    )


def test_a_feature_keeps_its_own_material_on_every_reset(surfaces):
    ice = calibrate(MATERIALS["ice"], ground=course)
    sand = calibrate(MATERIALS["dry_sand"], ground=course)
    asphalt = calibrate(MATERIALS["asphalt_dry"], ground=course)
    env = DriveToGoal(
        {"asphalt_dry": asphalt, "dry_sand": sand},
        ground=functools.partial(course, features=[Patch(1.0, material=ice)]),
    )
    patch = env.model.geom("surface/patch0").id
    track = env.model.geom("surface/flat0").id
    assert patch not in env.ground_geoms
    for surface in ("asphalt_dry", "dry_sand", "asphalt_dry"):
        env.reset(options={"surface": surface})
        assert env.model.geom_friction[patch][0] == ice.friction[0]
        assert env.model.geom_friction[track][0] == env.surfaces[surface].friction[0]
