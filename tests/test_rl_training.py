"""Experiments, PPO training and the evaluation protocol of the RL evaluation."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("stable_baselines3", reason="RL deps: uv sync --extra rl")

from surfaces_rl.calibration import wheel_contact  # noqa: E402
from surfaces_rl.rl import evaluate as ev  # noqa: E402
from surfaces_rl.rl.env import Task  # noqa: E402
from surfaces_rl.rl.experiments import (  # noqa: E402
    ALL,
    EXPERIMENTS,
    EXTRAPOLATION,
    FEATURES,
    INTERPOLATION,
    MIXTURE,
    Experiment,
    surfaces,
)
from surfaces_rl.rl.train import PPOSettings, load, train  # noqa: E402
from surfaces_rl.srf import MATERIALS  # noqa: E402


def properties(name: str) -> tuple[float, float]:
    t = MATERIALS[name].targets(wheel_contact())
    return t.friction, t.rolling_resistance


def test_held_out_surfaces_interpolate_or_extrapolate():
    """E2 holds surfaces out as Packer et al. (2018) define it: inside the
    range of every property the mixture covers, or outside one of them."""
    assert set(MIXTURE).isdisjoint(INTERPOLATION + EXTRAPOLATION)
    assert set(MIXTURE + INTERPOLATION + EXTRAPOLATION) == set(ALL)
    trained = np.array([properties(n) for n in MIXTURE])
    low, high = trained.min(axis=0), trained.max(axis=0)
    for name in INTERPOLATION:
        assert np.all((low <= properties(name)) & (properties(name) <= high)), name
    for name in EXTRAPOLATION:
        p = np.array(properties(name))
        assert np.any((p < low) | (p > high)), name


def test_every_experiment_tests_on_the_whole_library():
    """Every surface on flat ground and every feature on dry asphalt."""
    expected = [(s, "flat") for s in ALL] + [("asphalt_dry", f) for f in FEATURES]
    for e in EXPERIMENTS.values():
        assert e.conditions() == expected
        assert e.group(e.train[0]) == "train"
    e1, e2 = EXPERIMENTS["e1_asphalt"], EXPERIMENTS["e2_mixture"]
    assert e2.group("ice") == "extrapolation" and e2.group("clay") == "interpolation"
    assert e1.group("asphalt_dry", "gap") == "features"
    with_features = Experiment("x", "x", train=("asphalt_dry",), train_grounds=("gap",))
    assert with_features.group("asphalt_dry", "gap") == "train"


def test_soils_are_not_trained_on_feature_courses():
    """A soil's softness is calibrated for one geometry, plane or box track."""
    with pytest.raises(ValueError, match="flat ground only"):
        Experiment("x", "x", train=("dry_sand",), train_grounds=("flat", "step"))


def test_bootstrap_interval():
    assert ev.bootstrap([0.5, 0.5, 0.5]) == ev.Estimate(0.5, 0.5, 0.5, 3)
    e = ev.bootstrap([0.0, 1.0, math.nan, 1.0, 0.0])
    assert e.runs == 4 and e.mean == 0.5 and 0.0 <= e.low < 0.5 < e.high <= 1.0
    assert ev.bootstrap([math.nan]).runs == 0


def episode(
    surface: str, success: bool, time: float, overshoot: float = 0.0, ground="flat"
):
    return ev.Episode(surface, 3.0, 0.0, success, "", time, 0.1, overshoot, 1.0, ground)


def test_time_to_goal_counts_only_successes():
    run = [episode("ice", True, 4.0), episode("ice", False, 15.0, 0.5)]
    m = ev.metrics(run)
    assert m == {"success": 0.5, "time": 4.0, "overshoot": 0.25}
    assert math.isnan(ev.metrics([episode("ice", False, 15.0)])["time"])


def test_summaries_over_runs_and_groups():
    ice, sand, gap = ("ice", "flat"), ("dry_sand", "flat"), ("asphalt_dry", "gap")
    runs = [
        [episode("ice", True, 4.0), episode("dry_sand", False, 15.0)],
        [episode("ice", False, 15.0), episode("dry_sand", False, 15.0)],
    ]
    runs[0].append(episode("asphalt_dry", True, 3.0, ground="gap"))
    runs[1].append(episode("asphalt_dry", True, 3.5, ground="gap"))
    summary = ev.summarize(runs, [ice, sand, gap])
    assert summary[ice]["success"].mean == 0.5
    assert summary[sand]["time"].runs == 0  # no run ever succeeded
    assert summary[gap]["time"].mean == 3.25
    group = ev.summarize_group(runs, [ice, sand])
    assert group["success"].mean == 0.25 and group["time"].mean == 4.0


def test_episodes_survive_the_csv(tmp_path):
    run = [
        episode("ice", True, 4.0, 0.2),
        episode("asphalt_dry", False, 15.0, ground="gap"),
    ]
    ev.write_csv(run, tmp_path / "eval.csv")
    assert ev.read_csv(tmp_path / "eval.csv") == run
    # Files from before terrain features were evaluated have no ground column.
    lines = (tmp_path / "eval.csv").read_text().splitlines()
    old = [",".join(line.split(",")[:-1]) for line in lines[:2]]
    (tmp_path / "old.csv").write_text("\n".join(old) + "\n")
    assert ev.read_csv(tmp_path / "old.csv") == run[:1]


def test_every_policy_gets_the_same_goals():
    task = Task()
    goals = ev.goals(task)
    np.testing.assert_array_equal(goals, ev.goals(task))
    assert goals.shape == (ev.EPISODES, 2)
    assert np.all(
        (task.goal_distance[0] <= goals[:, 0]) & (goals[:, 0] <= task.goal_distance[1])
    )


def test_training_writes_a_loadable_run(tmp_path):
    """A few hundred steps: the pipeline, not the learning."""
    settings = PPOSettings(n_envs=1, n_steps=128, batch_size=64, n_epochs=1)
    run_dir = train(
        EXPERIMENTS["e1_asphalt"],
        seed=0,
        run_dir=tmp_path,
        steps=256,
        settings=settings,
        log=lambda _: None,
    )
    record = json.loads((run_dir / "run.json").read_text())
    assert record["seed"] == 0 and record["ppo"]["n_steps"] == 128
    assert list(record["contacts"]) == ["asphalt_dry"]
    assert (run_dir / "progress.csv").read_text().startswith("steps,")
    policy = ev.deterministic(load(run_dir))
    episodes = ev.evaluate(policy, surfaces(("ice",)), Task(time_limit=0.5), episodes=2)
    assert [e.surface for e in episodes] == ["ice", "ice"]


def test_a_seed_reproduces_its_run(tmp_path):
    """Same seed, same weights, also with environments in worker processes:
    a run can be repeated exactly on the same machine and versions."""
    import torch

    settings = PPOSettings(n_envs=2, n_steps=64, batch_size=64, n_epochs=2)
    a, b = (
        load(
            train(
                EXPERIMENTS["e2_mixture"],
                seed=3,
                run_dir=tmp_path / name,
                steps=256,
                settings=settings,
                log=lambda _: None,
            )
        ).policy.state_dict()
        for name in ("a", "b")
    )
    assert all(torch.equal(a[k], b[k]) for k in a)
