"""Evaluate policies on `DriveToGoal`: the protocol behind the thesis results.

Every policy drives the same EPISODES goals in every test condition: each
surface on flat ground and each terrain feature on dry asphalt
(`Experiment.conditions`). The goals are drawn once from EVAL_SEED, so two
conditions or two policies differ in what they do, not in which goals they
got. Learned policies act deterministically (the mean of their Gaussian
action distribution).

Per run and condition the metrics are:

    success    share of episodes that ended stopped at the goal
    time       mean time to the goal, over the successful episodes (s)
    overshoot  mean distance driven past the goal (m)

Across runs, `bootstrap` gives the mean and a 95 % percentile bootstrap
confidence interval over the independent training runs (seeds), as
recommended by Agarwal et al. (NeurIPS 2021). A group of conditions (e.g.
the held-out surfaces) is summarised the same way, from each run's mean
over the group.
"""

import csv
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from surfaces_rl.rl.env import DriveToGoal, Ground, Task
from surfaces_rl.rl.experiments import (
    EXPERIMENTS,
    FLAT,
    RESULTS,
    Condition,
    Experiment,
    ground,
    surfaces,
)
from surfaces_rl.rl.scripted import BrakingController
from surfaces_rl.srf import ContactMaterial, flat

EVAL_SEED = 12345
EPISODES = 20
METRICS = ("success", "time", "overshoot")

Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Episode:
    surface: str
    goal_x: float  # m
    goal_y: float  # m
    success: bool
    failure: str  # "tipped", "fell", "lost", or "" for none
    time: float  # s until the episode ended
    distance: float  # m from the goal at the end
    overshoot: float  # m driven past the goal
    ret: float  # undiscounted return
    ground: str = FLAT  # "flat" or the terrain feature driven over

    @property
    def condition(self) -> Condition:
        return self.surface, self.ground


def goals(
    task: Task = Task(), episodes: int = EPISODES, seed: int = EVAL_SEED
) -> np.ndarray:
    """The evaluation goals, (episodes, 2), drawn like `DriveToGoal` draws them."""
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.uniform(*task.goal_distance, episodes),
            rng.uniform(*task.goal_lateral, episodes),
        ]
    )


def evaluate(
    policy: Policy,
    surfaces: Mapping[str, ContactMaterial],
    task: Task = Task(),
    episodes: int = EPISODES,
    seed: int = EVAL_SEED,
    ground: Ground = flat,
    ground_name: str = FLAT,
) -> list[Episode]:
    """Drive the evaluation goals on every surface in `surfaces`, in order."""
    env = DriveToGoal(surfaces, ground=ground, task=task)
    results = []
    for name in surfaces:
        for gx, gy in goals(task, episodes, seed):
            obs, info = env.reset(
                seed=seed, options={"surface": name, "goal": (gx, gy)}
            )
            ret, done = 0.0, False
            while not done:
                obs, reward, terminated, truncated, info = env.step(policy(obs))
                ret += reward
                done = terminated or truncated
            results.append(
                Episode(
                    surface=name,
                    goal_x=float(gx),
                    goal_y=float(gy),
                    success=bool(info["success"]),
                    failure=info["failure"] or "",
                    time=float(info["time"]),
                    distance=float(info["distance"]),
                    overshoot=float(info["overshoot"]),
                    ret=float(ret),
                    ground=ground_name,
                )
            )
    env.close()
    return results


def deterministic(model) -> Policy:
    """A Stable-Baselines3 model as a policy that returns its mean action."""
    return lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate_conditions(policy: Policy, experiment: Experiment) -> list[Episode]:
    """Drive the evaluation goals in every test condition of `experiment`."""
    episodes = evaluate(policy, surfaces(experiment.test), experiment.task)
    by_ground: dict[str, list[str]] = {}
    for surface, name in experiment.conditions():
        if name != FLAT:
            by_ground.setdefault(name, []).append(surface)
    for name, names in by_ground.items():
        episodes += evaluate(
            policy,
            surfaces(tuple(names), on=name),
            experiment.task,
            ground=ground(name),
            ground_name=name,
        )
    return episodes


def evaluate_run(run_dir: Path, experiment: str) -> list[Episode]:
    """Evaluate one trained run of `experiment` in all its test conditions.

    Writes the episodes to eval.csv next to model.zip, for the figures.
    """
    from surfaces_rl.rl.train import load

    episodes = evaluate_conditions(
        deterministic(load(run_dir)), EXPERIMENTS[experiment]
    )
    write_csv(episodes, run_dir / "eval.csv")
    return episodes


# The two `scripted.BrakingController`s compared with the agents: one assumes
# dry asphalt's deceleration, the other ice's.
BASELINES = {"braking_late": 3.5, "braking_early": 0.6}


def evaluate_baseline(
    label: str, experiment: str, root: Path = RESULTS
) -> list[Episode]:
    """Evaluate a BASELINES controller in the test conditions of `experiment`;
    writes results/rl/baselines/<label>.csv."""
    controller = BrakingController(BASELINES[label])
    episodes = evaluate_conditions(controller, EXPERIMENTS[experiment])
    (root / "baselines").mkdir(parents=True, exist_ok=True)
    write_csv(episodes, root / "baselines" / f"{label}.csv")
    return episodes


def write_csv(episodes: Sequence[Episode], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(f.name for f in fields(Episode))
        writer.writerows(astuple(e) for e in episodes)


def read_csv(path: Path) -> list[Episode]:
    with path.open(newline="") as f:
        return [
            Episode(
                surface=row["surface"],
                goal_x=float(row["goal_x"]),
                goal_y=float(row["goal_y"]),
                success=row["success"] == "True",
                failure=row["failure"],
                time=float(row["time"]),
                distance=float(row["distance"]),
                overshoot=float(row["overshoot"]),
                ret=float(row["ret"]),
                ground=row.get("ground", FLAT),
            )
            for row in csv.DictReader(f)
        ]


def metrics(episodes: Sequence[Episode]) -> dict[str, float]:
    """The METRICS of one run in one condition; time is NaN without a success."""
    if not episodes:  # e.g. a condition added after the run was evaluated
        return dict.fromkeys(METRICS, math.nan)
    times = [e.time for e in episodes if e.success]
    return {
        "success": float(np.mean([e.success for e in episodes])),
        "time": float(np.mean(times)) if times else math.nan,
        "overshoot": float(np.mean([e.overshoot for e in episodes])),
    }


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float  # 95 % bootstrap confidence interval of the mean over runs
    high: float
    runs: int  # runs that contributed (time: only runs with a success)


def bootstrap(
    per_run: Sequence[float], resamples: int = 10_000, seed: int = 0
) -> Estimate:
    """Mean over runs with a 95 % percentile bootstrap interval; NaNs are skipped."""
    values = np.array([v for v in per_run if not math.isnan(v)])
    if values.size == 0:
        return Estimate(math.nan, math.nan, math.nan, 0)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, (resamples, values.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Estimate(float(values.mean()), float(low), float(high), int(values.size))


def summarize(
    runs: Sequence[Sequence[Episode]], conditions: Sequence[Condition]
) -> dict[Condition, dict[str, Estimate]]:
    """{condition: {metric: Estimate over runs}} for every one of `conditions`."""
    out = {}
    for c in conditions:
        per_run = [metrics([e for e in run if e.condition == c]) for run in runs]
        out[c] = {m: bootstrap([r[m] for r in per_run]) for m in METRICS}
    return out


def summarize_group(
    runs: Sequence[Sequence[Episode]], conditions: Sequence[Condition]
) -> dict[str, Estimate]:
    """Each run's mean over `conditions`, summarised over runs."""
    per_run = []
    for run in runs:
        rows = [metrics([e for e in run if e.condition == c]) for c in conditions]
        per_run.append({m: _mean([r[m] for r in rows]) for m in METRICS})
    return {m: bootstrap([r[m] for r in per_run]) for m in METRICS}


def _mean(values: Sequence[float]) -> float:
    """Mean of the values that are not NaN; NaN if there are none."""
    kept = [v for v in values if not math.isnan(v)]
    return float(np.mean(kept)) if kept else math.nan
