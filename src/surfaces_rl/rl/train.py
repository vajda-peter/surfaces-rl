"""Train SAC (Stable-Baselines3) on `DriveToGoal`.

`train(experiment, seed)` trains one run and writes into its run directory:

    model.zip     the trained policy, loadable with `SAC.load`
    progress.csv  the learning curve: environment steps, wall time, and the
                  mean return, length and success rate of the last 100
                  training episodes
    run.json      what is needed to reproduce the run: experiment, seed, SAC
                  settings, task, the calibrated contact parameters, package
                  versions and the git commit of this repository

SAC (Haarnoja et al., ICML 2018) is used with the Stable-Baselines3 defaults
for continuous control (Raffin et al., JMLR 2021) and a compact MLP
(`net_arch=(64, 64)`). PyTorch is kept to one thread so independent seeds can
run cleanly in parallel across CPU cores.
"""

import csv
import functools
import json
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from surfaces_rl.rl.env import DriveToGoal
from surfaces_rl.rl.experiments import FLAT, Experiment, surfaces

PROGRESS_FIELDS = ("steps", "seconds", "episodes", "return", "length", "success")


@dataclass(frozen=True)
class SACSettings:
    n_envs: int = 1
    buffer_size: int = 200_000
    learning_starts: int = 1_000
    batch_size: int = 256
    learning_rate: float = 3e-4
    tau: float = 0.005
    gamma: float = 0.99  # horizon of about 100 steps = 5 s
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: str = "auto"
    net_arch: tuple[int, ...] = (64, 64)  # hidden layers of actor and critics


class _Progress(BaseCallback):
    """Appends a row to progress.csv periodically during training."""

    def __init__(
        self, path: Path, log: Callable[[str], None], every: int, record_every: int
    ) -> None:
        super().__init__()
        self.path, self.log = path, log
        self.every = every
        self.record_every = record_every
        self.start = time.perf_counter()
        self.episodes = 0
        self.last_recorded = 0
        self.last_logged = 0

    def _on_training_start(self) -> None:
        with self.path.open("w", newline="") as f:
            csv.writer(f).writerow(PROGRESS_FIELDS)

    def _on_step(self) -> bool:
        self.episodes += sum(1 for d in self.locals["dones"] if d)
        if self.num_timesteps - self.last_recorded >= self.record_every:
            self._record()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self.last_recorded:
            self._record()

    def _record(self) -> None:
        recent = list(self.model.ep_info_buffer)
        if not recent:
            return
        self.last_recorded = self.num_timesteps
        row = (
            self.num_timesteps,
            round(time.perf_counter() - self.start, 1),
            self.episodes,
            round(float(np.mean([e["r"] for e in recent])), 4),
            round(float(np.mean([e["l"] for e in recent])), 2),
            round(float(np.mean([e["success"] for e in recent])), 4),
        )
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow(row)
        if self.num_timesteps - self.last_logged >= self.every:
            self.last_logged = self.num_timesteps
            self.log(
                f"  {row[0]:>9,} steps  {row[1]:>6.0f} s  return {row[3]:6.2f}  "
                f"success {row[5]:4.0%}"
            )


def train(
    experiment: Experiment,
    seed: int,
    run_dir: Path | None = None,
    steps: int | None = None,
    settings: SACSettings = SACSettings(),
    log: Callable[[str], None] = print,
) -> Path:
    """Train one run of `experiment` and return its run directory."""
    run_dir = experiment.run_dir(seed) if run_dir is None else run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = experiment.steps if steps is None else steps
    torch.set_num_threads(1)

    # Soils train on flat ground only (Experiment checks it); a rigid
    # material calibrates the same on any ground.
    on = FLAT if set(experiment.train_grounds) == {FLAT} else "course"
    train_surfaces = surfaces(experiment.train, on=on)
    make_env = functools.partial(
        DriveToGoal,
        train_surfaces,
        ground=experiment.train_ground(),
        task=experiment.task,
    )
    venv = make_vec_env(
        make_env,
        n_envs=settings.n_envs,
        seed=seed,
        vec_env_cls=SubprocVecEnv if settings.n_envs > 1 else DummyVecEnv,
        monitor_kwargs={"info_keywords": ("success",)},
    )
    model = SAC(
        "MlpPolicy",
        venv,
        learning_rate=settings.learning_rate,
        buffer_size=settings.buffer_size,
        learning_starts=settings.learning_starts,
        batch_size=settings.batch_size,
        tau=settings.tau,
        gamma=settings.gamma,
        train_freq=settings.train_freq,
        gradient_steps=settings.gradient_steps,
        ent_coef=settings.ent_coef,
        policy_kwargs={"net_arch": list(settings.net_arch)},
        seed=seed,
        device="cpu",
    )
    log(
        f"{experiment.name} seed {seed}: {steps:,} steps on {', '.join(experiment.train)}"
    )
    start = time.perf_counter()
    progress = _Progress(
        run_dir / "progress.csv",
        log,
        every=max(steps // 10, 1),
        record_every=max(min(2_000, steps // 10), 1),
    )
    model.learn(total_timesteps=steps, callback=progress)
    seconds = time.perf_counter() - start
    venv.close()

    model.save(run_dir / "model.zip")
    record = {
        "experiment": asdict(experiment),
        "seed": seed,
        "steps": steps,
        "seconds": round(seconds, 1),
        "sac": asdict(settings),
        "contacts": {name: asdict(c) for name, c in train_surfaces.items()},
        "versions": _versions(),
        "git": _git_commit(),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    log(f"  done in {seconds / 60:.1f} min -> {run_dir}")
    return run_dir


def load(run_dir: Path) -> SAC:
    """The trained model of a run, for acting on the CPU in one thread."""
    torch.set_num_threads(1)
    return SAC.load(run_dir / "model.zip", device="cpu")


def _versions() -> dict[str, str]:
    packages = ("mujoco", "numpy", "gymnasium", "stable-baselines3", "torch")
    return {"python": platform.python_version()} | {p: version(p) for p in packages}


def _git_commit() -> str | None:
    """The commit of this repository, with "-dirty" if files were modified."""
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ("-dirty" if dirty else "")
