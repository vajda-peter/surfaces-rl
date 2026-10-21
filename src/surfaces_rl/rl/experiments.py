"""The experiments of the RL evaluation: what is trained on what, and tested where.

E1, `e1_asphalt`: train on dry asphalt only and test on every surface. This
    measures how sensitive a policy is to the surface it was trained on.
E2, `e2_mixture`: train on a mixture of nine surfaces and test on all 14.
    Five surfaces are held out, following Packer et al. (2018):
    - interpolation: each property (friction, rolling resistance) lies inside
      the range the mixture covers: wet asphalt, clay, sandy loam;
    - extrapolation: a property lies outside it: ice (lower friction than
      any training surface) and wet loam (higher friction and rolling
      resistance).
E2-all, `e2_all`: train on all 14 surfaces. The reference for E2: how well
    the held-out surfaces could be handled had they been trained on.

Every experiment trains SEEDS independent runs and evaluates each of them
on the same goals (`evaluate.EVAL_SEED`). Results go to
results/rl/<experiment>/seed<k>/.
"""

from dataclasses import dataclass
from pathlib import Path

from surfaces_rl.calibration import calibrate
from surfaces_rl.rl.env import Task
from surfaces_rl.srf import MATERIALS, ContactMaterial

RESULTS = Path(__file__).resolve().parents[3] / "results" / "rl"
SEEDS = (0, 1, 2, 3, 4)
ALL = tuple(MATERIALS)

INTERPOLATION = ("asphalt_wet", "clay", "sandy_loam")
EXTRAPOLATION = ("ice", "loam_wet")
MIXTURE = tuple(n for n in ALL if n not in INTERPOLATION + EXTRAPOLATION)


@dataclass(frozen=True)
class Experiment:
    name: str
    title: str
    train: tuple[str, ...]  # material names, drawn uniformly per episode
    test: tuple[str, ...] = ALL
    # Named groups of held-out test surfaces, e.g. interpolation/extrapolation.
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    steps: int = 1_000_000  # environment steps per run
    seeds: tuple[int, ...] = SEEDS
    task: Task = Task()

    def group(self, name: str) -> str:
        """Which set surface `name` is in: "train", a held-out group, or "test"."""
        if name in self.train:
            return "train"
        return next((g for g, members in self.groups if name in members), "test")

    def run_dir(self, seed: int, root: Path = RESULTS) -> Path:
        return root / self.name / f"seed{seed}"


def surfaces(names: tuple[str, ...]) -> dict[str, ContactMaterial]:
    """Library materials calibrated for the car on flat ground."""
    return {name: calibrate(MATERIALS[name]) for name in names}


EXPERIMENTS: dict[str, Experiment] = {
    e.name: e
    for e in (
        Experiment("e1_asphalt", "trained on dry asphalt", train=("asphalt_dry",)),
        Experiment(
            "e2_mixture",
            "trained on a mixture of 9 surfaces",
            train=MIXTURE,
            groups=(("interpolation", INTERPOLATION), ("extrapolation", EXTRAPOLATION)),
        ),
        Experiment("e2_all", "trained on all 14 surfaces", train=ALL),
    )
}
