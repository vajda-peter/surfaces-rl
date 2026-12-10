"""The experiments of the RL evaluation: what is trained on what, and tested where.

E1, `e1_asphalt`: train on flat dry asphalt only. This measures how
    sensitive a policy is to the surface it was trained on.
E2, `e2_mixture`: train on a mixture of nine surfaces. Five surfaces are
    held out, following Packer et al. (2018):
    - interpolation: each property (friction, rolling resistance) lies inside
      the range the mixture covers: wet asphalt, clay, sandy loam;
    - extrapolation: a property lies outside it: ice (lower friction than
      any training surface) and wet loam (higher friction and rolling
      resistance).
E2-all, `e2_all`: train on all 14 surfaces. The reference for E2: how well
    the held-out surfaces could be handled had they been trained on.

Every experiment trains on flat ground and is tested on the same
conditions: each of the 14 surfaces on flat ground, and each terrain
feature of the library on dry asphalt, which no agent saw in training.
Every experiment trains SEEDS independent runs and evaluates each of them
on the same goals (`evaluate.EVAL_SEED`). Results go to
results/rl/<experiment>/seed<k>/.

`Experiment.train_grounds` can add terrain features to training, e.g.
`train_grounds=(FLAT, *FEATURES)`. None of the experiments does: the
agents trained on flat ground already cross every feature (see FEATURES).
"""

import functools
from dataclasses import dataclass
from pathlib import Path

from surfaces_rl.calibration import calibrate
from surfaces_rl.rl.env import Ground, Task
from surfaces_rl.srf import (
    MATERIALS,
    ContactMaterial,
    Feature,
    Gap,
    Pothole,
    Rough,
    Slope,
    Step,
    course,
    flat,
)

RESULTS = Path(__file__).resolve().parents[3] / "results" / "rl"
SEEDS = (0, 1, 2, 3, 4)
ALL = tuple(MATERIALS)

INTERPOLATION = ("asphalt_wet", "clay", "sandy_loam")
EXTRAPOLATION = ("ice", "loam_wet")
MIXTURE = tuple(n for n in ALL if n not in INTERPOLATION + EXTRAPOLATION)

# Terrain features between the start and the goal, 0.5 m ahead of the car,
# on FEATURE_SURFACE. Each one stops the car if it creeps up to it: from a
# standing start 0.3 m away, rough ground needs a quarter throttle, the
# slope just under half (0.45), the step and the pothole 0.55 and the gap
# 0.6. At full throttle the car gets past every one. Agents that learned to
# accelerate fully on flat ground cross them all, so no experiment trains on
# them. With the feature 1.0 m ahead instead (checked 12 Nov 2026 with the
# five E2 runs), the step, rough ground, the pothole and the gap are still
# passed in 99-100 % of the episodes, but on the slope two runs stop short
# of goals just behind the hill (12 and 16 of 20 episodes).
FEATURES: dict[str, Feature] = {
    "step": Step(0.025),
    "slope": Slope(angle=0.21, height=0.08, top=0.3),
    "rough": Rough(0.04, run=1.0),
    "pothole": Pothole(0.02, diameter=0.3),
    "gap": Gap(0.08),
}
FEATURE_SURFACE = "asphalt_dry"
FLAT = "flat"

# (surface, ground): one test condition, e.g. ("ice", "flat"), ("asphalt_dry", "gap").
Condition = tuple[str, str]


def ground(name: str) -> Ground:
    """`flat`, or a straight course with the terrain feature FEATURES[name]."""
    if name == FLAT:
        return flat
    return functools.partial(course, features=[FEATURES[name]], first=0.5, finish=4.0)


def surfaces(names: tuple[str, ...], on: str = FLAT) -> dict[str, ContactMaterial]:
    """Library materials calibrated for the car on ground `on`.

    Soils are calibrated on the geometry they are driven on (the box track
    of a course differs from a plane, see `calibration`); rigid materials
    come out the same on both.
    """
    geometry = flat if on == FLAT else course
    return {name: calibrate(MATERIALS[name], ground=geometry) for name in names}


@dataclass(frozen=True)
class Experiment:
    name: str
    title: str
    train: tuple[str, ...]  # material names, drawn uniformly per episode
    train_grounds: tuple[str, ...] = (FLAT,)  # FLAT or FEATURES, drawn per episode
    test: tuple[str, ...] = ALL  # surfaces tested on flat ground
    test_features: tuple[str, ...] = tuple(FEATURES)  # tested on FEATURE_SURFACE
    # Named groups of held-out test surfaces, e.g. interpolation/extrapolation.
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    steps: int = 150_000  # environment steps per run (SAC is off-policy)
    seeds: tuple[int, ...] = SEEDS
    task: Task = Task()

    def __post_init__(self) -> None:
        soils = [n for n in self.train if MATERIALS[n].soil is not None]
        if soils and set(self.train_grounds) - {FLAT}:
            # One contact per surface is used on every ground, but a soil's
            # softness is calibrated for one geometry.
            raise ValueError(f"{self.name}: train soils {soils} on flat ground only")

    def conditions(self) -> list[Condition]:
        """What every run is tested on: surfaces on flat ground, then features."""
        return [(s, FLAT) for s in self.test] + [
            (FEATURE_SURFACE, f) for f in self.test_features
        ]

    def group(self, surface: str, ground: str = FLAT) -> str:
        """Which set a condition is in: "train", "features", a held-out group of
        surfaces, or "test"."""
        if surface in self.train and ground in self.train_grounds:
            return "train"
        if ground != FLAT:
            return "features"
        return next((g for g, members in self.groups if surface in members), "test")

    def train_ground(self) -> dict[str, Ground]:
        return {g: ground(g) for g in self.train_grounds}

    def run_dir(self, seed: int, root: Path = RESULTS) -> Path:
        return root / self.name / f"seed{seed}"


EXPERIMENTS: dict[str, Experiment] = {
    e.name: e
    for e in (
        Experiment(
            "e1_asphalt",
            "trained on dry asphalt",
            train=("asphalt_dry",),
            steps=100_000,
        ),
        Experiment(
            "e2_mixture",
            "trained on a mixture of 9 surfaces",
            train=MIXTURE,
            groups=(("interpolation", INTERPOLATION), ("extrapolation", EXTRAPOLATION)),
        ),
        Experiment("e2_all", "trained on all 14 surfaces", train=ALL),
    )
}
