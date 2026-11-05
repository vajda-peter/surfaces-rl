# surfaces-rl

**Surface Modeling for Multi-Surface RL** — bachelor thesis, FI MUNI.

Investigates how to represent surfaces and terrain features in MuJoCo for
reinforcement learning:

1. how surface characteristics (friction, softness, rolling resistance) are
   modelled in MuJoCo and how they relate to real materials, and which terrain
   features (slopes, steps, rough ground, potholes, gaps) a vehicle can traverse;
2. a small library of representative surfaces and terrain features;
3. an evaluation of the library in a simple RL setup with a wheeled agent.

New to the code? Start with [OVERVIEW.md](OVERVIEW.md), a guided tour of
how the pieces fit together and why.

---

## Reproducing this repo from a clone

You need only `git` and [`uv`](https://docs.astral.sh/uv/) on your PATH.

```bash
git clone <this-repo> && cd surfaces-rl
uv sync          # creates .venv from uv.lock; installs the pinned interpreter + deps
uv run pytest    # all tests should pass
```

That's it. `uv.lock` pins every transitive dependency and the Python interpreter version (3.12), so repeat runs on any machine resolve to the same environment the thesis artifacts were produced from.

> **Why Python 3.12?** MuJoCo 3.3.7 does not ship wheels for 3.14; the project interpreter is pinned in `.python-version` and `requires-python` to keep that constraint machine-enforced.

## Try it

```bash
uv run surfaces-rl check                  # drive 3 s on asphalt, print a report
uv run surfaces-rl check --friction 0.05  # same on ice: the rear wheels spin
uv run surfaces-rl check --material dry_sand  # a calibrated library material
uv run surfaces-rl check --course --material ice  # every terrain feature; stops at the slope
uv run surfaces-rl materials              # calibrate all materials, targets vs sim
uv run surfaces-rl features               # largest step, gap, slope, ... per material (minutes)
uv run mjpython -m surfaces_rl view       # interactive viewer (macOS needs mjpython)
uv run mjpython -m surfaces_rl view --course --material gravel  # drive the terrain course
uv run python -m surfaces_rl view         # interactive viewer (Linux/Windows)
```

In the viewer: **up/down** change throttle, **left/right** steer, **End** stops.

## Surface materials

`srf/materials.py` holds 14 materials (asphalt, gravel, ice, sand, clay, ...)
described by literature values: friction (Wong), rolling resistance
(Wong, Bosch) and, for soils, Bekker soil parameters. `calibration.py` turns
them into MuJoCo `friction`/`solref` for a given vehicle and checks the
result with virtual experiments (sinkage, coast-down, pull test, drop test).
Each material also has a look (`srf/textures.py`): a procedural texture
generated from tileable value and cellular noise, plus gloss for wet
surfaces and ice. Nothing is downloaded; the textures are visual only.

Thesis figures and the materials table:

```bash
uv run --group thesis python scripts/surface_figures.py --out results/figures
# headless Linux: prefix with MUJOCO_GL=osmesa for the rendered gallery
```

## Terrain features

`srf/features.py` builds straight courses with steps, slopes, gaps, rough
ground, potholes and patches of another material, all carrying a surface
material. Boxes model flat faces; height fields model rough ground and
potholes. `traversability.py` drives the car over them and measures the
largest feature it gets past, e.g. on dry asphalt a 32 mm step (0.63 of
the wheel radius) and a 19° slope (the car's breakover angle).

Thesis figure and table (`feature_gallery.pdf`, `features_table.tex`):

```bash
uv run --group thesis python scripts/feature_figures.py --out results/figures
```

## RL evaluation

`rl/` trains the car with PPO (Stable-Baselines3) to drive to a goal 2-4 m
ahead and stop there. Every episode a surface is drawn from the library and
hidden from the agent, which has to tell from the car's motion how early to
brake. `rl/experiments.py` defines three experiments, each with five seeds:

| Experiment | Trained on | Tested on |
|---|---|---|
| `e1_asphalt` | dry asphalt | all 14 surfaces |
| `e2_mixture` | 9 surfaces | all 14: 3 held out inside the range of the training surfaces' friction and rolling resistance (interpolation), 2 outside it (extrapolation) |
| `e2_all` | all 14 surfaces | all 14, the reference for E2 |

Every agent is also tested on dry asphalt with one terrain feature between
the start and the goal (a step, a slope, rough ground, a pothole, a gap),
none of which it saw in training.

```bash
uv sync --extra rl                                  # gymnasium, stable-baselines3, torch (CPU)
uv run surfaces-rl train --experiment e1_asphalt    # 5 runs; one takes ~10 min on 8 cores
uv run surfaces-rl evaluate --experiment e1_asphalt # success, time to goal, overshoot per surface
uv run mjpython -m surfaces_rl view --policy results/rl/e1_asphalt/seed0 --material ice
uv run --group thesis --extra rl python scripts/rl_figures.py --out results/figures
```

`evaluate` also runs two hand-written braking controllers on the same goals
as baselines (`rl/scripted.py`). Runs, evaluations and figures go to
`results/` (gitignored); each run's `run.json` records the settings,
calibrated contact parameters, package versions and git commit.

## Reading the models as XML

Models are built in Python (`MjSpec`) from named, documented parameters —
`CarParams`, `ContactMaterial`, the feature classes. To study what MuJoCo
actually receives, the generated MJCF is committed in `models/` (car, flat
ground, the full scene, and a course with the box-based features):

```bash
uv run surfaces-rl export                                   # regenerate models/*.xml
uv run mjpython -m mujoco.viewer --mjcf=models/scene.xml    # open one in MuJoCo's viewer
```

Each file starts with a comment listing the parameter values it came from.
Never edit them by hand; a test fails if they fall out of sync with the code.

## The cart from thesis Chapter 2

`examples/` holds the listings that introduce MuJoCo models in Chapter 2, word
for word: a small cart as MJCF (`cart.xml`), a script that drives it
(`drive_cart.py`) and its chassis and wheels built with `MjSpec`
(`cart_spec.py`). Nothing else in the repository uses them.

```bash
cd examples
uv run python drive_cart.py    # prints the speed after one second, about 2.6 m/s
```

Unlike `models/`, these files are written by hand. A test checks what the chapter
says about them, but not that they still match the thesis, so change both together.

## Layout

```
src/surfaces_rl/
  srf/               # surface library: contact parameters, materials, flat ground, features
  vehicles/          # embodiments that drive on the surfaces (an RC-scale car)
  rl/                # RL evaluation: environment, PPO training, evaluation
  scene.py           # combines one surface and one vehicle into a world
  calibration.py     # literature targets -> MuJoCo parameters; virtual experiments
  traversability.py  # which features the car can drive over, measured
  export.py          # writes the builders out as MJCF into models/
  cli.py             # surfaces-rl check | view | materials | features | export | train | evaluate
models/      # generated MJCF, for reading (see above)
examples/    # the small cart from thesis Chapter 2, one file per listing
scripts/     # thesis figures and tables (surfaces, RL results)
tests/       # pytest suite (a few seconds)
data/        # scratch MJCF artifacts (gitignored)
results/     # figures, training and evaluation artifacts (gitignored)
```

## Development

```bash
uv run pytest        # run the test suite (the RL tests need: uv sync --extra rl)
uv run ruff check    # lint
uv add <package>     # add a dep (pinned + re-locked automatically)
```

## Sources

See `sources.md` for the thesis literature list (assignment + MuJoCo docs).
