# surfaces-rl

**Surface Modeling for Multi-Surface RL** — practical part of the bachelor thesis at FI MUNI.

This repository investigates how to represent real-world surfaces and terrain
features in [MuJoCo](https://mujoco.org/) for reinforcement learning:

1. **Surface modelling and calibration** — mapping literature friction, rolling
   resistance, and Bekker soil parameters onto MuJoCo contact parameters for a
   given vehicle, and verifying the result with virtual experiments.
2. **A reusable surface & terrain library (`srf`)** — 14 calibrated surface
   materials (rigid roads to deformable soils), 6 procedural terrain features
   (steps, slopes, gaps, rough ground, potholes, material patches), procedural
   textures, and traversability measurements.
3. **RL evaluation (`rl`)** — a PPO-trained wheeled agent that must drive to a
   goal and stop on surfaces hidden from its observation, testing
   interpolation, extrapolation, and unseen terrain features.

For architecture, MuJoCo design rationale, extension guides, and known
limitations, read **[OVERVIEW.md](OVERVIEW.md)**. For the full literature and
MuJoCo documentation references, see **[sources.md](sources.md)**.

---

## Quick start

Only `git` and [`uv`](https://docs.astral.sh/uv/) are required. `uv.lock` pins
Python 3.12 and every transitive dependency (including MuJoCo 3.3.7) for
reproducible runs across machines.

```bash
uv sync                     # core environment (Python 3.12, MuJoCo 3.3.7, NumPy)
uv run pytest               # 112 core physics & library tests (2 RL modules skipped)

# Optional: include RL training/evaluation dependencies (Gymnasium, SB3, CPU PyTorch)
uv sync --extra rl
uv run pytest               # full suite: 131 tests (~20 s)
```

> **Why Python 3.12?** MuJoCo 3.3.7 does not ship wheels for Python 3.14;
> `.python-version` and `requires-python` enforce Python 3.12 automatically.

### Minimal Python example

Calibrate ice for the RC car and drive it at full throttle for two seconds
(thesis Chapter 5, Listing 5.1):

```python
import mujoco
from surfaces_rl.calibration import calibrate
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, flat
from surfaces_rl.vehicles import build_car

ice = calibrate(MATERIALS["ice"])
model = build_scene(flat(ice), build_car()).compile()
data = mujoco.MjData(model)
data.ctrl[model.actuator("car/throttle").id] = 1.0
for _ in range(1000):  # 1000 steps of 2 ms
    mujoco.mj_step(model, data)
print(data.sensor("car/pos").data)  # ~0.7 m forward: the rear wheels spin
```

---

## Command-line tool (`surfaces-rl`)

Run `uv run surfaces-rl --help` or `uv run surfaces-rl <command> --help` for
command-specific options:

```bash
# Quick driving checks
uv run surfaces-rl check                             # 3 s full throttle on default asphalt
uv run surfaces-rl check --friction 0.05             # low friction: rear wheels spin
uv run surfaces-rl check --material dry_sand         # calibrated library material
uv run surfaces-rl check --course --material ice     # demo course (stops at the slope)

# Calibration & traversability tables
uv run surfaces-rl materials                         # all 14 materials: targets vs simulation
uv run surfaces-rl features                          # largest step, gap, slope, ... (~1.5 min)

# Interactive viewer (arrow keys: throttle/steer, End: stop)
uv run mjpython -m surfaces_rl view                  # macOS requires mjpython
uv run mjpython -m surfaces_rl view --course --material gravel
uv run python -m surfaces_rl view                    # Linux / Windows

# Regenerate readable MJCF files in models/
uv run surfaces-rl export

# RL training, evaluation, and watching a trained policy (requires --extra rl)
uv run surfaces-rl train --experiment e1_asphalt     # 5 seeds (~10 min per seed on 8 cores)
uv run surfaces-rl evaluate --experiment e1_asphalt  # PPO vs scripted baselines
uv run mjpython -m surfaces_rl view --policy results/rl/e1_asphalt/seed0 --material ice
```

---

## RL evaluation summary

`rl/experiments.py` defines three PPO experiments (5 seeds each) on
`DriveToGoal`, where the car must stop at a goal 2–4 m ahead on a hidden
surface:

| Experiment | Trained on | Evaluated on |
|---|---|---|
| `e1_asphalt` | `asphalt_dry` only | all 14 flat surfaces + 5 terrain features on dry asphalt |
| `e2_mixture` | 9 surfaces | all 14 flat surfaces (3 interpolation, 2 extrapolation held out) + 5 features |
| `e2_all` | all 14 surfaces | all 14 flat surfaces + 5 features (reference upper bound for E2) |

Training runs, evaluation CSVs, and generated figures are written to `results/`
(gitignored); each run's `run.json` records its hyperparameters, calibrated
contact parameters, package versions, and git commit.

---

## Reproducing thesis figures and tables

All scripts write to `results/figures/` by default (override with `--out`):

| Thesis chapter | Outputs | Command |
|---|---|---|
| Ch. 2 & 4 (Background, wheel contacts) | `cart.pdf`, `car.pdf`, `contacts.pdf`, `pothole.pdf`, `agent_loop.pdf`, `ppo_clip.pdf` | `uv run --group thesis python scripts/background_figures.py` |
| Ch. 2 & 3 (Contact cones & creep) | `cones.pdf`, `pull.pdf` | `uv run --group thesis python scripts/friction_figures.py` |
| Ch. 2 (`condim` diagram) | `condim.pdf` *(requires Blender)* | `uv run --group thesis python scripts/condim_blender.py` |
| Ch. 3 (Surfaces) | `materials_table.tex`, `calibration_quality.pdf`, `sinkage_vs_timeconst.pdf`, `drop_vs_dampratio.pdf`, `drive_speed.pdf`, `material_gallery.pdf` | `uv run --group thesis python scripts/surface_figures.py` |
| Ch. 4 (Terrain features) | `features_table.tex`, `feature_gallery.pdf`, `feature_stops.pdf` | `uv run --group thesis python scripts/feature_figures.py` |
| Ch. 6 (RL results) | `rl_learning.pdf`, `rl_trajectories.pdf`, `rl_surfaces.pdf`, `rl_features.pdf`, `rl_table.tex`, `rl_features_table.tex` | `uv run --group thesis --extra rl python scripts/rl_figures.py` |

On headless Linux, prefix scripts that render MuJoCo scenes offscreen
(`background_figures.py`, `surface_figures.py`, `feature_figures.py`) with
`MUJOCO_GL=osmesa` (or `egl`).

---

## Exported MJCF models and examples

- **`models/`** holds plain MJCF exported from the Python `MjSpec` builders
  (`car.xml`, `flat.xml`, `scene.xml`, `course.xml`) so you can inspect exactly
  what MuJoCo receives or open a scene directly with
  `uv run mjpython -m mujoco.viewer --mjcf=models/scene.xml`. Never edit them
  by hand; run `uv run surfaces-rl export` after modifying a builder (checked
  by `tests/test_export.py`).
- **`examples/`** contains small standalone examples (a cart in MJCF and `MjSpec`) and the library listing of thesis Chapter 5:
  `cart.xml`, `drive_cart.py`, `cart_spec.py`, and `cart_contacts.py`. Run from
  inside `examples/`, e.g. `cd examples && uv run python drive_cart.py`.

---

## Repository layout

```text
src/surfaces_rl/
  srf/               # surface library: contacts, 14 materials, Bekker model, flat ground,
                     #   6 terrain features, procedural noise & textures
  vehicles/          # RC-scale car model (rear drive, open differential, steering servo)
  rl/                # Gymnasium DriveToGoal env, scripted baselines, experiments, PPO train/eval
  scene.py           # shared solver options (2 ms, elliptic cones, impratio), scene assembly
  calibration.py     # literature targets -> MuJoCo parameters & virtual verification tests
  traversability.py  # automated driving sweeps to find largest passable terrain features
  export.py          # exports Python MjSpec builders to readable MJCF in models/
  viewer.py          # interactive MuJoCo viewer (manual keyboard driving & trained policies)
  cli.py             # `surfaces-rl` subcommand entry point
  spec.py            # shared MjSpec factory (angles in radians)
models/              # generated MJCF snapshots of the car, flat ground, scene, and course
examples/            # standalone cart examples and the Chapter 5 library listing
scripts/             # thesis figure and LaTeX table generators (shared style in figure_style.py)
tests/               # pytest suite (112 core tests + 19 RL tests)
results/             # generated training runs, evaluations, and figures (gitignored)
data/                # scratch artifacts (gitignored)
OVERVIEW.md          # architecture tour, MuJoCo design decisions, extension guide, glossary
sources.md           # thesis literature and MuJoCo 3.3.7 documentation references
```

---

## Development checks

```bash
uv run pytest        # test suite (add `--extra rl` to include RL tests)
uv run ruff check    # lint
```
