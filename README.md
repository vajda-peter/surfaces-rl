# surfaces-rl

**Surface Modeling for Multi-Surface RL**, the practical part of a bachelor
thesis at FI MUNI. The thesis text explains the method and the results; this
file covers how to install, run and reproduce the code, how the code is laid
out and why, and the sources the code relies on.

The repository represents real ground in [MuJoCo](https://mujoco.org/) for
reinforcement learning:

1. **Surface calibration**: published tyre–road friction, rolling resistance
   and Bekker soil parameters are mapped onto MuJoCo contact parameters for a
   given vehicle, then checked with virtual experiments (thesis Chapter 3).
2. **A surface and terrain library (`srf`)**: 14 calibrated materials, from dry
   asphalt to wet loam, and 6 terrain features (steps, slopes, gaps, patches,
   rough ground, potholes), with measured traversability (Chapters 4 and 5).
3. **RL evaluation (`rl`)**: a PPO agent drives a wheeled car to a goal and
   stops there, on a surface hidden from its observation (Chapter 6).

---

## Quick start

Only [`uv`](https://docs.astral.sh/uv/) is required. `uv.lock` pins Python 3.12
and every dependency (MuJoCo 3.3.7, Gymnasium 1.3.0, Stable-Baselines3 2.9.0,
PyTorch 2.13.0), so every run uses the versions the thesis was produced with.

```bash
uv sync --extra rl          # environment with the RL dependencies
uv run --extra rl pytest    # all 131 tests, under half a minute
```

Without `--extra rl`, `uv sync` installs only MuJoCo and NumPy, and `pytest`
runs the 112 tests that need nothing else. MuJoCo 3.3.7 ships no wheels for
Python 3.14, so `requires-python` holds the project at 3.12.

### Minimal example

Calibrate ice for the car and drive at full throttle for two seconds
(thesis Listing 5.1, kept word for word in `examples/library_example.py`):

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
for _ in range(1000):  # 2 s at 2 ms/step
    mujoco.mj_step(model, data)
print(data.sensor("car/pos").data[0])  # 0.71 m (dry asphalt: 2.3 m)
```

A calibrated soil on a course of terrain features:

```python
from surfaces_rl.srf import Gap, Slope, Step, course

sand = calibrate(MATERIALS["dry_sand"], ground=course)  # soils: calibrate on boxes
model = build_scene(
    course(sand, [Step(0.02), Slope(0.2, 0.1), Gap(0.05)]), build_car()
).compile()
```

---

## Command-line tool

`uv run surfaces-rl --help` lists every command and its options.

```bash
uv run surfaces-rl check --material dry_sand         # 3 s at full throttle, report
uv run surfaces-rl check --course --material ice     # the same on a demo course
uv run surfaces-rl materials                         # Table 3.1: targets vs simulation
uv run surfaces-rl features                          # Table 4.1: traversability (~1.5 min)
uv run surfaces-rl export                            # regenerate models/*.xml

uv run mjpython -m surfaces_rl view --course --material gravel   # viewer (macOS)
uv run python -m surfaces_rl view                                # viewer (Linux, Windows)
# arrow keys: throttle and steering, End: stop

uv run --extra rl surfaces-rl train --experiment e1_asphalt     # 5 runs, 10-17 min each
uv run --extra rl surfaces-rl evaluate --experiment e1_asphalt  # runs + braking baselines
uv run mjpython -m surfaces_rl view --policy results/rl/e1_asphalt/seed0 --material ice
```

The experiments are `e1_asphalt` (trained on dry asphalt), `e2_mixture` (nine
surfaces; wet asphalt, clay and sandy loam held out for interpolation, ice and
wet loam for extrapolation) and `e2_all` (all 14 surfaces). Each is trained
with five seeds and tested on all 14 flat surfaces and on five terrain
features on dry asphalt.

---

## Reproducing the thesis

`results/` is not tracked by git. The thesis archive ships it with the
outputs the thesis uses:

- `results/figures/`: the figures of the thesis and the generated tables
  (`materials_table.tex`, `features_table.tex`, `rl_table.tex`).
- `results/rl/<experiment>/seed<k>/`: the 15 trained runs, each with the policy
  (`model.zip`), its learning curve (`progress.csv`), run metadata
  (`run.json`: settings, calibrated contact parameters, package versions, git
  commit) and every test episode (`eval.csv`); `results/rl/baselines/` holds
  the two braking controllers' test episodes.

Every script writes into `results/figures/` (override with `--out`) and runs
as `uv run --group thesis python scripts/<script>`:

| Thesis output | Script |
|---|---|
| Figure 2.1 `cones.pdf`, Figure 3.2 left `pull.pdf` | `friction_figures.py` |
| Figure 2.2 `condim.pdf` (requires Blender) | `condim_blender.py` |
| Figure 3.1 `sinkage_vs_timeconst.pdf`, Figure 3.2 right `rolling_lift.pdf`; `materials_table.tex` | `surface_figures.py` |
| Figure 4.2 `contacts.pdf` | `background_figures.py` |
| Figure 4.1 `feature_gallery.pdf`; `features_table.tex` | `feature_figures.py` |
| Figure 6.1 `rl_trajectories.pdf`; `rl_table.tex` (add `--extra rl`) | `rl_figures.py` |

The scripts also draw a few figures the final thesis does not use (for
example `material_gallery.pdf`, `rl_learning.pdf`). On headless Linux, run
the scripts that render MuJoCo scenes with `MUJOCO_GL=egl` (or `osmesa`).

On the same machine and package versions, a training run reproduces exactly
from its seed: retraining all 15 runs gave the same test episodes as the
shipped ones.

---

## Repository layout

```text
src/surfaces_rl/
  srf/contact.py         ContactMaterial, surface priority
  srf/materials.py       the 14 materials, literature values -> per-wheel targets
  srf/terramechanics.py  Bekker rigid-wheel model: sinkage, rolling resistance, thrust
  srf/flat.py            flat ground (plane)
  srf/features.py        terrain features and the course builder (boxes, height fields)
  srf/noise.py, srf/textures.py   procedural, visual-only textures
  vehicles/car.py        RC car: rear drive, open differential, steering servo
  scene.py               solver options (2 ms, elliptic cones, impratio 10), build_scene
  calibration.py         calibrate() and the virtual experiments
  traversability.py      largest passable feature by bisection
  rl/env.py              DriveToGoal (Gymnasium), surface hidden from the observation
  rl/scripted.py         hand-written braking controllers (baselines)
  rl/experiments.py      E1, E2, E2-all and the test features
  rl/train.py, rl/evaluate.py     PPO training with run.json, fixed-goal evaluation
  export.py, viewer.py, cli.py, spec.py
models/      MJCF exported from the builders (never edit by hand; `surfaces-rl export`)
examples/    a small cart in MJCF and in MjSpec, and the thesis Listing 5.1
scripts/     thesis figures and tables (shared style in figure_style.py)
tests/       pytest suite
```

Every module starts with a docstring explaining its role. A good reading order
is `srf/contact.py`, `srf/materials.py`, `srf/terramechanics.py`,
`calibration.py`, `vehicles/car.py`, `scene.py`, `srf/features.py`,
`traversability.py`, `rl/env.py`.

Data flows in one direction: a `Material` holds published values, `targets()`
turns them into friction, rolling resistance and sinkage for one wheel,
`calibrate()` finds the `ContactMaterial`, ground builders attach it to their
geoms, and `build_scene()` joins any ground with any vehicle. Surfaces and
vehicles never import each other; only `scene.py`, `calibration.py`,
`traversability.py`, the CLI, the viewer and `rl/` know both.

---

## Design decisions

Each one answers a place where a naive MuJoCo setup misbehaves. The test in
brackets guards it.

- **The surface owns the contact.** At equal priority MuJoCo takes the larger
  friction of the two geoms, so a wheel with default friction 1 would grip ice
  like asphalt. Every ground geom has `priority = 1`, so its parameters are used
  as they are and vehicles carry no surface settings.
  [`test_scene.py::test_surface_owns_contact_friction`]
- **Softness is calibrated per vehicle.** `solref` acts in acceleration space:
  a 0.1 kg and a 10 kg box sink equally deep. `calibrate` bisects the time
  constant until this car sinks as deep as Bekker's equations predict.
  [`test_materials.py::test_mujoco_softness_is_mass_independent`]
- **... and per ground geometry.** Each contact is softened on its own, and a
  wheel gets 2 contacts on a plane, 1 on a box and many on a height field.
  Plane-calibrated dry sand sinks twice as deep on boxes, so soils on courses
  use `calibrate(material, ground=course)`. On height fields, prism damping adds
  rolling resistance of its own, so soils there are calibrated on a level 2 cm
  height field with `fit_rolling=True`. On the 1 cm pothole grid a soft soil
  reaches MuJoCo's 50 contacts per geom pair, and `calibrate` refuses.
  [`test_features.py::test_softness_depends_on_the_ground_geometry`,
  `test_soil_calibrated_on_a_height_field`,
  `test_soil_is_refused_where_a_wheel_reaches_the_contact_cap`]
- **Rolling resistance with a cone correction.** With `condim = 6`,
  `friction[2] = C_rr * r`, divided by `sqrt(1 - (C_rr / mu)**2)` because the
  elliptic cone shares one budget between sliding and rolling friction. Every
  material then coasts within 1.5 % of its target (wet clay 4.4 %).
  [`test_materials.py::test_calibrated_material_hits_targets`]
- **Elliptic cones with `impratio = 10`.** A soft contact also softens
  friction: on dry sand with `impratio = 1`, a plate pulled with half its
  Coulomb limit creeps at 0.5 cm/s. `impratio = 10` makes the creep ten times
  slower without changing sinkage.
- **Courses are boxes and height fields, never a plane.** A plane would fill
  gaps and potholes. Boxes keep sharp edges; height fields collide as prisms,
  so concave potholes work, where a mesh would collide as its convex hull. A
  catch floor 0.5 m below stops a falling car. [`test_features.py::test_surface_heights`]
- **Virtual experiments built against artefacts.** The pull test drags a thin
  plate, because a cube tips before it slides; the coast-down starts at 1 m/s
  in pure rolling.
- **The RL task makes the surface matter.** Full throttle reaches any goal, so
  the car must stop within 15 cm of it. From 1.3 m/s it brakes in 0.24 m on dry
  asphalt and about 1.3 m on ice, while dry sand stops it within 3 cm.
  [`test_rl_env.py::test_the_surface_changes_where_to_brake`]
- **Hidden surface, swapped in place.** The observation never contains surface
  parameters. `DriveToGoal` compiles each ground once and writes the episode's
  contact parameters into the compiled model, matching a fresh compile to
  1e-12. [`test_rl_env.py::test_the_observation_hides_the_surface`,
  `test_swapping_the_surface_equals_compiling_it`]
- **`MjSpec` safeguards.** `new_spec` sets radians (a fresh `MjSpec` uses
  degrees), and `build_scene` attaches copies because MuJoCo 3.3.7 crashes when
  one child spec is attached twice.

Conventions: SI units and radians; `+x` forward along every course, `+z` up;
the car spawns at the origin with its wheels on `z = 0`. Controls are
`car/throttle` in [-1, 1] (rear-axle torque) and `car/steer` in [-0.5, 0.5] rad.

---

## Known limitations

- MuJoCo has one Coulomb coefficient per contact, with no drop from peak to
  sliding friction; the targets use the peak value.
- Under `condim = 6` a rolling wheel is pushed up along the contact normal: on
  dry sand the moving car sinks 0.5 mm instead of 10.1 mm. No solver setting
  removes this; calibrated sinkage holds only at rest.
  [`test_materials.py::test_rolling_friction_lifts_the_car_only_briefly`]
- Under drive torque, traction uses part of the elliptic cone and the effective
  rolling resistance drops.
- Bekker's equations were fitted to wheels over 50 cm; on the 10 cm wheels the
  targets give realistic rankings and magnitudes, not exact values. Fresh snow
  sinks beyond the car's 25 mm ground clearance and is excluded (`TOO_SOFT`).
- The car has no suspension, and the PPO policy has no memory.

---

## Extending the library

- **Material**: add a `Material` to `MATERIALS` in `srf/materials.py` (peak
  friction and `C_rr`, or a `BekkerSoil`) and a texture in `srf/textures.py`
  (`test_textures.py` checks both exist); check it with `surfaces-rl materials`.
- **Terrain feature**: subclass `Feature` in `srf/features.py`, implement
  `length` and `build(track, name, x0)` with `track.box`, `track.ramp` or
  `track.hfield`, and keep both ends at `z = 0`.
- **Vehicle**: any `MjSpec` whose wheels touch `z = 0` at the origin, with
  default geom priority. `calibration.py` and `traversability.py` read the
  car's actuator, sensor and wheel names, which another vehicle must match.
- **RL experiment**: add an `Experiment` to `EXPERIMENTS` in `rl/experiments.py`.
- After changing any builder, run `uv run surfaces-rl export`
  (`test_export.py` checks `models/` is in sync).

Development checks: `uv run --extra rl pytest` and `uv run ruff check`.

---

## Sources

The thesis has the full bibliography. The code relies on:

- **MuJoCo 3.3.7 documentation** (https://mujoco.readthedocs.io/en/3.3.7/),
  checked against the sources at git tag `3.3.7`:
  - Modeling → Contact parameters: the higher-`priority` geom's parameters are
    used as they are; at equal priority friction is the element-wise maximum
    (`srf/contact.py`).
  - Computation → Contact: `condim` 6 adds rolling friction with units of
    length; an elliptic cone bounds all friction components together
    (`srf/materials.py`, `scene.py`); the contact point lies midway between the
    surfaces (`calibration.coast_down`).
  - Computation → Soft contact model: "the only way to initiate slip is to
    generate some motion in the normal direction" (the rolling lift).
  - Modeling → Solver parameters: `solref` = (timeconst, dampratio); timeconst
    is kept at least twice the timestep (`calibration.py`).
  - XML Reference → hfield and mesh: a height field collides as triangular
    prisms, at most 50 contacts per geom pair; a mesh collides as its convex
    hull (`srf/features.py`).
- **Wong, J. Y.** *Theory of Ground Vehicles*, 3rd ed., Wiley (2001):
  tyre–road friction, Table 1.2, p. 29; rolling resistance, Table 1.1, p. 18
  and Eqs. 1.1–1.2, p. 17 (0.0136 and 0.0169, between which the code's 0.015
  lies); Bekker soil parameters, Table 2.3, p. 136 (`srf/terramechanics.py`;
  `FIRM_SAND` is Wong's "LETE sand" row); rigid-wheel equations, Eqs. 2.66,
  2.88 and 2.96. The Bekker values are also reproduced in Table 1 of
  Schepelmann et al., NASA/TM-20250006958 (2025).
- **Meirion-Griffith and Spenko**, Journal of Terramechanics 48 (2011) and 50
  (2013): pressure–sinkage of small wheels.
- **RL**: PPO (Schulman et al., 2017) from Stable-Baselines3 (Raffin et al.,
  JMLR 2021) on Gymnasium (Towers et al., 2024); the interpolation and
  extrapolation split follows Packer et al. (2018). SAC (Haarnoja et al., 2018)
  was tried in place of PPO and dropped: its runs were still improving when
  training stopped.
- **Textures**: value noise and fBm (Perlin, 1985), cellular noise (Worley, 1996).
