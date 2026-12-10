# Architecture and Design Tour (`surfaces-rl`)

This guide explains how the codebase is structured, why key MuJoCo modelling
choices were made, how to extend the library, and what its known limitations
are. For installation, CLI commands, and figure reproduction, see
[README.md](README.md).

---

## Mapping to the thesis assignment

| Assignment objective | Modules |
|---|---|
| 1. Surface representation in MuJoCo, link to real materials, and terrain traversability | `srf/contact.py`, `srf/materials.py`, `srf/terramechanics.py`, `calibration.py`; `srf/features.py`, `traversability.py` |
| 2. Library of representative surfaces and terrain features | `srf` package: `MATERIALS`, `flat`, `course`, feature classes, procedural textures |
| 3. Evaluation in a simple RL setup with a wheeled agent | `vehicles/car.py`; `rl/` (`env.py`, `scripted.py`, `experiments.py`, `train.py`, `evaluate.py`) |

---

## Data flow and decoupling

```text
 literature values            physical targets            MuJoCo parameters
 ─────────────────            ────────────────            ─────────────────
 Material                     Targets                     ContactMaterial
   mu_peak, crr  ──────┐        friction          ──►       friction (sliding, torsional, rolling)
   or BekkerSoil ──────┴─►      rolling_resistance          solref, solimp, condim
 (srf/materials.py,             sinkage                     (srf/contact.py)
  srf/terramechanics.py)      for one WheelContact               │
                                                                 │ applied with surface priority by
           calibration.py:                                       ▼
           friction, C_rr: analytic (contact_material)       flat(...)  or  course(..., features)
           softness: bisection on measured sinkage           (srf/flat.py, srf/features.py)
           verify: sinkage, coast-down, pull test                 │
                                                                  ▼
                                   scene.build_scene(surface, vehicle) ◄── vehicles.build_car(...)
                                                                  │
                                                                  ▼
                          MjModel ──► cli.py / viewer.py (check, view, materials, features, export)
                                  ──► traversability.py (what the car can drive over)
                                  ──► rl/ (PPO learns to stop at a goal on any surface)
```

Two architectural rules keep the library modular:

- **Surfaces and vehicles never import each other.** A surface builder
  (`flat`, `course`) knows nothing about cars, and `vehicles/car.py` knows
  nothing about ground. Only world-assembly and evaluation modules (`scene.py`,
  `calibration.py`, `traversability.py`, `cli.py`, `viewer.py`, `export.py`,
  `rl/`) import both sides, so the `srf` package can be reused with any other
  robot embodiment.
- **Every builder returns a fresh `mujoco.MjSpec`.** `scene.build_scene`
  attaches copies with prefixes (`surface/...`, `car/...`), avoiding name
  clashes and keeping caller specs reusable.

---

## Module map

A good reading order through the codebase is:
`srf/contact.py` → `srf/materials.py` → `srf/terramechanics.py` →
`calibration.py` → `vehicles/car.py` → `scene.py` → `srf/features.py` →
`traversability.py` → `rl/env.py`. Every module starts with a prose docstring
explaining its role.

### Core library (`src/surfaces_rl/`)

| File | Responsibility | Key symbols |
|---|---|---|
| `spec.py` | Shared `MjSpec` factory enforcing angles in radians | `new_spec` |
| `srf/contact.py` | Surface contact parameters, priority rule, and `Ground` alias | `ContactMaterial`, `SURFACE_PRIORITY`, `Ground` |
| `srf/materials.py` | 14 literature materials and analytic mapping to MuJoCo friction | `MATERIALS`, `TOO_SOFT`, `Material`, `Targets`, `WheelContact`, `contact_material` |
| `srf/terramechanics.py` | Bekker rigid-wheel model (sinkage, compaction resistance, thrust) | `BekkerSoil`, `DRY_SAND`, `LETE_SAND`, ... |
| `srf/flat.py` | Infinite collision plane builder | `flat` |
| `srf/features.py` | Terrain feature dataclasses and straight course builder | `course`, `Feature`, `Step`, `Slope`, `Gap`, `Rough`, `Pothole`, `Patch` |
| `srf/noise.py`, `srf/textures.py` | Tileable procedural noise and visual-only material textures | `smoothstep`, `fbm`, `cellular`, `APPEARANCES`, `add_look` |
| `vehicles/car.py` | 1:10 RC car: rear drive, open differential, steering servo, sensors | `CarParams`, `WHEELS`, `build_car` |
| `scene.py` | Global solver options, quaternion helpers, and scene assembly | `build_scene`, `apply_simulation_options`, `quat_yaw`, `quat_upright`, `TIMESTEP`, `IMPRATIO` |
| `calibration.py` | Literature targets → MuJoCo parameters and virtual verification tests | `calibrate`, `verify`, `measure_sinkage`, `coast_down`, `pull_test`, `drop_test` |
| `traversability.py` | Drive over features and bisect for the largest passable size | `drive_course`, `limit`, `limits`, `SWEEPS` |
| `export.py` | Export `MjSpec` builders to readable MJCF in `models/` | `render_models`, `export_models`, `EXAMPLE_COURSE` |
| `viewer.py` | Interactive MuJoCo passive viewer (manual driving & trained RL policies) | `view`, `view_policy` |
| `cli.py` | `surfaces-rl` subcommand CLI and formatted reports | `main`, `CheckReport`, `run_check` |

### RL evaluation (`src/surfaces_rl/rl/`)

| File | Responsibility | Key symbols |
|---|---|---|
| `rl/env.py` | Hidden-surface Gymnasium task (drive to goal and stop) | `DriveToGoal`, `Task`, `observation_labels` |
| `rl/scripted.py` | Hand-written braking controller used as early/late baselines | `BrakingController` |
| `rl/experiments.py` | Experiment definitions (`e1_asphalt`, `e2_mixture`, `e2_all`) and feature suite | `EXPERIMENTS`, `MIXTURE`, `INTERPOLATION`, `EXTRAPOLATION`, `FEATURES` |
| `rl/train.py` | Multi-env PPO training (Stable-Baselines3) with run provenance (`run.json`) | `train`, `PPOSettings`, `load` |
| `rl/evaluate.py` | Fixed-goal evaluation, CSV I/O, and 95 % bootstrap confidence intervals | `evaluate`, `summarize`, `summarize_group`, `bootstrap`, `BASELINES` |

### Scripts and examples

| File | Responsibility |
|---|---|
| `scripts/figure_style.py` | Shared matplotlib palette, font sizes, and thesis text width |
| `scripts/background_figures.py` | Chapter 2 and 4 figures: `cart.pdf`, `car.pdf`, `contacts.pdf`, `pothole.pdf`, `agent_loop.pdf`, `ppo_clip.pdf` |
| `scripts/friction_figures.py` | Chapter 2 and 3 contact figures: `cones.pdf`, `pull.pdf` |
| `scripts/condim_blender.py` | Chapter 2 `condim.pdf` rendered in Blender and composed in matplotlib |
| `scripts/surface_figures.py` | Chapter 3 figures (`sinkage_vs_timeconst`, `drop_vs_dampratio`, `calibration_quality`, `drive_speed`, `material_gallery`) and `materials_table.tex` |
| `scripts/feature_figures.py` | Chapter 4 `feature_gallery.pdf`, `feature_stops.pdf` and `features_table.tex` |
| `scripts/rl_figures.py` | Chapter 6 RL figures and `rl_table.tex` / `rl_features_table.tex` |
| `examples/` | Standalone cart examples and the Chapter 5 library listing: `cart.xml`, `drive_cart.py`, `cart_spec.py`, `cart_contacts.py` |

---

## Design decisions, and why

Each decision addresses a place where the naive MuJoCo setup behaves
unexpectedly. The tests in brackets lock the behaviour down.

- **The surface owns the contact.** When two geoms with equal priority touch,
  MuJoCo takes the element-wise *maximum* of their friction coefficients, so a
  wheel with default friction `1.0` would grip ice (`0.1`) as if it were
  asphalt. Every surface geom therefore receives `priority = 1`
  (`SURFACE_PRIORITY`), so its parameters are used verbatim while vehicles stay
  surface-agnostic. [`test_scene.py::test_surface_owns_contact_friction`]
- **Literature values are the source of truth; MuJoCo parameters are derived.**
  `Material` stores measured quantities (`mu_peak`, `crr`, or a `BekkerSoil`);
  `Material.targets(wheel)` converts them into physical targets for one wheel;
  `contact_material` and `calibrate` derive the `ContactMaterial`. No MuJoCo
  parameters are hand-tuned.
- **Softness is calibrated per vehicle...** MuJoCo defines `solref` in
  acceleration space: the same `solref` makes a 0.1 kg box and a 10 kg box sink
  equally deep, whereas real soil lets a heavier wheel sink deeper. `calibrate`
  bisects `log(timeconst)` until *this* vehicle matches Bekker's static
  sinkage. [`test_materials.py::test_mujoco_softness_is_mass_independent`]
- **...and per ground geometry.** MuJoCo softens each contact point
  independently, and the contact count depends on geometry: a cylindrical wheel
  gets 2 contacts on a plane, 1 on a box, and 4+ on a height field. Dry sand
  calibrated on a plane sinks ~20 mm on a box track instead of 10 mm. Use
  `calibrate(material, ground=course)` for soils on box courses; rigid
  materials are virtually unaffected (< 0.3 mm).
  [`test_features.py::test_softness_depends_on_the_ground_geometry`]
- **Rolling resistance via MuJoCo's rolling friction + cone correction.** With
  `condim = 6`, rolling friction `friction[2]` is a lever-arm length producing
  torque `friction[2] * N`. Matching force `C_rr * N` at wheel radius `r` gives
  `friction[2] = C_rr * r`, divided by `sqrt(1 - (C_rr / mu)**2)` because
  elliptic cones couple sliding and rolling friction into a single ellipsoid.
  With the correction, every material coasts within 1.5 % of target (wet clay:
  4.4 %). [`test_materials.py::test_calibrated_material_hits_targets`]
- **Elliptic cones and `impratio = 10`.** Soft contacts also soften friction,
  causing sideways creep below `mu * N` on soils (a 1 kg cube on dry sand
  starts sliding at 0.47 instead of 0.70 with `impratio = 1`). Raising
  `impratio` to 10 restores Coulomb slip onset without changing sinkage; it
  requires elliptic cones, which also approximate tyre friction isotropically.
- **Courses use boxes and height fields, never an infinite plane.** A plane
  would fill gaps and potholes. Boxes keep crisp vertical edges for steps and
  ramps; height fields collide as unions of triangular prisms so concave shapes
  (potholes, rough ground) work, whereas meshes collide as convex hulls. A
  catch floor 0.5 m below stops falling vehicles.
  [`test_features.py::test_surface_heights`]
- **Virtual experiments designed against artefacts.** The pull test uses a thin
  plate (a cube tips on soft loam before sliding) and subtracts detection
  latency; the coast-down launches at 1 m/s in pure rolling (faster launches
  lift the car on soft soil).
- **Small `MjSpec` safeguards.** `new_spec` sets `compiler.degree = False`
  (fresh `MjSpec` defaults to degrees and would shrink a 0.5 rad steering limit
  to 0.5°). `build_scene` attaches copies because MuJoCo 3.3.7 crashes when
  attaching the same child spec twice. Procedural textures use seeded noise so
  nothing is downloaded.
- **The RL task makes the surface matter.** Full throttle reaches a goal on any
  surface, so `DriveToGoal` requires *stopping* within 15 cm of the goal. From
  1.3 m/s the car brakes in 0.24 m on dry asphalt vs ~1.3 m on ice, while dry
  sand stops it in 3 cm. The scripted `BrakingController` illustrates this
  trade-off directly. [`test_rl_env.py::test_the_surface_changes_where_to_brake`]
- **Hidden context, in-place surface swapping.** The observation exposes only
  goal position (car frame) and proprioceptive sensors—never surface parameters
  (a contextual MDP with hidden context). `DriveToGoal` compiles each ground
  once and writes the episode's `ContactMaterial` directly into the compiled
  ground geoms, matching fresh compilation to `1e-12` at zero cost.
  [`test_rl_env.py::test_the_observation_hides_the_surface`,
  `test_rl_env.py::test_swapping_the_surface_equals_compiling_it`]
- **Fixed evaluation goals and run-level statistics.** `rl/evaluate.py` draws
  evaluation goals once from `EVAL_SEED` so policy differences are not sampling
  noise, and computes 95 % percentile bootstrap CIs over the 5 independent
  training seeds (Henderson et al. 2018; Agarwal et al. 2021).

---

## Conventions

- **Units and frames:** SI units throughout, angles in radians. World frame is
  `+x` forward (along every course), `+y` left, `+z` up. The car spawns at the
  origin with its wheels touching `z = 0`.
- **Solver settings (`scene.py`):** 2 ms timestep, `implicitfast` integrator,
  elliptic friction cones, `impratio = 10`. Calibration results assume these
  settings.
- **Course layout (`srf/features.py`):** flat track from `x = -1 m`, first
  feature at `x = 1 m`, `1 m` flat spacing between features, `2 m` run-out.
  Sites `feature0`, `feature1`, ... and `finish` mark the layout (prefixed
  `surface/` inside a scene).
- **Car interface (`vehicles/car.py`):** controls `car/throttle` in `[-1, 1]`
  (rear-axle torque) and `car/steer` in `[-0.5, 0.5]` rad (position servo);
  sensors `pos`, `quat`, `vel`, `gyro`, and per-wheel angular speed
  `<wheel>_speed`.

---

## How to extend the library

- **Add a surface material:** Add a `Material` entry to `MATERIALS` in
  `srf/materials.py` (either `mu_peak`/`mu_sliding`/`crr` or a `BekkerSoil`)
  and a matching recipe/appearance in `srf/textures.py` (enforced by
  `test_textures.py`). Run `uv run surfaces-rl materials` to check calibration.
- **Add a terrain feature:** Subclass `Feature` in `srf/features.py` as a
  frozen dataclass implementing `length` and `build(track, name, x0)` using
  `track.box`, `track.ramp`, or `track.hfield`, keeping both ends flush with
  `z = 0`. Add checks to `tests/test_features.py`.
- **Put a calibrated soil on a course:**

```python
from surfaces_rl.calibration import calibrate
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, Gap, Slope, Step, course
from surfaces_rl.vehicles import build_car

sand = calibrate(MATERIALS["dry_sand"], ground=course)  # calibrate on boxes
model = build_scene(
    course(sand, [Step(0.02), Slope(0.2, 0.1), Gap(0.05)]),
    build_car(),
).compile()
```

- **Use another vehicle:** Build an `MjSpec` whose wheels touch `z = 0` at the
  origin and keep default geom priority (`0`). `calibration.py` and
  `traversability.py` currently read the RC car's named actuators, sensors, and
  `WHEELS`; generalise those lookups to calibrate another embodiment.
- **Add an RL experiment:** Add an `Experiment` entry to `EXPERIMENTS` in
  `rl/experiments.py` specifying training surfaces, optional held-out groups,
  `train_grounds`, `steps`, `seeds`, and `Task`.
- **After changing any model builder:** Run `uv run surfaces-rl export` so
  `models/*.xml` stays in sync (`tests/test_export.py` enforces this).

---

## Test suite

| Test file | What it verifies |
|---|---|
| `test_env.py` | Pinned MuJoCo and NumPy versions and working install |
| `test_car.py` | Controls, sensors, and steering range in radians |
| `test_scene.py` | Surface contact priority, spawn pose, spec reuse, asphalt vs ice drive |
| `test_materials.py` | Hand-checked Bekker formulas, calibration accuracy across all 14 materials, bounded rolling-hop artefact, rejection of `TOO_SOFT` soils |
| `test_features.py` | Feature geometry via raycasts, contact ownership, pass/fail traversability, softness dependence on ground geometry |
| `test_noise.py`, `test_textures.py` | Seamless periodic noise, deterministic visual-only textures and gloss |
| `test_export.py` | Exported `models/*.xml` match the Python builders and drive identically |
| `test_examples.py` | The cart examples and the Chapter 5 library listing match the quoted speed, contacts, and `MjSpec` equivalence |
| `test_rl_env.py` | Gymnasium compliance, in-place surface swapping exactness, hidden surface, braking trade-off |
| `test_rl_training.py` | E2 interpolation/extrapolation split, test conditions, PPO save/load, seed reproducibility, bootstrap statistics |

---

## Known limitations

- **Single Coulomb friction coefficient:** MuJoCo has no slip-dependent
  peak-to-sliding drop. Targets use `mu_peak`, so a spinning wheel retains
  5–43 % more grip than in reality (`Material.mu_sliding` is recorded as
  reference data).
- **Rolling-friction micro-hopping:** MuJoCo's soft contact model couples slip
  with small normal motion; a rolling wheel under `condim = 6` briefly loses
  contact on ~11 % of steps on dry earth (~0.2 mm vertical motion), reported as
  `CheckReport.airborne`.
- **Traction-dependent rolling resistance:** The elliptic cone correction is
  exact for a freely rolling wheel; under heavy traction, sliding force uses
  more of the shared cone and effective rolling resistance drops slightly.
- **Geometry-dependent softness:** Soils must be calibrated on the ground
  geometry they are driven on (`flat` vs box `course`). Soils are not
  separately calibrated on height fields, which also increase rolling
  resistance slightly.
- **Bekker model on small wheels:** Classical Bekker parameters were fitted to
  full-size tyres (> 0.5 m diameter) and are used here for relative ordering
  and magnitude on 10 cm wheels. Two fresh-snow soils sink beyond the car's
  25 mm ground clearance and are excluded (`TOO_SOFT`).
- **Soil traction definition:** Soil friction targets use Bekker's gross thrust
  coefficient (`(A c + W tan phi) / W`) rather than net traction (gross thrust
  minus compaction resistance), since compaction resistance is modelled
  separately through rolling friction.
- **Rigid chassis (no suspension):** The car can span a narrow single-wheel
  pothole on three wheels; only potholes wider than its 24 cm track force it to
  drop.
- **Memoryless RL policy and single task:** The PPO policy is a feed-forward
  MLP on the current observation (including last action and step acceleration),
  not a recurrent or history-conditioned policy. Results demonstrate surface
  sensitivity on one goal-stopping task rather than general locomotion.

---

## Glossary

- **`condim`**: Contact dimensionality — `3` (normal + sliding), `4` (+
  torsional), `6` (+ rolling friction).
- **`solref` `(timeconst, dampratio)`**: Soft-contact spring-damper parameters.
  Larger `timeconst` = softer contact; `dampratio = 1` = critically damped.
- **`solimp`**: Penetration-dependent constraint impedance curve.
- **`priority`**: Contact parameter winner; higher-priority geom's parameters
  override the other geom's verbatim.
- **`impratio`**: Friction-to-normal impedance ratio (elliptic cones only).
- **Height field (`hfield`)**: Elevation grid colliding as triangular prisms
  (supports concave terrain such as potholes).
- **`C_rr`**: Rolling resistance coefficient (resisting force / normal load).
- **Bekker parameters (`n`, `k_c`, `k_phi`, `c`, `phi`)**: Pressure–sinkage and
  Mohr–Coulomb shear parameters of a deformable soil.
- **Sinkage**: Static wheel penetration depth into soft ground.
- **Breakover angle**: Sharpest crest a vehicle clears without grounding its
  chassis (~19° for this RC car).
- **Interpolation / extrapolation**: Evaluating an RL agent on held-out
  surfaces whose properties lie inside / outside the range of training
  surfaces.
