# A guided tour of surfaces-rl

This file is for someone opening the code for the first time. It explains
what the pieces are, how they fit together, and why they look the way they
do. The README covers installation and commands; `sources.md` lists the
literature and the MuJoCo documentation each decision rests on.

## What the code does, in one paragraph

A real surface (dry asphalt, ice, dry sand, ...) is described by what the
literature measures: a friction coefficient, a rolling resistance
coefficient and, for soils, Bekker parameters that predict how deep a wheel
sinks. The code turns those numbers into MuJoCo contact parameters for a
given vehicle, checks with virtual experiments that the simulated vehicle
really feels that surface, and puts the result on flat ground or on a
course of terrain features (steps, slopes, gaps, rough ground, potholes).
Finally, an RL agent learns to drive the car to a goal and stop there on
surfaces it is not told about (`rl/`), which tests the library in use.

The three assignment points map onto the code like this:

| Assignment point | Code |
|---|---|
| 1. How surfaces are modelled in MuJoCo, related to real materials; which terrain features a vehicle traverses | `srf/contact.py`, `srf/materials.py`, `srf/terramechanics.py`, `calibration.py`; `srf/features.py`, `traversability.py` |
| 2. A small library of surfaces and terrain features | the `srf` package: `MATERIALS`, `flat`, `course` and the feature classes |
| 3. Evaluation in a simple RL setup with a wheeled agent | `vehicles/car.py` (the agent's body); `rl/`: the task (`env.py`), experiments, PPO training and evaluation |

## Five minutes to a first look

```bash
uv sync && uv run pytest                    # ~7 s, everything should pass
uv run surfaces-rl materials                # every material: literature target vs simulation
uv run surfaces-rl check --course --material gravel
uv run mjpython -m surfaces_rl view --course --material dry_sand   # drive it yourself
```

Then open `models/scene.xml`: the whole flat-ground scene as MuJoCo receives
it, with a comment on top listing every parameter it was built from.
`models/course.xml` does the same for a terrain course.

## The big picture

```
 literature values            physical targets            MuJoCo parameters
 ─────────────────            ────────────────            ─────────────────
 Material                     Targets                     ContactMaterial
   mu_peak, crr  ──────┐        friction          ──►       friction (sliding, torsional, rolling)
   or BekkerSoil ──────┴─►      rolling_resistance          solref, solimp, condim
 (srf/materials.py,             sinkage                     (srf/contact.py)
  srf/terramechanics.py)      for one WheelContact              │
                                                                │ applied with surface priority by
           calibration.py:                                      ▼
           friction, C_rr: analytic (contact_material)       flat(...)  or  course(..., features)
           softness: bisection on measured sinkage           (srf/flat.py, srf/features.py)
           verify: sinkage, coast-down, pull test                │
                                                                 ▼
                                   scene.build_scene(surface, vehicle) ◄── vehicles.build_car(...)
                                                                 │
                                                                 ▼
                          MjModel ──► cli.py (check, view, materials, features, export)
                                  ──► traversability.py (what the car can drive over)
                                  ──► rl/ (PPO learns to stop at a goal on any surface)
```

Two rules keep this tidy:

- **Surfaces and vehicles never import each other.** A surface builder
  (`flat`, `course`) knows nothing about cars, and the car knows nothing
  about ground. Only the modules that assemble worlds know both:
  `scene.py`, `calibration.py`, `traversability.py`, and the `cli.py` and
  `export.py` front ends. That is what lets the surface library move into
  a different project (e.g. `universalcontroller`) with a different robot.
- **Every builder returns a fresh `mujoco.MjSpec`.** Specs are combined
  with `spec.attach`, which prefixes names: geoms of the ground become
  `surface/...`, the car's become `car/...`.

## Module map

| File | Holds | Key names |
|---|---|---|
| `spec.py` | the one convention every builder shares: angles in radians | `new_spec` |
| `srf/contact.py` | how a surface feels to whatever touches it | `ContactMaterial`, `SURFACE_PRIORITY` |
| `srf/materials.py` | 14 real materials and the mapping onto MuJoCo | `MATERIALS`, `TOO_SOFT`, `Material`, `Targets`, `WheelContact`, `contact_material` |
| `srf/terramechanics.py` | Bekker's model: sinkage, compaction resistance, traction of a rigid wheel | `BekkerSoil`, `DRY_SAND`, ... |
| `srf/flat.py` | an infinite plane | `flat` |
| `srf/features.py` | terrain features and the straight courses that carry them | `course`, `Step`, `Slope`, `Gap`, `Rough`, `Pothole`, `Patch` |
| `srf/noise.py`, `srf/textures.py` | procedural textures (visual only) | `fbm`, `cellular`, `APPEARANCES`, `add_look` |
| `vehicles/car.py` | a 1:10 RC car: rear drive, open differential, steering servo, sensors | `CarParams`, `build_car` |
| `scene.py` | global options (2 ms step, elliptic cones, impratio) and assembly | `build_scene`, `TIMESTEP`, `IMPRATIO` |
| `calibration.py` | literature targets → MuJoCo, plus the virtual experiments | `calibrate`, `verify`, `measure_sinkage`, `coast_down`, `pull_test`, `drop_test` |
| `traversability.py` | drive over features, find the largest one the car passes | `drive_course`, `limit`, `limits`, `SWEEPS` |
| `export.py` | write builders out as MJCF into `models/` | `render_models`, `EXAMPLE_COURSE` |
| `cli.py` | the `surfaces-rl` command | `check`, `view`, `materials`, `features`, `export`, `train`, `evaluate` |
| `rl/env.py` | the RL task: stop the car at a goal on a hidden surface | `DriveToGoal`, `Task`, `observation_labels` |
| `rl/scripted.py` | a hand-written braking controller, the baseline | `BrakingController` |
| `rl/experiments.py` | which surfaces each experiment trains and tests on | `EXPERIMENTS`, `MIXTURE`, `INTERPOLATION`, `EXTRAPOLATION` |
| `rl/train.py` | PPO training of one run, with its learning curve and settings | `train`, `PPOSettings`, `load` |
| `rl/evaluate.py` | evaluation on fixed goals; confidence intervals over runs | `evaluate`, `summarize`, `bootstrap`, `BASELINES` |
| `scripts/background_figures.py` | the Chapter 2 cart as MuJoCo shows it | — |
| `scripts/surface_figures.py` | thesis figures and `materials_table.tex` | — |
| `scripts/feature_figures.py` | terrain-feature gallery and `features_table.tex` (traversability) | — |
| `scripts/rl_figures.py` | RL figures and `rl_table.tex` | — |
| `examples/` | the small cart from thesis Chapter 2, one file per listing | `cart.xml`, `drive_cart.py`, `cart_spec.py` |

A good reading order: `srf/contact.py` → `srf/materials.py` →
`calibration.py` → `vehicles/car.py` → `scene.py` → `srf/features.py` →
`traversability.py`. Every module starts with a docstring that explains its
part in prose.

## Design decisions, and why

Each of these is a place where the obvious approach is wrong in MuJoCo. The
tests in brackets keep the decision honest.

**The surface owns the contact.** When two geoms touch, MuJoCo combines
their friction by taking the element-wise *maximum*, so a wheel with the
default friction 1.0 would grip "ice" with friction 0.05 as if it were
asphalt. Every surface geom therefore gets `priority = 1`; the higher
priority geom's parameters are used as-is. Other engines combine
differently (Bullet multiplies, PhysX averages, Drake takes the harmonic
mean, Chrono the minimum), so a friction value is only meaningful together
with this rule. [`test_scene.py::test_surface_owns_contact_friction`]

**Literature values are the source of truth, MuJoCo parameters are
derived.** A `Material` stores what was measured (`mu_peak`, `crr`, or a
`BekkerSoil`); `Material.targets(wheel)` turns that into physical targets
for one wheel; `contact_material` and `calibrate` turn targets into a
`ContactMaterial`. Nothing in the library is a hand-tuned MuJoCo number.

**Softness is calibrated per vehicle.** MuJoCo defines softness (`solref`)
in acceleration space: the same `solref` makes a 0.1 kg box and a 10 kg box
sink equally deep, while a real soil lets a heavier wheel sink deeper. So
`calibrate` finds the time constant by bisection until *this* car sinks as
deep as Bekker predicts for *its* wheel load.
[`test_materials.py::test_mujoco_softness_is_mass_independent`]

**...and per ground geometry.** MuJoCo softens each contact on its own,
and the number of contacts depends on the collision pair: a wheel gets 2
contacts on a plane, 1 on a box, 4 or more on a height field. Dry sand
calibrated on the plane sinks 20 mm on box track instead of 10. Hence
`calibrate(material, ground=course)` for soils on courses. Rigid materials
are barely affected (< 0.3 mm). [`test_features.py::test_softness_depends_on_the_ground_geometry`]

**Rolling resistance is MuJoCo's rolling friction.** With `condim = 6`, a
contact resists rolling with a torque of `friction[2] * N`, and
`friction[2]` is a length. A force `C_rr * N` at a wheel of radius `r` is a
torque `C_rr * N * r`, so `friction[2] = C_rr * r`, divided by
`sqrt(1 - (C_rr / mu)**2)`: with elliptic cones the sliding and rolling
components share one cone, and a freely rolling wheel already uses
`(C_rr / mu)**2` of it for its tangential force. With the correction every
material coasts within 1.5 % of its target (wet clay: 4.4 %).
[`test_materials.py::test_calibrated_material_hits_targets`]

**Elliptic cones and `impratio = 10`.** MuJoCo softens friction with the
same `solref` as the normal direction, so on soft ground a body creeps
sideways below `mu * N` (a 10 cm cube on dry sand slid at 0.47 instead of 0.70).
A higher impratio stiffens friction again; it requires elliptic cones,
which also approximate tyre friction better than the pyramidal default.

**Features use boxes and height fields, never an infinite plane.** A plane
would fill gaps and potholes. Boxes model flat faces exactly, so a step has
a true vertical edge. Height fields model rough ground and potholes: MuJoCo
collides them as a union of triangular prisms, so they can be concave,
whereas a mesh collides as its convex hull and would fill the hole. A
floor plane 0.5 m below the track catches anything that falls.
[`test_features.py::test_surface_heights`]

**Measured, not assumed.** Calibration verifies every material with
virtual experiments, and `traversability.limit` finds the largest feature
the car passes by driving over it. The experiments are designed against
known artefacts: the pull test uses a thin plate (a cube tips on soft
ground) and subtracts its detection latency; the coast-down starts at
1 m/s in pure rolling (faster launches lift the car on soft soil).

**Small conveniences that prevent big bugs.** `new_spec` sets radians,
because a fresh `MjSpec` reads angles in degrees and silently turns a
0.5 rad steering range into 0.5°. `build_scene` copies specs before
attaching them, because MuJoCo 3.3.7 crashes when one child spec is
attached twice. Textures come from seeded noise, so nothing is downloaded
and every machine renders the same scene.

**The RL task makes the surface matter.** Driving to a goal at full
throttle works on every surface, so it would show nothing about them. The
agent has to *stop* at the goal (`rl/env.py`), and where to start braking
depends on the ground: from 1.3 m/s the car stops in 0.24 m on dry
asphalt and about 1.3 m on ice, and dry sand slows it down by itself. The
hand-written `BrakingController` shows the trade-off: assuming asphalt it
overshoots on ice, assuming ice it is slow on asphalt.
[`test_rl_env.py::test_the_surface_changes_where_to_brake`]

**The agent is not told the surface.** The observation is the goal's
position in the car's frame and what the car's sensors measure (speed,
yaw rate, wheel speeds, steering angle, last action, last acceleration).
This makes the problem a contextual MDP whose context is hidden: the
agent must infer the ground from how the car responds, and a held-out
surface is new to it. [`test_rl_env.py::test_the_observation_hides_the_surface`]

**One compiled scene, surfaces swapped in place.** `DriveToGoal` compiles
the scene once and writes the drawn surface's `friction`, `solref`,
`solimp` and `condim` into the compiled ground geoms each episode. That
is the same simulation as compiling with the material, and costs nothing.
Given several grounds (flat, courses with features), it compiles each
once and draws one per episode too.
[`test_rl_env.py::test_swapping_the_surface_equals_compiling_it`]

**Terrain features are tested, not trained.** Every agent is tested on
each feature of `rl/experiments.py::FEATURES` on dry asphalt, sized so
that a car creeping up to it gets stuck. Agents trained on flat ground
take them at speed and pass, so no experiment trains on them;
`Experiment.train_grounds` would add them.

**Every policy drives the same goals, and runs are the unit of
statistics.** `rl/evaluate.py` draws the evaluation goals once from a
fixed seed. Differences between surfaces and between policies are then
not differences in luck. Results are means over five training runs with
95 % bootstrap confidence intervals, because RL results vary between
seeds (Henderson et al. 2018; Agarwal et al. 2021).

## Conventions

- SI units throughout; angles in radians.
- World frame: +x forward (along every course), +y left, +z up. The car
  spawns at the origin with its wheels touching z = 0.
- Timestep 2 ms, integrator `implicitfast`, elliptic cones, impratio 10
  (`scene.py`). Calibration results are only valid with these settings.
- Courses: track from x = -1 m, first feature at x = 1 m, 1 m of flat track
  between features, 2 m of run-out. Sites `feature0`, `feature1`, ... and
  `finish` mark the layout (prefixed `surface/` once in a scene).
- Car controls: `car/throttle` in [-1, 1] (torque on the rear axle), `car/steer`
  in radians (position servo). Sensors: `pos`, `quat`, `vel`, `gyro`, and
  each wheel's spin speed.

## How to ...

**Add a material.** Add a `Material` to `MATERIALS` in `srf/materials.py`:
either `mu_peak`, `mu_sliding` and `crr` from a table, or a `BekkerSoil`.
Give it a texture recipe in `srf/textures.py` (a test insists every
material has one). `uv run surfaces-rl materials` shows whether the
calibration hits its targets.

**Add a terrain feature.** Subclass `Feature` in `srf/features.py` as a
frozen dataclass with a `length` property and a `build(track, name, x0)`
method that adds geoms with `track.box`, `track.ramp` or `track.hfield`.
Keep its ends at ground level so it joins the flat track. Add a geometry
check to `test_surface_heights` and a pass/fail case to
`test_what_the_car_can_drive_over`.

**Put a calibrated material on a course.**

```python
from surfaces_rl.calibration import calibrate
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, Gap, Slope, Step, course
from surfaces_rl.vehicles import build_car

sand = calibrate(MATERIALS["dry_sand"], ground=course)  # soft: calibrate on boxes
model = build_scene(course(sand, [Step(0.02), Slope(0.2, 0.1), Gap(0.05)]), build_car()).compile()
```

**Measure what the car can drive over.**
`traversability.limit(lambda h: Step(h), 0.002, 0.05, contact)` returns the
highest step the car climbs on `contact`; `uv run surfaces-rl features`
prints the whole table for several materials.

**Use another vehicle.** Write a builder that returns a spec with its wheels
touching z = 0 and default contact priority (0). `calibration.py` and
`traversability.py` currently assume the car's actuator, sensor and wheel
names; those are the places to generalise.

**Train and evaluate an agent.** `uv sync --extra rl`, then
`uv run surfaces-rl train --experiment e2_mixture --seeds 0` trains one
run into `results/rl/e2_mixture/seed0/` (`model.zip`, `progress.csv`,
`run.json`), and `uv run surfaces-rl evaluate --experiment e2_mixture`
evaluates all trained runs and prints a table per surface.
`uv run mjpython -m surfaces_rl view --policy results/rl/e2_mixture/seed0 --material ice`
lets the agent drive.

**Add an RL experiment.** Add an `Experiment` to `EXPERIMENTS` in
`rl/experiments.py`: the surfaces it trains on, optionally named groups of
held-out test surfaces, the number of steps and seeds. The `Task` (goal
range, time limit, reward weights) is part of the experiment.

**Change a builder.** Run `uv run surfaces-rl export` afterwards, so the
XML in `models/` matches the code (a test checks it).

## Tests

`uv run pytest` takes about 7 seconds.

| File | Guards |
|---|---|
| `test_env.py` | pinned MuJoCo and NumPy versions, a working install |
| `test_car.py` | controls, sensors, steering range in radians |
| `test_scene.py` | the surface owns the contact; spawn pose; driving on asphalt vs ice |
| `test_materials.py` | Bekker by hand; every material hits its targets; known limitations stay bounded |
| `test_features.py` | feature geometry, contact ownership, what the car passes, softness vs geometry |
| `test_noise.py`, `test_textures.py` | textures are seamless, deterministic and visual only |
| `test_export.py` | `models/*.xml` match the builders and drive identically |
| `test_examples.py` | the Chapter 2 cart reaches the quoted speed; its XML and code versions build the same parts |
| `test_rl_env.py` | Gymnasium API; a swapped surface equals a compiled one; the observation hides the surface; the surface changes where to brake |
| `test_rl_training.py` | the E2 split interpolates and extrapolates; every experiment is tested on all surfaces and features; a short PPO run saves and loads; evaluation statistics |

## Known limitations

Each of these is measured, and most belong in the thesis discussion.

- **One friction coefficient.** Real tyre friction peaks at a few percent
  of slip and drops when the wheel spins; MuJoCo has one Coulomb
  coefficient. Targets use the peak, so a spinning wheel keeps 5-43 % more
  grip than in reality (`Material.mu_sliding` is stored but unused).
- **Rolling friction makes the car hop.** MuJoCo's contact model pairs
  slip with motion along the contact normal, and a rolling wheel always
  slips in the rolling direction. With `condim = 6` the car touches
  nothing on about 11 % of the time steps on a dry earth road, with
  ~0.2 mm of vertical motion; `CheckReport.airborne` reports it.
- **Rolling resistance depends on the driving state.** The cone
  correction holds for a freely rolling wheel. A wheel that also
  transmits traction uses more of the shared cone, so its rolling
  resistance drops.
- **Softness depends on the collision geometry** (see above): calibrate
  soft soils on the ground type they are driven on.
- **Bekker on small wheels.** The model was fitted on large wheels; it is
  used for the ordering and magnitude of soils, not exact values. Two
  fresh-snow soils would sink the car beyond its ground clearance and are
  kept out (`TOO_SOFT`).
- **The car has no suspension.** It stands on three wheels over a pothole
  under the fourth, so only potholes wider than its track make it drop.
- **Open question: friction on soils.** It is currently Bekker's gross
  thrust coefficient; net traction (thrust minus motion resistance) is the
  alternative (PLAN C2).
- **The agent has no memory.** Its policy is a feed-forward network of the
  current observation, which includes the last action and the
  acceleration over the last step, but nothing older. It can tell from
  spinning wheels that the ground is slippery, but it cannot accumulate
  evidence over an episode, as recurrent or history-based policies do
  (RMA, LocoFormer).
- **One task, one car.** The RL results hold for stopping the RC car at a
  goal 2-4 m ahead; they show how much the surface matters for one
  task, not for every task.

## Where the thesis uses this

- Surface characteristics and their relation to real materials:
  `srf/materials.py`, `srf/terramechanics.py`, `calibration.py`, and the
  figures and table from `scripts/surface_figures.py`.
- How a MuJoCo model is written and built, using a small cart: `examples/`,
  and the figure from `scripts/background_figures.py`.
- Terrain features and what a wheeled vehicle traverses: `srf/features.py`,
  `traversability.py`, `uv run surfaces-rl features`, and the figure and
  table from `scripts/feature_figures.py`.
- The library itself: the `srf` package and `models/*.xml`.
- RL evaluation: `rl/`, `uv run surfaces-rl train|evaluate`, and the
  figures and table from `scripts/rl_figures.py`.

## Glossary

- **condim**: number of contact dimensions: 3 = normal + sliding friction,
  4 adds torsional friction, 6 adds rolling friction.
- **solref** `(timeconst, dampratio)`: the contact behaves like a damped
  spring that removes penetration within roughly `timeconst` seconds.
  Larger = softer.
- **solimp**: how strongly the contact pushes back as a function of
  penetration depth (the "impedance" curve).
- **priority**: when two geoms with different priorities touch, the
  higher one's contact parameters are used unchanged.
- **impratio**: how much stiffer friction is than the normal direction
  (elliptic cones only).
- **height field (hfield)**: a grid of heights; collides as triangular prisms.
- **C_rr**: rolling resistance coefficient, resisting force / normal force.
- **Bekker parameters** `n, k_c, k_phi`: pressure-sinkage of a soil;
  `c, phi`: its cohesion and friction angle (shear strength).
- **Sinkage**: how deep a wheel at rest sinks into the ground.
- **Breakover angle**: the sharpest crest a vehicle passes before its
  belly touches it; for this car about 19°.
- **Episode**: one attempt at the task, from the start until the car has
  stopped at the goal, failed, or run out of time (15 s).
- **Policy**: the agent's controller, a neural network from observation to
  action (throttle, steering).
- **PPO**: proximal policy optimization, the RL algorithm used (here from
  Stable-Baselines3).
- **Seed / run**: one independent training run; its seed fixes the random
  initial network and the episodes it sees.
- **Interpolation / extrapolation**: testing on surfaces whose properties
  lie inside / outside the range of the training surfaces.
