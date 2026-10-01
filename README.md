# surfaces-rl

**Surface Modeling for Multi-Surface RL** — bachelor thesis, FI MUNI.

Investigates how to model surfaces in MuJoCo (friction, softness, steps, holes, gaps), packages them as a small reusable library, builds a randomised environment generator, and evaluates in a simple RL training setup.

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
uv run surfaces-rl materials              # calibrate all materials, targets vs sim
uv run mjpython -m surfaces_rl view       # interactive viewer (macOS needs mjpython)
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

## Layout

```
src/surfaces_rl/
  srf/       # surface library                (Milestone M2)
  gen/       # randomised env generator       (M3)
  rl/        # evaluation harness             (M4)
  vehicles/  # embodiments driving on the surfaces
tests/       # smoke tests, one per milestone
data/        # scratch MJCF artifacts (gitignored)
results/     # training/evaluation artifacts (gitignored)
```

## Development

```bash
uv run pytest        # run the test suite
uv run ruff check    # lint
uv add <package>     # add a dep (pinned + re-locked automatically)
```

## Sources

See `sources.md` for the thesis literature list (assignment + MuJoCo docs).
