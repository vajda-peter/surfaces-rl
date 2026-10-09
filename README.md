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
uv run surfaces-rl check --terrain --seconds 5  # obstacle course instead of flat ground
uv run mjpython -m surfaces_rl view       # interactive viewer (macOS needs mjpython)
uv run python -m surfaces_rl view         # interactive viewer (Linux/Windows)
uv run python -m surfaces_rl view --terrain   # drive the obstacle course yourself
```

In the viewer: **up/down** change throttle, **left/right** steer, **End** stops.

## Terrain features

`srf.terrain()` lays out a course along +x from five features, each a
dataclass with physical dimensions (`Slope`, `Steps`, `Rough`, `Hole`, `Gap`):

```python
from surfaces_rl.srf import Gap, Rough, Slope, terrain
course = terrain([Slope(angle=0.3, rise=0.15), Rough(rms_height=0.01, seed=7), Gap(width=0.08)])
```

Slopes, steps, holes and gaps are exact boxes (sharp edges); rough ground
is a Gaussian random surface on a heightfield. Every feature takes the
same `ContactMaterial` as flat ground. The defaults are sized for the car
and form a course it can cross at full throttle.

## Reading the models as XML

Models are built in Python (`MjSpec`) from named, documented parameters —
`CarParams`, `ContactMaterial`. To study what MuJoCo actually receives, the
generated MJCF is committed in `models/`:

```bash
uv run surfaces-rl export                                   # regenerate models/*.xml
uv run mjpython -m mujoco.viewer --mjcf=models/scene.xml    # open one in MuJoCo's viewer
```

Each file starts with a comment listing the parameter values it came from.
Never edit them by hand; a test fails if they fall out of sync with the code.

## Layout

```
src/surfaces_rl/
  srf/       # surface library                (Milestone M2)
  gen/       # randomised env generator       (M3)
  rl/        # evaluation harness             (M4)
  vehicles/  # embodiments driving on the surfaces
models/      # generated MJCF, for reading (see above)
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
