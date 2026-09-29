# surfaces-rl

**Surface Modeling for Multi-Surface RL** — bachelor thesis, FI MUNI.

Investigates how to model surfaces in MuJoCo (friction, softness, steps, holes, gaps), packages them as a small reusable library, builds a randomised environment generator, and evaluates in a simple RL training setup.

---

## Reproducing this repo from a clone

You need only `git` and [`uv`](https://docs.astral.sh/uv/) on your PATH.

```bash
git clone <this-repo> && cd surfaces-rl
uv sync          # creates .venv from uv.lock; installs the pinned interpreter + deps
uv run pytest    # smoke-test: should print 3 passed
```

That's it. `uv.lock` pins every transitive dependency and the Python interpreter version (3.12), so repeat runs on any machine resolve to the same environment the thesis artifacts were produced from.

> **Why Python 3.12?** MuJoCo 3.3.7 does not ship wheels for 3.14; the project interpreter is pinned in `.python-version` and `requires-python` to keep that constraint machine-enforced.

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
