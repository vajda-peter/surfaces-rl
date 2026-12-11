"""The two-million-step follow-up to E2: does more training reach ice?

    uv run --extra rl python scripts/rl_followup.py

Trains E2 seed 0, the first of its runs that never stops on ice, for twice
the usual steps and evaluates it in all test conditions. Writes the run to
results/rl/followup/e2_mixture_2M_seed0/, beside the main runs, so the
seed-0 run of E2 itself stays as it is. Takes about 20 minutes.
"""

import argparse
from pathlib import Path

from surfaces_rl.rl.evaluate import evaluate_run, metrics
from surfaces_rl.rl.experiments import EXPERIMENTS, RESULTS
from surfaces_rl.rl.train import train

EXPERIMENT, SEED, STEPS = "e2_mixture", 0, 2_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS / "followup" / f"{EXPERIMENT}_2M_seed{SEED}",
        help="run directory to write",
    )
    run_dir = parser.parse_args().out
    train(EXPERIMENTS[EXPERIMENT], SEED, run_dir=run_dir, steps=STEPS)
    episodes = [e for e in evaluate_run(run_dir, EXPERIMENT) if e.ground == "flat"]
    for surface in EXPERIMENTS[EXPERIMENT].test:
        rate = metrics([e for e in episodes if e.surface == surface])["success"]
        print(f"  {surface:14s} {100 * rate:5.0f} % success")


if __name__ == "__main__":
    main()
