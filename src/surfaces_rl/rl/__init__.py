"""rl — the RL evaluation of the surface library (assignment point 3).

The RC car learns to drive to a goal and stop there, on a surface drawn from
the library every episode and hidden from the agent:

- `env`          the Gymnasium environment `DriveToGoal` and its `Task`
- `scripted`     a hand-written braking controller, the baseline
- `experiments`  E1 (train on dry asphalt), E2 (train on a mixture, test on
                 held-out surfaces) and E2-all; which surfaces each uses
- `train`        PPO (Stable-Baselines3) training of one run per seed
- `evaluate`     the evaluation protocol: fixed goals, success rate, time to
                 goal and overshoot, bootstrap confidence intervals over runs

Needs the RL dependencies (`uv sync --extra rl`). Commands:
`surfaces-rl train|evaluate --experiment <name>` and
`surfaces-rl view --policy <run dir>`.
"""
