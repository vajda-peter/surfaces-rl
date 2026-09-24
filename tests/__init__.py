"""Smoke tests — one per milestone:
- `tests/test_env.py`      proves the reproducible env is sane (M0, now)
- `tests/test_surfaces.py` every srf surface compiles and steps (M2)
- `tests/test_gen.py`      same seed → byte-identical MJCF (M3)
- `tests/test_rl.py`       wrapper/step/eval reproducibility (M4)
"""
