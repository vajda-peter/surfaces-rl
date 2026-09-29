"""surfaces_rl — surface modelling for multi-surface RL in MuJoCo.

Subpackages mirror the thesis assignment:

- `srf`      surface library (what the ground is made of and shaped like)
- `gen`      randomised environment generator
- `rl`       RL evaluation harness
- `vehicles` embodiments that drive on the surfaces

`scene.build_scene` is the single place where a surface and a vehicle are
combined into one MuJoCo model. Surfaces and vehicles never import each
other, so either side can be swapped independently (multi-embodiment).
"""
