"""surfaces_rl — surface modelling for multi-surface RL in MuJoCo.

Subpackages mirror the thesis assignment:

- `srf`      surface library (what the ground is made of and shaped like)
- `vehicles` embodiments that drive on the surfaces
- `rl`       RL evaluation: a car learns to stop at a goal on any surface

`scene.build_scene` is the single place where a surface and a vehicle are
combined into one MuJoCo model. Surfaces and vehicles never import each
other, so either side can be swapped independently (multi-embodiment).
`calibration` maps literature values onto MuJoCo parameters for a given
vehicle; `traversability` measures which terrain features it can drive
over. README.md at the repository root explains the layout and design.
"""
