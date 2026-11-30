"""vehicles — embodiments that drive on `srf` surfaces.

Each builder returns a fresh `mujoco.MjSpec` whose root body sits at the
origin with its wheels touching z = 0. Vehicle geoms use the default
contact priority, so surface parameters always win (see `srf.contact`).
"""

from surfaces_rl.vehicles.car import WHEELS, CarParams, build_car

__all__ = ["WHEELS", "CarParams", "build_car"]
