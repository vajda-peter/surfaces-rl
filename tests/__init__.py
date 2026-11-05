"""Test suite; run with `uv run pytest` (a few seconds).

test_env.py        pinned versions and a working MuJoCo install
test_car.py        the car on its own: controls, sensors, angles in radians
test_scene.py      surface + car: who owns the contact, spawn pose, driving
test_materials.py  literature targets, calibration, known limitations
test_features.py   terrain features: geometry, contact, what the car drives over
test_noise.py      procedural noise behind the textures
test_textures.py   every material has a deterministic look
test_export.py     models/*.xml match the Python builders
test_examples.py   the small cart of thesis Chapter 2 does what the text says
test_rl_env.py     the RL task: Gymnasium API, surface swap, hidden surface
test_rl_training.py  experiment split, PPO pipeline, evaluation statistics
"""
