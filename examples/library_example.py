import mujoco
from surfaces_rl.calibration import calibrate
from surfaces_rl.scene import build_scene
from surfaces_rl.srf import MATERIALS, flat
from surfaces_rl.vehicles import build_car

# literature values -> ContactMaterial
ice = calibrate(MATERIALS["ice"])
model = build_scene(flat(ice), build_car()).compile()
data = mujoco.MjData(model)
data.ctrl[model.actuator("car/throttle").id] = 1.0
for _ in range(1000):  # 1000 steps of 2 ms
    mujoco.mj_step(model, data)
print(data.sensor("car/pos").data[0])  # 0.71 m (asphalt: 2.3 m)
