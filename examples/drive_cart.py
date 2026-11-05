import mujoco

model = mujoco.MjModel.from_xml_path("cart.xml")
data = mujoco.MjData(model)
data.ctrl[0] = 1.0                 # full throttle
for _ in range(500):               # 500 steps of 2 ms
    mujoco.mj_step(model, data)
print(data.sensordata[0])          # forward speed: about 2.6 m/s
