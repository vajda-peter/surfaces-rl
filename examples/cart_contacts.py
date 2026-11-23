import mujoco

model = mujoco.MjModel.from_xml_path("cart.xml")
data = mujoco.MjData(model)
for _ in range(500):               # one second: the cart settles
    mujoco.mj_step(model, data)
for c in data.contact[:data.ncon]:
    x, y = c.pos[:2]               # where the two geoms touch
    normal = c.frame[:3]           # the direction of the contact
    print(f"{x:+.2f} {y:+.2f} {normal} {1000 * c.dist:.2f} mm")
# -0.15 +0.12 [0. 0. 1.] -0.20 mm     rear wheel, left edge
# -0.15 -0.12 [0. 0. 1.] -0.20 mm     rear wheel, right edge
# +0.15 +0.12 [0. 0. 1.] -0.20 mm     front wheel, left edge
# +0.15 -0.12 [0. 0. 1.] -0.20 mm     front wheel, right edge
