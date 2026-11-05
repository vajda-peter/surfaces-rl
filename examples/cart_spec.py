import mujoco

spec = mujoco.MjSpec()
spec.compiler.degree = False           # read angles as radians
chassis = spec.worldbody.add_body(name="chassis", pos=[0, 0, 0.05])
chassis.add_freejoint(name="root")
chassis.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[0.2, 0.1, 0.025], mass=2)
for name, x in [("rear", -0.15), ("front", 0.15)]:
    wheel = chassis.add_body(name=name, pos=[x, 0, 0])
    wheel.add_joint(name=name + "_spin", axis=[0, 1, 0],
                    type=mujoco.mjtJoint.mjJNT_HINGE)
    wheel.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, mass=0.1,
                   size=[0.05, 0.12, 0], quat=[0.7071, 0.7071, 0, 0])
model = spec.compile()
