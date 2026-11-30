"""A small (roughly 1:10 RC-scale) four-wheeled car built with MjSpec.

Layout, seen from above (+x is forward, +y is left):

        knuckle_left ── front_left      front wheels: steered, free-rolling
    chassis
        knuckle_right ── front_right

        rear_left, rear_right            rear wheels: driven, fixed direction

Controls (`data.ctrl`):
    throttle  in [-1, 1]  torque on the rear axle, scaled by max_wheel_torque
    steer     in radians  target angle of the front wheels (position servo)

The car knows nothing about surfaces. Friction and softness of the ground
contact come from the surface geom (see `srf.contact`), and the car is
placed into a world by `scene.build_scene`.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from surfaces_rl.spec import new_spec

# Two geoms collide when (a.contype & b.conaffinity) or (b.contype & a.conaffinity)
# is non-zero. Terrain keeps MuJoCo's default (1, 1). Vehicle geoms use
# contype=2, conaffinity=1: they hit terrain (1 & 1) but never each other
# (2 & 1 == 0), so wheels cannot snag on the chassis while steering.
VEHICLE_CONTYPE = 2
VEHICLE_CONAFFINITY = 1

# Wheel body/geom names in consistent order across calibration, sensors, and RL.
WHEELS: tuple[str, ...] = ("rear_left", "rear_right", "front_left", "front_right")

# MuJoCo cylinders have their axis along local z. Wheels spin about y,
# so rotate the geom by 90 degrees about x.
_Z_TO_Y = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0]


@dataclass(frozen=True)
class CarParams:
    chassis_half_size: tuple[float, float, float] = (0.2, 0.1, 0.025)  # m
    chassis_mass: float = 2.0  # kg
    wheel_radius: float = 0.05  # m
    wheel_half_width: float = 0.015  # m
    wheel_mass: float = 0.1  # kg
    wheelbase: float = 0.3  # m, front-to-rear axle distance
    track: float = 0.24  # m, left-to-right wheel distance
    max_wheel_torque: float = 0.3  # N·m per rear wheel at |throttle| = 1
    max_steer: float = 0.5  # rad
    steer_kp: float = 10.0  # N·m/rad, stiffness of the steering servo
    # Rotor inertia of the geared servo, reflected to the steering joint. Without
    # it the nearly massless knuckle overshoots its target by ~20 %.
    steer_armature: float = 0.002  # kg·m²
    drive_damping: float = 0.01  # N·m·s/rad, drivetrain losses; sets top speed
    bearing_damping: float = 0.0005  # N·m·s/rad, free-rolling front wheels


def build_car(p: CarParams = CarParams()) -> mujoco.MjSpec:
    """Return a fresh spec of the car, with its chassis at the origin.

    The chassis sits at z = wheel_radius, so the wheels touch z = 0.
    """
    spec = new_spec("car")
    hinge = mujoco.mjtJoint.mjJNT_HINGE

    chassis = spec.worldbody.add_body(name="chassis", pos=[0, 0, p.wheel_radius])
    chassis.add_freejoint(name="root")
    chassis.add_geom(
        name="chassis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=p.chassis_half_size,
        mass=p.chassis_mass,
        rgba=[0.8, 0.25, 0.2, 1],
        contype=VEHICLE_CONTYPE,
        conaffinity=VEHICLE_CONAFFINITY,
    )
    chassis.add_site(name="imu")
    _add_chase_camera(chassis)

    half_wb, half_tr = p.wheelbase / 2, p.track / 2
    for side, y in (("left", half_tr), ("right", -half_tr)):
        rear = chassis.add_body(name=f"rear_{side}", pos=[-half_wb, y, 0])
        rear.add_joint(
            name=f"rear_{side}_spin",
            type=hinge,
            axis=[0, 1, 0],
            damping=p.drive_damping,
        )
        _add_wheel_geom(rear, f"rear_{side}", p)

        # The knuckle is the part that turns when steering; the wheel spins on it.
        # It needs some mass because MuJoCo rejects massless moving bodies.
        knuckle = chassis.add_body(name=f"knuckle_{side}", pos=[half_wb, y, 0])
        knuckle.add_joint(
            name=f"steer_{side}",
            type=hinge,
            axis=[0, 0, 1],
            range=[-p.max_steer, p.max_steer],
            armature=p.steer_armature,
        )
        knuckle.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.01, 0, 0],
            mass=0.02,
            contype=0,
            conaffinity=0,
            group=3,  # hidden in the viewer by default
        )
        front = knuckle.add_body(name=f"front_{side}")
        front.add_joint(
            name=f"front_{side}_spin",
            type=hinge,
            axis=[0, 1, 0],
            damping=p.bearing_damping,
        )
        _add_wheel_geom(front, f"front_{side}", p)

    # Steering linkage: the right knuckle copies the left one's angle
    # (a real car would use Ackermann geometry; parallel steering is enough here).
    spec.add_equality(
        name="steer_link",
        type=mujoco.mjtEq.mjEQ_JOINT,
        name1="steer_right",
        name2="steer_left",
        objtype=mujoco.mjtObj.mjOBJ_JOINT,
    )

    # Open differential: one motor pushes on a tendon coupling both rear wheels,
    # so each wheel gets the same torque but they may spin at different speeds.
    axle = spec.add_tendon(name="rear_axle")
    axle.wrap_joint("rear_left_spin", 1.0)
    axle.wrap_joint("rear_right_spin", 1.0)

    throttle = spec.add_actuator(
        name="throttle",
        target="rear_axle",
        trntype=mujoco.mjtTrn.mjTRN_TENDON,
        ctrlrange=[-1, 1],
        gear=[p.max_wheel_torque, 0, 0, 0, 0, 0],
    )
    throttle.set_to_motor()

    steer = spec.add_actuator(
        name="steer",
        target="steer_left",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        ctrlrange=[-p.max_steer, p.max_steer],
    )
    steer.set_to_position(kp=p.steer_kp, dampratio=1.0)

    _add_sensors(spec)
    return spec


def _add_wheel_geom(body: mujoco.MjsBody, name: str, p: CarParams) -> None:
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[p.wheel_radius, p.wheel_half_width, 0],
        quat=_Z_TO_Y,
        mass=p.wheel_mass,
        rgba=[0.1, 0.1, 0.1, 1],
        contype=VEHICLE_CONTYPE,
        conaffinity=VEHICLE_CONAFFINITY,
    )


def _add_chase_camera(chassis: mujoco.MjsBody) -> None:
    """Camera behind and above the car that follows its position, not its heading."""
    cam = chassis.add_camera(
        name="chase", pos=[-1.0, 0, 0.5], mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
    )
    # Image x-axis points to the car's right (-y); image y-axis tilts up and back,
    # so the camera looks forward and down at the car.
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, 0.45, 0, 0.9]


def _add_sensors(spec: mujoco.MjSpec) -> None:
    """Sensors an RL observation can be built from (all read from `data.sensordata`)."""
    site = mujoco.mjtObj.mjOBJ_SITE
    s = mujoco.mjtSensor
    for name, kind in (
        ("pos", s.mjSENS_FRAMEPOS),  # world position of the chassis
        ("quat", s.mjSENS_FRAMEQUAT),  # world orientation
        ("vel", s.mjSENS_VELOCIMETER),  # linear velocity in the car's own frame
        ("gyro", s.mjSENS_GYRO),  # angular velocity in the car's own frame
    ):
        spec.add_sensor(name=name, type=kind, objtype=site, objname="imu")
    for wheel in WHEELS:
        spec.add_sensor(
            name=f"{wheel}_speed",
            type=s.mjSENS_JOINTVEL,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            objname=f"{wheel}_spin",
        )
