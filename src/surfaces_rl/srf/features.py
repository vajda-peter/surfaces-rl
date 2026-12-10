"""Terrain features, and the straight courses that carry them.

A course is a straight track along +x. The vehicle spawns at the origin on
flat track. The features follow in order with flat track between them, and
the track ends with a flat run-out. Every piece of track carries a
`ContactMaterial` with surface priority, exactly like `flat`, so grip and
softness always come from the surface and never from the vehicle.

Each feature's representation follows from how MuJoCo collides geometry:

- Boxes for everything with flat faces: flat track, steps, slope ramps and
  the two edges of a gap. Boxes are exact, so a step keeps a vertical face.
- Height fields for rough ground and potholes. MuJoCo collides a height
  field as a union of triangular prisms, so it may be concave. A mesh would
  collide as its convex hull and fill the pothole in.
- No infinite plane under the track, because it would fill gaps and
  potholes. A floor plane FLOOR_DEPTH below catches a vehicle that falls.

Softness caveat. MuJoCo softens each contact on its own, and a wheel gets 2
contacts on a plane, 1 on a box and 4 or more on a height field (more on a
finer grid and the deeper the wheel sinks). A `solref` calibrated on `flat`
therefore sinks deeper on boxes (dry sand: 20 mm instead of 10) and less
deep on height fields (1.7 mm with the box calibration). In depth, rigid
materials barely notice (< 0.3 mm). For soft soils, calibrate on the
geometry you drive on: `calibrate(material, ground=course)` for boxes.
A height field also changes the rolling resistance (box-calibrated dry
sand coasts with 0.32 instead of 0.24 on a 2 cm grid, dry asphalt with
0.019 instead of 0.015), so for a soil on rough ground calibrate both on
a `level_hfield` of the same grid:
`calibrate(material, ground=level_hfield, fit_rolling=True)`. On the 1 cm
grid of a pothole that fails: a wheel in dry sand reaches MuJoCo's cap of
50 contacts per geom pair, and `calibrate` refuses.

Sizes are in metres, and features know nothing about the vehicle. What a
vehicle can drive over is measured in `surfaces_rl.traversability`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np

from surfaces_rl.spec import new_spec
from surfaces_rl.srf.contact import ContactMaterial
from surfaces_rl.srf.noise import fbm, smoothstep
from surfaces_rl.srf.textures import Appearance, add_look

THICKNESS = 0.1  # m; track pieces and height-field bases reach this far down
FLOOR_DEPTH = 0.5  # m below the track; catches a vehicle that falls off
SITE_GROUP = 3  # markers hidden in the viewer by default


@dataclass(frozen=True)
class Feature:
    """Something on the track. Subclasses define `length` and `build`.

    material, appearance: override the course's for this feature only,
        e.g. an ice patch or a sand-filled pothole.
    """

    material: ContactMaterial | None = field(default=None, kw_only=True)
    appearance: Appearance | None = field(default=None, kw_only=True)

    @property
    def length(self) -> float:
        """Extent along the track (m)."""
        raise NotImplementedError

    def build(self, track: "_Track", name: str, x0: float) -> None:
        """Add the feature's geoms between x0 and x0 + length."""
        raise NotImplementedError


@dataclass(frozen=True)
class Step(Feature):
    """A raised platform: step up by `height`, `run` m on top, step down.

    A negative height makes a sunken section: step down, then back up.
    """

    height: float = 0.01  # m
    run: float = 0.5  # m

    @property
    def length(self) -> float:
        return self.run

    def build(self, track: "_Track", name: str, x0: float) -> None:
        track.box(name, x0, x0 + self.run, self.height, self)


@dataclass(frozen=True)
class Slope(Feature):
    """A hill with straight flanks: ramp up at `angle`, `top` m flat, ramp down."""

    angle: float = 0.15  # rad, about 8.6 degrees
    height: float = 0.05  # m
    top: float = 0.5  # m

    def __post_init__(self) -> None:
        if not 0 < self.angle <= math.pi / 3:
            raise ValueError(f"angle must be in (0, 60 deg], got {self.angle} rad")

    @property
    def ramp(self) -> float:
        """Horizontal length of each flank (m)."""
        return self.height / math.tan(self.angle)

    @property
    def length(self) -> float:
        return 2 * self.ramp + self.top

    def build(self, track: "_Track", name: str, x0: float) -> None:
        up_end = x0 + self.ramp
        down_start = up_end + self.top
        track.ramp(f"{name}_up", x0, up_end, 0.0, self.height, self)
        track.box(f"{name}_top", up_end, down_start, self.height, self)
        track.ramp(f"{name}_down", down_start, x0 + self.length, self.height, 0.0, self)


@dataclass(frozen=True)
class Gap(Feature):
    """A break in the track, `width` m long, with nothing below but the floor."""

    width: float = 0.05  # m

    @property
    def length(self) -> float:
        return self.width

    def build(self, track: "_Track", name: str, x0: float) -> None:
        pass  # the track simply stops; the neighbouring boxes form its edges


@dataclass(frozen=True)
class Rough(Feature):
    """A stretch of rough ground: fractal noise in a height field.

    height: peak-to-valley range of the noise over the whole stretch (m),
        centred on ground level. A wheel's path usually sees less of it.
    wavelength: size of the largest bumps (m). The noise fades to ground
        level over one wavelength at both ends, so there is no step where
        the stretch meets flat track.
    """

    height: float = 0.02  # m
    run: float = 2.0  # m
    wavelength: float = 0.25  # m
    seed: int = 0
    cell: float = 0.02  # m, height-field resolution

    @property
    def length(self) -> float:
        return self.run

    def build(self, track: "_Track", name: str, x0: float) -> None:
        ncol = round(self.run / self.cell) + 1
        nrow = round(track.width / self.cell) + 1
        size = max(nrow, ncol)
        cells = max(1, round(size * self.cell / self.wavelength))
        noise = fbm(np.random.default_rng(self.seed), size, cells=cells)
        x = np.linspace(0.0, self.run, ncol)
        fade = smoothstep(
            np.clip(np.minimum(x, self.run - x) / self.wavelength, 0.0, 1.0)
        )
        heights = self.height * (noise[:nrow, :ncol] - 0.5) * fade[None, :]
        track.hfield(name, x0, self.run, heights, self)


@dataclass(frozen=True)
class Pothole(Feature):
    """A round hole with a flat bottom and steep walls.

    y: lateral position of the centre (m, +y is left of the direction of
        travel). A hole narrower than a car's track and centred at y = 0
        passes between its wheels. A vehicle without suspension also stands
        on three wheels over a hole under the fourth; only a hole wider
        than its track makes it drop.
    """

    depth: float = 0.03  # m
    diameter: float = 0.2  # m
    y: float = 0.0  # m
    cell: float = 0.01  # m, height-field resolution

    @property
    def length(self) -> float:
        return self.diameter + 4 * self.cell  # two cells of flat rim each side

    def build(self, track: "_Track", name: str, x0: float) -> None:
        ncol = round(self.length / self.cell) + 1
        nrow = round(track.width / self.cell) + 1
        x = np.linspace(0.0, self.length, ncol) - self.length / 2
        y = np.linspace(-track.width / 2, track.width / 2, nrow) - self.y
        inside = np.hypot(x[None, :], y[:, None]) <= self.diameter / 2
        heights = np.where(inside, -self.depth, 0.0)
        track.hfield(name, x0, self.length, heights, self)


@dataclass(frozen=True)
class Patch(Feature):
    """Flat track of another material, e.g. `Patch(1.0, material=ice)`."""

    run: float = 1.0  # m

    @property
    def length(self) -> float:
        return self.run

    def build(self, track: "_Track", name: str, x0: float) -> None:
        track.box(name, x0, x0 + self.run, 0.0, self)


class _Track:
    """Adds track pieces to a course spec; features build themselves with it."""

    def __init__(
        self,
        spec: mujoco.MjSpec,
        width: float,
        material: ContactMaterial,
        appearance: Appearance | None,
    ) -> None:
        self.spec, self.width = spec, width
        self.material, self.appearance = material, appearance
        self._looks: dict[str, str] = {}

    def box(
        self, name: str, x0: float, x1: float, top: float, feature: Feature | None
    ) -> None:
        """Track over [x0, x1] whose top face is at height `top`."""
        bottom = min(top, 0.0) - THICKNESS
        geom = self.spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[(x1 - x0) / 2, self.width / 2, (top - bottom) / 2],
            pos=[(x0 + x1) / 2, 0, (top + bottom) / 2],
        )
        self._finish(geom, feature)

    def ramp(
        self,
        name: str,
        x0: float,
        x1: float,
        z0: float,
        z1: float,
        feature: Feature | None,
    ) -> None:
        """A tilted box whose top face runs from (x0, z0) to (x1, z1)."""
        pitch = math.atan2(z1 - z0, x1 - x0)
        # Rotating about -y by `pitch` tilts the box's x axis up the slope and
        # its z axis to the slope normal (-sin, 0, cos). The box centre lies
        # half a thickness below the middle of the top face.
        nx, nz = -math.sin(pitch), math.cos(pitch)
        geom = self.spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[math.hypot(x1 - x0, z1 - z0) / 2, self.width / 2, THICKNESS / 2],
            pos=[
                (x0 + x1) / 2 - nx * THICKNESS / 2,
                0,
                (z0 + z1) / 2 - nz * THICKNESS / 2,
            ],
            quat=[math.cos(pitch / 2), 0, -math.sin(pitch / 2), 0],
        )
        self._finish(geom, feature)

    def hfield(
        self,
        name: str,
        x0: float,
        length: float,
        heights: np.ndarray,
        feature: Feature | None,
    ) -> None:
        """Height field over [x0, x0 + length]; heights in m above ground level.

        heights[row, col]: rows run along y (row 0 at -y), columns along x.
        MuJoCo stores elevations normalised to [0, 1] above the geom, so the
        geom sits at the lowest height and the elevation range is the span.
        """
        low, high = float(heights.min()), float(heights.max())
        span = max(high - low, 1e-6)
        nrow, ncol = heights.shape
        hfield = self.spec.add_hfield(name=name)
        hfield.size = [length / 2, self.width / 2, span, THICKNESS]
        hfield.nrow, hfield.ncol = nrow, ncol
        hfield.userdata = ((heights - low) / span).ravel().tolist()
        geom = self.spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=name,
            pos=[x0 + length / 2, 0, low],
        )
        self._finish(geom, feature)

    def _finish(self, geom: mujoco.MjsGeom, feature: Feature | None) -> None:
        material, appearance = self.material, self.appearance
        if feature is not None and feature.material is not None:
            material = feature.material
        if feature is not None and feature.appearance is not None:
            appearance = feature.appearance
        geom.material = self._look(appearance)
        material.apply(geom)

    def _look(self, appearance: Appearance | None) -> str:
        key = "plain" if appearance is None else appearance.texture
        if key not in self._looks:
            self._looks[key] = add_look(self.spec, f"look_{key}", appearance)
        return self._looks[key]


def course(
    material: ContactMaterial = ContactMaterial(),
    features: Sequence[Feature] = (),
    *,
    width: float = 2.0,
    start: float = -1.0,
    first: float = 1.0,
    spacing: float = 1.0,
    finish: float = 2.0,
    appearance: Appearance | None = None,
) -> mujoco.MjSpec:
    """A straight track along +x carrying `features` in order.

    Flat track runs from x = `start` to the first feature at x = `first`,
    `spacing` m of flat track separate consecutive features, and `finish` m
    of flat track end the course. Sites mark where feature i starts
    ("feature0", "feature1", ...) and where the track ends ("finish"), e.g.
    as goals for the RL side. Geoms are named after their kind and index
    ("step0", "slope1_up", "flat2").

    `course` doubles as a ground builder for calibration: without features
    it is a flat box track, so `calibrate(material, ground=course)` tunes
    softness for box geometry.
    """
    spec = new_spec("course")
    track = _Track(spec, width, material, appearance)
    # (geom name, feature or None for flat track, length along x)
    pieces: list[tuple[str, Feature | None, float]] = [("flat0", None, first - start)]
    for i, feature in enumerate(features):
        pieces.append((f"{type(feature).__name__.lower()}{i}", feature, feature.length))
        pieces.append((f"flat{i + 1}", None, spacing))
    if features:
        pieces[-1] = (pieces[-1][0], None, finish)
    else:
        pieces[0] = ("flat0", None, first - start + finish)

    x, index = start, 0
    for name, feature, length in pieces:
        if feature is None:
            track.box(name, x, x + length, 0.0, None)
        else:
            spec.worldbody.add_site(
                name=f"feature{index}", pos=[x, 0, 0], group=SITE_GROUP
            )
            feature.build(track, name, x)
            index += 1
        x += length
    spec.worldbody.add_site(name="finish", pos=[x, 0, 0], group=SITE_GROUP)

    floor = spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 1],
        pos=[0, 0, -FLOOR_DEPTH],
        rgba=[0.15, 0.15, 0.17, 1],
    )
    ContactMaterial().apply(floor)
    return spec


def level_hfield(
    material: ContactMaterial = ContactMaterial(), cell: float = 0.02
) -> mujoco.MjSpec:
    """A course whose first 2 m around the origin are a level height field.

    A ground builder for calibrating soils on height-field geometry: the
    vehicle spawns at the origin on the height field, with room to coast.
    `cell` is the grid of the height field; the default matches `Rough`.
    """
    return course(
        material, [Rough(height=0.0, run=4.0, cell=cell)], start=-3.0, first=-2.0
    )
