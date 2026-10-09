"""Traversable terrain features: slopes, steps, rough ground, holes and gaps.

A plane collides as if it were infinite, so it cannot have a hole in it.
Terrain is therefore built from solid boxes whose top face is the ground,
and every feature is one *segment* of a course along +x:

    lead-in | feature | feature | ... | run-out        (top face z = 0 at
    x = 0                                               every segment joint)

Each segment starts and ends at ground level z = 0 and spans the full
course width in y, so features chain in any order.

Geometry choices:
- Slopes, steps, holes and gaps are exact boxes. Their edges stay sharp,
  which matters: whether a wheel can climb a step depends on the edge.
- Rough ground is a heightfield (`hfield`), the only MuJoCo geom that can
  hold an arbitrary elevation map. MuJoCo interpolates linearly between
  grid points, so the grid spacing must be well below the wheel radius.

The default dimensions are sized for the 1:10 car in `vehicles.car`
(wheel radius 5 cm, ground clearance 2.5 cm), so the default course is
traversable at full throttle. Every contact parameter comes from the
`ContactMaterial` passed in; the geometry here knows nothing about it.

Reference: MuJoCo docs, XML reference -> asset/hfield and body/geom.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from surfaces_rl.spec import new_spec
from surfaces_rl.srf.contact import ContactMaterial

SLAB_THICKNESS = 0.1  # m, depth of the solid ground below z = 0
RGB = (0.45, 0.42, 0.38)


@dataclass(frozen=True)
class Slope:
    """Ramp up to a plateau, then down again (a trapezoidal hill)."""

    angle: float = np.radians(15)  # rad, incline of both ramps
    rise: float = 0.1  # m, plateau height
    plateau: float = 0.5  # m, plateau length

    @property
    def run(self) -> float:
        """Horizontal length of one ramp."""
        return self.rise / np.tan(self.angle)

    @property
    def length(self) -> float:
        return 2 * self.run + self.plateau

    def build(self, t: "_Builder", x0: float) -> None:
        t.slab("base", x0, x0 + self.length)
        t.ramp("up", (x0, 0.0), (x0 + self.run, self.rise))
        t.box("plateau", x0 + self.run, x0 + self.run + self.plateau, 0.0, self.rise)
        t.ramp(
            "down", (x0 + self.length - self.run, self.rise), (x0 + self.length, 0.0)
        )


@dataclass(frozen=True)
class Steps:
    """A staircase of `count` steps up, a landing, and the same steps down."""

    rise: float = 0.02  # m, height of one step
    tread: float = 0.15  # m, depth of one step
    count: int = 3
    landing: float = 0.3  # m

    @property
    def length(self) -> float:
        return 2 * self.count * self.tread + self.landing

    def build(self, t: "_Builder", x0: float) -> None:
        t.slab("base", x0, x0 + self.length)
        # Nested boxes: step k spans from the k-th riser up to the k-th riser
        # down, so each step is one exact box with sharp edges.
        for k in range(1, self.count + 1):
            inset = k * self.tread
            t.box(f"step{k}", x0 + inset, x0 + self.length - inset, 0.0, k * self.rise)


@dataclass(frozen=True)
class Rough:
    """Random rough ground: a Gaussian random surface on a heightfield.

    Heights are white noise smoothed with a Gaussian kernel of width
    `correlation_length`, then scaled to the requested RMS height. Both ends
    fade to z = 0 over `fade` so the patch joins flat neighbours seamlessly.
    """

    rms_height: float = 0.008  # m, standard deviation of the elevation
    correlation_length: float = 0.1  # m, typical bump width
    patch_length: float = 1.5  # m, including the fades
    fade: float = 0.2  # m, at each end
    grid: float = 0.01  # m, heightfield spacing (wheel radius is 5 cm)
    seed: int = 0

    @property
    def length(self) -> float:
        return self.patch_length

    def heights(self, width: float) -> np.ndarray:
        """Elevation grid in metres, shape (rows along y, cols along x)."""
        ncol = round(self.patch_length / self.grid) + 1
        nrow = round(width / self.grid) + 1
        rng = np.random.default_rng(self.seed)
        noise = rng.standard_normal((nrow, ncol))
        # Smooth by multiplying with a Gaussian in the frequency domain.
        ky = np.fft.fftfreq(nrow, d=self.grid)[:, None]
        kx = np.fft.fftfreq(ncol, d=self.grid)[None, :]
        sigma = self.correlation_length / 2
        kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (kx**2 + ky**2))
        z = np.real(np.fft.ifft2(np.fft.fft2(noise) * kernel))
        z *= self.rms_height / z.std()
        x = np.linspace(0, self.patch_length, ncol)
        edge = np.minimum(x, self.patch_length - x) / self.fade
        window = np.where(edge < 1, 0.5 - 0.5 * np.cos(np.pi * np.clip(edge, 0, 1)), 1)
        return z * window[None, :]

    def build(self, t: "_Builder", x0: float) -> None:
        t.hfield("rough", x0, self.length, self.heights(t.width))


@dataclass(frozen=True)
class Hole:
    """A rectangular pothole in one wheel's path; the rest of the floor stays."""

    size: tuple[float, float] = (0.08, 0.1)  # m, (along x, along y)
    depth: float = 0.03  # m
    y: float = 0.12  # m, centre offset; 0.12 = left wheel of the default car
    margin: float = 0.3  # m, flat floor before and after the hole

    @property
    def length(self) -> float:
        return 2 * self.margin + self.size[0]

    def build(self, t: "_Builder", x0: float) -> None:
        ax, bx = x0 + self.margin, x0 + self.margin + self.size[0]
        ay, by = self.y - self.size[1] / 2, self.y + self.size[1] / 2
        w = t.width / 2
        t.slab("before", x0, ax)
        t.slab("after", bx, x0 + self.length)
        t.slab("right", ax, bx, -w, ay)
        t.slab("left", ax, bx, by, w)
        t.slab("bottom", ax, bx, ay, by, top=-self.depth)


@dataclass(frozen=True)
class Gap:
    """A trench across the full width of the course."""

    width: float = 0.06  # m, along x
    depth: float = 0.1  # m
    margin: float = 0.3  # m, flat floor before and after the gap

    @property
    def length(self) -> float:
        return 2 * self.margin + self.width

    def build(self, t: "_Builder", x0: float) -> None:
        a, b = x0 + self.margin, x0 + self.margin + self.width
        t.slab("before", x0, a)
        t.slab("after", b, x0 + self.length)
        t.slab("bottom", a, b, top=-self.depth)


Feature = Slope | Steps | Rough | Hole | Gap


def terrain(
    features: list[Feature] | None = None,
    material: ContactMaterial = ContactMaterial(),
    width: float = 1.0,
    lead_in: float = 1.0,
    run_out: float = 1.0,
) -> mujoco.MjSpec:
    """Return a spec with a course of `features` laid out along +x.

    The course starts at x = -lead_in, so a vehicle spawned at the origin
    sits on flat ground. `features=None` gives one of each kind.
    """
    if features is None:
        features = [Slope(), Steps(), Rough(), Hole(), Gap()]
    t = _Builder(new_spec("terrain"), material, width)
    t.slab("lead_in", -lead_in, 0.0)
    x = 0.0
    for i, feature in enumerate(features):
        t.prefix = f"{i}_{type(feature).__name__.lower()}_"
        feature.build(t, x)
        x += feature.length
    t.prefix = ""
    t.slab("run_out", x, x + run_out)
    return t.spec


def course_length(features: list[Feature]) -> float:
    """Length of the features alone, i.e. where the run-out starts."""
    return sum(f.length for f in features)


class _Builder:
    """Adds named, material-carrying ground geoms to a spec's worldbody."""

    def __init__(self, spec: mujoco.MjSpec, material: ContactMaterial, width: float):
        self.spec, self.material, self.width = spec, material, width
        self.prefix = ""
        mat = spec.add_material(name="terrain", rgba=[*RGB, 1])
        self._mat = mat.name

    def _geom(self, name: str, **kwargs) -> mujoco.MjsGeom:
        geom = self.spec.worldbody.add_geom(
            name=self.prefix + name, material=self._mat, **kwargs
        )
        self.material.apply(geom)
        return geom

    def box(
        self,
        name: str,
        x0: float,
        x1: float,
        bottom: float,
        top: float,
        y0: float | None = None,
        y1: float | None = None,
    ) -> None:
        """Axis-aligned box between the given x, y and z bounds."""
        y0 = -self.width / 2 if y0 is None else y0
        y1 = self.width / 2 if y1 is None else y1
        self._geom(
            name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[(x1 - x0) / 2, (y1 - y0) / 2, (top - bottom) / 2],
            pos=[(x0 + x1) / 2, (y0 + y1) / 2, (bottom + top) / 2],
        )

    def slab(
        self,
        name: str,
        x0: float,
        x1: float,
        y0: float | None = None,
        y1: float | None = None,
        top: float = 0.0,
    ) -> None:
        """Solid ground of SLAB_THICKNESS whose top face is at `top`."""
        self.box(name, x0, x1, top - SLAB_THICKNESS, top, y0, y1)

    def ramp(self, name: str, a: tuple[float, float], b: tuple[float, float]) -> None:
        """Tilted slab whose top face runs from (x, z) = a to b."""
        (xa, za), (xb, zb) = a, b
        theta = np.arctan2(zb - za, xb - xa)
        half_len = np.hypot(xb - xa, zb - za) / 2
        # Push the centre half a thickness below the top face, along its normal.
        normal = np.array([-np.sin(theta), 0.0, np.cos(theta)])
        centre = np.array([(xa + xb) / 2, 0.0, (za + zb) / 2])
        centre -= normal * SLAB_THICKNESS / 2
        # A rotation by -theta about y tilts the box's +x axis up by theta.
        self._geom(
            name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_len, self.width / 2, SLAB_THICKNESS / 2],
            pos=centre,
            quat=[np.cos(-theta / 2), 0.0, np.sin(-theta / 2), 0.0],
        )

    def hfield(self, name: str, x0: float, length: float, z: np.ndarray) -> None:
        """Heightfield patch over [x0, x0 + length] with elevations `z` (rows = y)."""
        nrow, ncol = z.shape
        lo, hi = float(z.min()), float(z.max())
        span = max(hi - lo, 1e-6)
        # MuJoCo stores elevation in [0, 1] and scales it by size[2]; the geom
        # sits at z = lo so that normalised 0 maps back to metres exactly.
        self.spec.add_hfield(
            name=self.prefix + name,
            size=[length / 2, self.width / 2, span, SLAB_THICKNESS],
            nrow=nrow,
            ncol=ncol,
            userdata=((z - lo) / span).ravel().tolist(),
        )
        self._geom(
            name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=self.prefix + name,
            pos=[x0 + length / 2, 0.0, lo],
        )
