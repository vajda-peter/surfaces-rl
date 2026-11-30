"""Tileable procedural noise for surface textures.

Two classic building blocks of procedural texturing, both made periodic so a
texture tiles across the ground without visible seams:

value noise / fBm
    Random values on a coarse lattice, smoothly interpolated, summed over
    several octaves of increasing frequency and decreasing amplitude
    ("fractional Brownian motion"). The lattice-noise-plus-octaves idea goes
    back to Perlin, "An image synthesizer", SIGGRAPH 1985.
cellular noise
    Distance from each pixel to the nearest (F1) and second-nearest (F2) of a
    set of jittered feature points, after Worley, "A cellular texture basis
    function", SIGGRAPH 1996. F1 gives stones and cells, F2 - F1 gives cracks
    and gaps between them.

All functions return float arrays in [0, 1] of shape (size, size) and are
deterministic for a given `numpy.random.Generator`.
"""

import numpy as np


def smoothstep(t: np.ndarray) -> np.ndarray:
    """Cubic Hermite interpolation 3t^2 - 2t^3 on [0, 1] with zero slope at the ends."""
    return t * t * (3 - 2 * t)


def value_noise(rng: np.random.Generator, size: int, cells: int) -> np.ndarray:
    """One octave: a `cells` x `cells` periodic lattice upsampled to `size`."""
    lattice = rng.random((cells, cells))
    coord = np.arange(size) * cells / size
    i0 = np.floor(coord).astype(int)
    i1 = (i0 + 1) % cells  # wrap around: this is what makes it tile
    t = smoothstep(coord - i0)
    rows0 = lattice[i0][:, i0] * (1 - t)[None, :] + lattice[i0][:, i1] * t[None, :]
    rows1 = lattice[i1][:, i0] * (1 - t)[None, :] + lattice[i1][:, i1] * t[None, :]
    return rows0 * (1 - t)[:, None] + rows1 * t[:, None]


def fbm(
    rng: np.random.Generator,
    size: int,
    cells: int = 4,
    octaves: int = 5,
    persistence: float = 0.5,
) -> np.ndarray:
    """Fractal sum of value-noise octaves, normalised to [0, 1]."""
    total = np.zeros((size, size))
    amplitude = 1.0
    for octave in range(octaves):
        c = cells * 2**octave
        if c > size:
            break
        total += amplitude * value_noise(rng, size, c)
        amplitude *= persistence
    return _normalise(total)


def cellular(
    rng: np.random.Generator, size: int, cells: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Periodic Worley noise with one jittered feature point per grid cell.

    Returns (f1, f2, cell_id): distances to the nearest and second-nearest
    feature point in units of the cell size, and an integer id of the nearest
    point, useful to give every stone or cell its own shade.
    """
    points = rng.random((cells, cells, 2))  # offset of the point inside its cell
    coord = (np.arange(size) + 0.5) * cells / size
    y, x = np.meshgrid(coord, coord, indexing="ij")
    cy, cx = np.floor(y).astype(int), np.floor(x).astype(int)
    f1 = np.full((size, size), np.inf)
    f2 = np.full((size, size), np.inf)
    cell_id = np.zeros((size, size), dtype=int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny, nx = cy + dy, cx + dx
            py = ny + points[ny % cells, nx % cells, 0]
            px = nx + points[ny % cells, nx % cells, 1]
            d = np.hypot(py - y, px - x)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            cell_id = np.where(closer, (ny % cells) * cells + nx % cells, cell_id)
            f1 = np.where(closer, d, f1)
    return f1, f2, cell_id


def _normalise(a: np.ndarray) -> np.ndarray:
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
