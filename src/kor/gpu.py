"""Warp building blocks shared by every kernel: colour compositing, luma, ramps, hashing, and two generic
kernels (scatter coloured points, dissolve between two frames)."""

from __future__ import annotations

import numpy as np
import warp as wp

from .util import F32


vec8 = wp.types.vector(length=8, dtype=float)


@wp.func
def comp(bg: wp.vec3, fg: wp.vec3, a: float):
    return bg + (fg - bg) * a


@wp.func
def clip3(c: wp.vec3):
    return wp.vec3(wp.clamp(c[0], 0.0, 1.0), wp.clamp(c[1], 0.0, 1.0), wp.clamp(c[2], 0.0, 1.0))


@wp.func
def luma(c: wp.vec3):
    return 0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]


@wp.func
def fmodp(x: float, m: float):
    return x - wp.floor(x / m) * m


@wp.func
def ramp(stop_x: wp.array(dtype=float), stop_c: wp.array(dtype=wp.vec3), t: float):
    """Piecewise-linear colour ramp (positions ascending)."""
    n = stop_x.shape[0]
    if t <= stop_x[0]:
        return stop_c[0]
    for k in range(n - 1):
        if t <= stop_x[k + 1]:
            f = (t - stop_x[k]) / wp.max(stop_x[k + 1] - stop_x[k], 1.0e-6)
            return stop_c[k] + (stop_c[k + 1] - stop_c[k]) * f
    return stop_c[n - 1]


@wp.func
def hash01(i: int, j: int, s: int):
    h = (i * 73856093) ^ (j * 19349663) ^ (s * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return float((h ^ (h >> 16)) & 65535) / 65535.0


def vec3s(a):
    return wp.array(np.ascontiguousarray(a, F32).reshape(-1, 3), dtype=wp.vec3)


@wp.kernel
def k_dots(out: wp.array2d(dtype=wp.vec3), ys: wp.array(dtype=wp.int32), xs: wp.array(dtype=wp.int32),
           cs: wp.array(dtype=wp.vec3), H: int, W: int):
    k = wp.tid()
    y = ys[k]
    x = xs[k]
    if y >= 0 and y < H and x >= 0 and x < W:
        out[y, x] = cs[k]


@wp.kernel
def k_dissolve(dst: wp.array2d(dtype=wp.vec3), old: wp.array2d(dtype=wp.vec3), p: float, seed: int):
    i, j = wp.tid()
    if hash01(i // 4, j // 2, seed) >= p:                 # cell-sized grains
        dst[i, j] = old[i, j]
