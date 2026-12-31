"""Host-side helpers for building scenes: colours, colour ramps, 1-D and 2-D noise."""

from __future__ import annotations

import math

import numpy as np


F32 = np.float32


TAU = 2 * math.pi


def rgb(r, g, b):
    return np.array([r, g, b], F32) / 255


def stops(t, pts):
    """Piecewise-linear colour ramp: pts = [(position, (r, g, b)), ...]."""
    xp = np.array([p for p, _ in pts], F32)
    cols = np.array([c for _, c in pts], F32) / 255
    t = np.asarray(t, F32)
    return np.stack([np.interp(t, xp, cols[:, i]) for i in range(3)], -1).astype(F32)


def fbm1d(x, rng, octaves=5, rough=0.5):
    """1D fractal value noise in about [-1, 1], sampled at positions x."""
    x = np.asarray(x, np.float64)
    x0 = x - x.min()
    out = np.zeros_like(x0)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        xi = x0 * 2 ** o
        pts = rng.uniform(-1, 1, int(xi.max()) + 3)
        i = np.floor(xi).astype(int)
        f = xi - i
        f = f * f * (3 - 2 * f)
        out += amp * (pts[i] * (1 - f) + pts[i + 1] * f)
        norm += amp
        amp *= rough
    return (out / norm).astype(F32)


def value_noise2(rng, H, W, cells, octaves=4, rough=0.55):
    """2D fractal value noise in about [0, 1], shape (H, W), seamless left to right (so it can scroll).
    `cells`: how many noise cells span the width at the coarsest octave."""
    out = np.zeros((H, W), F32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        gw = max(2, int(cells * 2 ** o))
        gh = max(2, int(gw * H / W) + 2)
        g = rng.random((gh + 1, gw)).astype(F32)
        x = np.arange(W) * gw / W
        y = np.arange(H) * (gh - 1) / max(1, H)
        x0, y0 = x.astype(int), y.astype(int)
        fx, fy = x - x0, y - y0
        fx, fy = fx * fx * (3 - 2 * fx), (fy * fy * (3 - 2 * fy))[:, None]
        x1 = (x0 + 1) % gw
        top = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
        bot = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x1] * fx
        out += amp * (top * (1 - fy) + bot * fy)
        norm += amp
        amp *= rough
    return out / norm


def mix(a, b, k):
    """a … b for k = 0 … 1, for frozen dataclasses of numbers and tuples (Sky, Look)."""
    if k <= 0 or a is b:
        return a
    if k >= 1:
        return b
    pairs = ((getattr(a, n), getattr(b, n)) for n in a.__dataclass_fields__)     # (astuple() copies deeply: 20 times slower)
    return type(a)(*(tuple([p + (q - p) * k for p, q in zip(u, v)]) if hasattr(u, "__len__") else u + (v - u) * k
                     for u, v in pairs))
