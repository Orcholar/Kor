"""What a pixel of the scene *is*, before any light falls on it: the buffers every pass of a `Stage` shares.

Sprites, backdrops and particles write surfaces here; kor.light turns emission and solidity into light; kor.finish puts
them together at the window's size. All colours are linear light (to_linear()), and may exceed 1 where things glow.
Canvas pixels, y down, row first: array[y, x]."""

from __future__ import annotations

import numpy as np
import warp as wp

from .launch import launch
from .util import F32


def to_linear(c):
    """sRGB 0 … 1 (as drawn, as in a PNG) → linear light. numpy in, float32 out."""
    c = np.asarray(c, F32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(F32)


def to_srgb(c):
    c = np.clip(np.asarray(c, F32), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055).astype(F32)


@wp.func
def encode_srgb(c: wp.vec3):
    """to_srgb() in a kernel."""
    return wp.vec3(encode1(c[0]), encode1(c[1]), encode1(c[2]))


@wp.func
def encode1(v: float):
    if v <= 0.0031308:
        return wp.max(v, 0.0) * 12.92
    return 1.055 * wp.pow(v, 1.0 / 2.4) - 0.055


@wp.func
def to_linear1(v: float):
    """to_linear() of one channel, in a kernel."""
    if v <= 0.04045:
        return wp.max(v, 0.0) / 12.92
    return wp.pow((v + 0.055) / 1.055, 2.4)


@wp.struct
class Surface:
    """The buffers as one kernel argument."""
    albedo: wp.array2d(dtype=wp.vec3)    # the colour it was drawn in
    lit: wp.array2d(dtype=float)         # 1: seen by the light that falls on it; 0: shown as drawn (sky)
    normal: wp.array2d(dtype=wp.vec2)    # where it faces: x right, y down; (0, 0) = towards the viewer
    gloss: wp.array2d(dtype=float)       # 0 matt … 1 wet or metal
    emit: wp.array2d(dtype=wp.vec3)      # light it gives off: is seen, and lights the rest
    solid: wp.array2d(dtype=float)       # how much light one pixel of it stops, 0 … 1
    far: wp.array2d(dtype=float)         # 0 near … 1 at the horizon: how much mist lies in front
    W: int
    H: int


@wp.func
def put_surface(g: Surface, y: int, x: int, albedo: wp.vec3, a: float, lit: float, normal: wp.vec2, gloss: float,
                emit: wp.vec3, solid: float, far: float):
    """Lays a surface of opacity a over what is there. The one way to write a pixel, so that all buffers agree."""
    b = 1.0 - a
    g.albedo[y, x] = g.albedo[y, x] * b + albedo * a
    g.lit[y, x] = g.lit[y, x] * b + lit * a
    g.normal[y, x] = g.normal[y, x] * b + normal * a
    g.gloss[y, x] = g.gloss[y, x] * b + gloss * a
    g.emit[y, x] = g.emit[y, x] * b + emit * a
    g.solid[y, x] = g.solid[y, x] * b + solid * a
    g.far[y, x] = g.far[y, x] * b + far * a


@wp.kernel
def k_wipe(g: Surface, albedo: wp.vec3, lit: float, far: float):
    y, x = wp.tid()
    g.albedo[y, x] = albedo
    g.lit[y, x] = lit
    g.normal[y, x] = wp.vec2(0.0, 0.0)
    g.gloss[y, x] = 0.0
    g.emit[y, x] = wp.vec3(0.0, 0.0, 0.0)
    g.solid[y, x] = 0.0
    g.far[y, x] = far


class GBuffer:
    def __init__(self, W, H, dev=None):
        self.W, self.H = W, H
        self.dev = wp.get_device(dev) if dev is not None else wp.get_preferred_device()
        g = self.g = Surface()
        g.W, g.H = W, H
        for name, dtype in (("albedo", wp.vec3), ("lit", float), ("normal", wp.vec2), ("gloss", float), ("emit", wp.vec3),
                            ("solid", float), ("far", float)):
            setattr(g, name, wp.zeros((H, W), dtype=dtype, device=self.dev))

    def wipe(self, albedo=(0.0, 0.0, 0.0), lit=0.0, far=1.0):
        launch(self, k_wipe, dim=(self.H, self.W), device=self.dev, inputs=[self.g, wp.vec3(*albedo), float(lit), float(far)])
