"""The pixel look: a small canvas (say 480×270) that kernels draw into and that is scaled to the window.

`Canvas` holds two device arrays: `color` (vec3, 0..1) and `mask` (how strongly lights act on a pixel: 0 for sky and
glowing things, 1 for solid ones). A frame is a fixed order of passes: the app's own kernels (`run`), sprite batches and
particles (they draw themselves), `light()`, then unlit sprites and the HUD, then `present()`.

Every pass is order-independent on the device, so the same input gives the same pixels: frames can be hashed in tests."""

from __future__ import annotations

import numpy as np
import warp as wp

from .gpu import vec8
from .launch import launch, upload
from .util import F32


@wp.func
def bayer4(i: int, j: int):
    """4×4 ordered-dither threshold in (0, 1)."""
    x = j & 3
    y = i & 3
    q = x ^ y
    v = ((q & 1) << 3) | ((y & 1) << 2) | ((q & 2)) | ((y & 2) >> 1)
    return (float(v) + 0.5) / 16.0


@wp.kernel
def k_clear(color: wp.array2d(dtype=wp.vec3), mask: wp.array2d(dtype=float), c: wp.vec3, m: float):
    i, j = wp.tid()
    color[i, j] = c
    mask[i, j] = m


@wp.kernel
def k_light(color: wp.array2d(dtype=wp.vec3), mask: wp.array2d(dtype=float), lights: wp.array(dtype=vec8), n: int,
            ambient: wp.vec3, halo: float, bands: float):
    i, j = wp.tid()
    total = wp.vec3(0.0, 0.0, 0.0)
    x = float(j) + 0.5
    y = float(i) + 0.5
    th = bayer4(i, j)
    for k in range(n):
        L = lights[k]
        dx = (x - L[0]) / L[2]
        dy = (y - L[1]) / L[2]
        d2 = dx * dx + dy * dy
        if d2 < 1.0:
            f = (1.0 - d2) * (1.0 - d2)
            if bands > 0.0:
                f = wp.floor(f * bands + th) / bands
            total = total + wp.vec3(L[3], L[4], L[5]) * f
    m = mask[i, j]
    c = color[i, j]
    lit = wp.cw_mul(c, ambient + total)
    color[i, j] = c * (1.0 - m) + lit * m + total * (halo * (1.0 - m))


@wp.kernel
def k_present(pix: wp.array(dtype=wp.uint32), color: wp.array2d(dtype=wp.vec3), W: int, H: int, w: int, h: int,
              kx: float, ky: float, fade: float):
    """Box filter of the canvas over each window pixel. Scaled up that is nearest-neighbour with exactly blended
    seams, so pixels keep an even size at scales that aren't whole numbers. Bottom row first (OpenGL)."""
    i, j = wp.tid()
    ya = float(h - 1 - i) * ky
    yb = ya + ky
    xa = float(j) * kx
    xb = xa + kx
    acc = wp.vec3(0.0, 0.0, 0.0)
    ws = float(0.0)
    for y in range(int(ya), wp.min(int(wp.ceil(yb)), H)):
        wy = wp.min(yb, float(y + 1)) - wp.max(ya, float(y))
        for x in range(int(xa), wp.min(int(wp.ceil(xb)), W)):
            a = wy * (wp.min(xb, float(x + 1)) - wp.max(xa, float(x)))
            if a > 0.0:
                acc = acc + color[y, x] * a
                ws = ws + a
    c = acc * (fade / wp.max(ws, 1.0e-9))
    r = wp.uint32(int(wp.clamp(c[0], 0.0, 1.0) * 255.0 + 0.5))
    g = wp.uint32(int(wp.clamp(c[1], 0.0, 1.0) * 255.0 + 0.5))
    b = wp.uint32(int(wp.clamp(c[2], 0.0, 1.0) * 255.0 + 0.5))
    pix[i * w + j] = r | (g << wp.uint32(8)) | (b << wp.uint32(16)) | (wp.uint32(255) << wp.uint32(24))


class Canvas:
    """W×H pixels on `dev`, and the passes every pixel game needs."""

    MAX_LIGHTS = 128

    def __init__(self, W=480, H=270, dev=None):
        self.W, self.H = W, H
        self.dev = wp.get_device(dev) if dev is not None else wp.get_preferred_device()
        self.color = wp.zeros((H, W), dtype=wp.vec3, device=self.dev)
        self.mask = wp.zeros((H, W), dtype=float, device=self.dev)
        self.fade = 1.0                                       # 0 = black; applied in present()
        self._lights = wp.zeros(self.MAX_LIGHTS, dtype=vec8, device=self.dev)

    def clear(self, color=(0.0, 0.0, 0.0), mask=0.0):
        launch(self, k_clear, dim=(self.H, self.W), device=self.dev,
               inputs=[self.color, self.mask, wp.vec3(*color), float(mask)])

    def light(self, ambient, lights=(), halo=0.1, bands=6.0):
        """Multiply masked pixels by ambient + lights. lights: rows of (x, y, radius, r, g, b) in canvas pixels.
        halo: how much of a light shows on unmasked pixels (air, sky). bands: dithered steps (0 = smooth)."""
        n = min(len(lights), self.MAX_LIGHTS)
        if n:
            a = np.zeros((self.MAX_LIGHTS, 8), F32)
            a[:n, :6] = np.asarray(lights, F32)[:n, :6]
            a[:n, 2] = np.maximum(a[:n, 2], 1e-3)
            upload(self, self._lights, a, n)
        launch(self, k_light, dim=(self.H, self.W), device=self.dev,
               inputs=[self.color, self.mask, self._lights, n, wp.vec3(*ambient), float(halo), float(bands)])

    def present(self, pix, w, h):
        """Scale the canvas to w×h into `pix` (uint32 RGBA, bottom row first)."""
        launch(self, k_present, dim=(h, w), device=self.dev,
               inputs=[pix, self.color, self.W, self.H, w, h, self.W / w, self.H / h, float(self.fade)])

    def image(self, scale=1):
        """The canvas as a PIL image (a readback: for screenshots and tests)."""
        from PIL import Image
        a = (np.clip(self.color.numpy() * self.fade, 0, 1) * 255 + 0.5).astype(np.uint8)
        im = Image.fromarray(a, "RGB") if scale == 1 else Image.fromarray(a.repeat(scale, 0).repeat(scale, 1), "RGB")
        return im
