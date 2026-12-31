"""Sprites: a `Sheet` packs named images into one device atlas; a `SpriteBatch` draws them in submission order with
alpha, tint, flips, rotation and scaling.

How a batch draws: the canvas is split into 16×16 tiles, one thread per tile lists the sprites touching it (in order),
then one thread per pixel blends its tile's list back to front. There are no write races, so overlaps and transparency are exact,
and both launches keep a fixed size however many sprites there are."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import warp as wp

from .launch import launch
from .util import F32

TILE = 16
PER_TILE = 160
FIELDS = 20
vec20 = wp.types.vector(length=FIELDS, dtype=float)
# x y · ox oy · sx sy · cos sin · u v w h · r g b a · flash lit · (2 spare)


@wp.func
def _source(s: vec20, x: float, y: float):
    """Canvas position → position inside the sprite's image."""
    dx = x - s[0]
    dy = y - s[1]
    return wp.vec2((s[6] * dx + s[7] * dy) / s[4] + s[2], (s[6] * dy - s[7] * dx) / s[5] + s[3])


@wp.kernel
def k_bin(inst: wp.array(dtype=vec20), n: int, count: wp.array(dtype=wp.int32), items: wp.array2d(dtype=wp.int32),
          tw: int):
    t = wp.tid()
    x0 = float((t % tw) * TILE)
    y0 = float((t // tw) * TILE)
    c = int(0)
    for k in range(n):
        s = inst[k]
        ax = -s[2] * s[4]
        bx = (s[10] - s[2]) * s[4]
        ay = -s[3] * s[5]
        by = (s[11] - s[3]) * s[5]
        # the box around the (possibly rotated) rectangle: centre ± |cos|,|sin| extents
        mx = (ax + bx) * 0.5
        my = (ay + by) * 0.5
        hx = wp.abs(bx - ax) * 0.5
        hy = wp.abs(by - ay) * 0.5
        cx = s[0] + s[6] * mx - s[7] * my
        cy = s[1] + s[7] * mx + s[6] * my
        ex = wp.abs(s[6]) * hx + wp.abs(s[7]) * hy
        ey = wp.abs(s[7]) * hx + wp.abs(s[6]) * hy
        if cx + ex > x0 and cx - ex < x0 + float(TILE) and cy + ey > y0 and cy - ey < y0 + float(TILE):
            if c < PER_TILE:
                items[t, c] = k
            c = c + 1
    count[t] = c


@wp.kernel
def k_sprites(color: wp.array2d(dtype=wp.vec3), mask: wp.array2d(dtype=float), inst: wp.array(dtype=vec20),
              count: wp.array(dtype=wp.int32), items: wp.array2d(dtype=wp.int32), tw: int,
              atlas: wp.array2d(dtype=wp.vec4)):
    i, j = wp.tid()
    t = (i // TILE) * tw + j // TILE
    n = wp.min(count[t], PER_TILE)
    if n == 0:
        return
    c = color[i, j]
    m = mask[i, j]
    for q in range(n):
        s = inst[items[t, q]]
        p = _source(s, float(j) + 0.5, float(i) + 0.5)
        if p[0] >= 0.0 and p[1] >= 0.0 and p[0] < s[10] and p[1] < s[11]:
            tx = atlas[int(s[9]) + int(p[1]), int(s[8]) + int(p[0])]
            a = tx[3] * s[15]
            if a > 0.0:
                f = s[16]
                src = wp.vec3(tx[0] * s[12] * (1.0 - f) + f, tx[1] * s[13] * (1.0 - f) + f,
                              tx[2] * s[14] * (1.0 - f) + f)
                c = c + (src - c) * a
                m = m + (s[17] - m) * a
    color[i, j] = c
    mask[i, j] = m


@dataclass(frozen=True, slots=True)
class Region:
    """One image in the atlas. (ox, oy) is its origin: the point draw() puts at (x, y)."""
    u: int
    v: int
    w: int
    h: int
    ox: float
    oy: float


class Sheet:
    """Named images packed into one atlas. add() everything, then build() once."""

    def __init__(self):
        self.pending = {}
        self.regions: dict[str, Region] = {}
        self.anims: dict[str, list[Region]] = {}
        self.atlas = None
        self.add("white", np.full((1, 1, 4), 255, np.uint8), (0, 0))

    def add(self, name, rgba, origin=None):
        """rgba: (h, w, 4) uint8. origin defaults to bottom centre (feet)."""
        a = np.asarray(rgba)
        if a.ndim != 3 or a.shape[2] != 4 or a.dtype != np.uint8:
            raise ValueError(f"sprite {name!r}: expected (h, w, 4) uint8, got {a.shape} {a.dtype}")
        if self.atlas is not None:
            raise RuntimeError("the sheet is already built")
        if name in self.pending:
            raise ValueError(f"sprite {name!r} added twice")
        self.pending[name] = (a, origin if origin is not None else (a.shape[1] / 2, a.shape[0]))

    def add_anim(self, name, frames, origin=None):
        """Frames are also available one by one, as 'name/0', 'name/1' …"""
        for i, f in enumerate(frames):
            self.add(f"{name}/{i}", f, origin)
        self.anims[name] = [f"{name}/{i}" for i in range(len(frames))]

    def pack(self, width=512):
        """Shelf packing, tallest first; returns the (h, w, 4) uint8 atlas and fills `regions`."""
        width = max(width, max(a.shape[1] for a, _ in self.pending.values()) + 1)
        x = y = shelf = 0
        for name, (a, o) in sorted(self.pending.items(), key=lambda kv: (-kv[1][0].shape[0], kv[0])):
            h, w = a.shape[:2]
            if x + w > width:
                x, y, shelf = 0, y + shelf, 0
            self.regions[name] = Region(x, y, w, h, float(o[0]), float(o[1]))
            x += w
            shelf = max(shelf, h)
        out = np.zeros((y + shelf, width, 4), np.uint8)
        for name, (a, _) in self.pending.items():
            r = self.regions[name]
            out[r.v:r.v + r.h, r.u:r.u + r.w] = a
        self.anims = {k: [self.regions[f] if isinstance(f, str) else f for f in v] for k, v in self.anims.items()}
        return out

    def build(self, dev):
        self.atlas = wp.array(self.pack().astype(F32) / 255, dtype=wp.vec4, device=dev)
        return self

    def __getitem__(self, name) -> Region:
        return self.regions[name]

    def frame(self, anim, t, fps=10, loop=True) -> Region:
        """The region an animation shows at time t (s)."""
        fr = self.anims[anim]
        i = int(t * fps)
        return fr[i % len(fr) if loop else min(max(i, 0), len(fr) - 1)]


class SpriteBatch:
    """Collects sprites on the host, then flush(canvas) draws them all, first submitted at the back.
    Positions are world pixels (y down); `camera` is the world position of the canvas's top-left corner."""

    def __init__(self, sheet, capacity=2048, lit=1.0):
        self.sheet, self.capacity, self.lit = sheet, capacity, float(lit)
        self.rows = []
        self.camera = (0, 0)
        self.dropped = 0                                      # sprites over capacity, since the start
        self.inst = None

    def begin(self, camera=(0, 0)):
        self.rows.clear()
        self.camera = (math.floor(camera[0]), math.floor(camera[1]))   # whole pixels, so everything scrolls in step

    def draw(self, region, x, y, *, flip=False, angle=0.0, scale=1.0, tint=(1.0, 1.0, 1.0), alpha=1.0, flash=0.0,
             lit=None):
        """region: a Region or a name. angle: radians, clockwise on screen. flash: blend towards white (hits)."""
        if isinstance(region, str):
            region = self.sheet.regions[region]
        x, y = x - self.camera[0], y - self.camera[1]
        if angle:
            c, s = math.cos(angle), math.sin(angle)
        else:
            x, y, c, s = math.floor(x + 0.5), math.floor(y + 0.5), 1.0, 0.0
        sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
        if sx == 0 or sy == 0 or alpha <= 0:
            return
        ox = region.ox
        if not angle and scale == 1.0:                        # keep texel edges on pixel edges
            ox = math.floor(ox)
        self.rows.append((x, y, ox, region.oy, -sx if flip else sx, sy, c, s, region.u, region.v, region.w, region.h,
                          tint[0], tint[1], tint[2], alpha, flash, self.lit if lit is None else lit, 0.0, 0.0))

    def rect(self, x, y, w, h, color, alpha=1.0, lit=None):
        if w > 0 and h > 0:
            self.draw("white", x, y, scale=(float(w), float(h)), tint=color, alpha=alpha, lit=lit)

    def flush(self, canvas):
        n = len(self.rows)
        if n > self.capacity:
            self.dropped += n - self.capacity
            del self.rows[self.capacity:]
            n = self.capacity
        if self.inst is None:
            d = canvas.dev
            self.tw, self.th = -(-canvas.W // TILE), -(-canvas.H // TILE)
            self.host = np.zeros((self.capacity, FIELDS), F32)
            self.inst = wp.zeros(self.capacity, dtype=vec20, device=d)
            self.count = wp.zeros(self.tw * self.th, dtype=wp.int32, device=d)
            self.items = wp.zeros((self.tw * self.th, PER_TILE), dtype=wp.int32, device=d)
        if not n:
            return
        self.host[:n] = self.rows
        wp.copy(self.inst, wp.array(self.host, dtype=vec20, device="cpu", copy=False), count=n)
        launch(self, k_bin, dim=self.tw * self.th, device=canvas.dev,
               inputs=[self.inst, n, self.count, self.items, self.tw])
        launch(self, k_sprites, dim=(canvas.H, canvas.W), device=canvas.dev,
               inputs=[canvas.color, canvas.mask, self.inst, self.count, self.items, self.tw, self.sheet.atlas])

    def crowded(self):
        """The most sprites any tile had last flush (a readback; more than PER_TILE means some were left out)."""
        return int(self.count.numpy().max()) if self.inst is not None else 0
