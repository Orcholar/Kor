"""Sprites: a `Sheet` packs named images into one device atlas; a `SpriteBatch` draws them in submission order with
alpha, tint, flips, rotation and scaling.

How a batch draws: the canvas is split into 16×16 tiles, one thread per tile lists the sprites touching it (in order),
then one thread per pixel blends its tile's list back to front. There are no write races, so overlaps and transparency are exact,
and both launches keep a fixed size however many sprites there are.

A sheet can also hold what kor.actors needs to light a sprite: where each pixel faces, what glows, how wet or solid it is.
SpriteBatch doesn't look at that; the extra atlases are made only when asked for (Sheet.surfaces)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import warp as wp

from .gbuffer import to_linear
from .launch import launch, upload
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


def _blur(a, r):
    """Mean over (2r + 1)² pixels, nothing outside the picture."""
    for ax in (0, 1):
        c = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in (0, 1)]), axis=ax)
        n = a.shape[ax]
        a = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), ax) - np.take(c, np.arange(n), ax)) / (2 * r + 1)
    return a


def auto_normal(rgba, bevel=1.0, detail=1.0):
    """Normals (h, w, 2) guessed from the drawing: round at the outline (`bevel`), and where it is painted brighter than
    around it, raised (`detail`). Blurs of several sizes, so that a thin arm is as round as a broad trunk is at its edge."""
    a = np.asarray(rgba, F32) / 255
    m = np.pad(a[..., 3], 1)
    lum = np.pad(a[..., :3] @ np.array([0.3, 0.59, 0.11], F32), 1)
    n = np.zeros((*m.shape, 2), F32)
    slope = lambda h: np.stack([np.gradient(h, axis=1), np.gradient(h, axis=0)], -1)
    for r, w in ((1, 1.0), (2, 1.0), (4, 0.8), (8, 1.0)):
        n -= bevel * w * slope(_blur(_blur(m, r), r))
    lum = _blur(lum * m, 1) / np.maximum(_blur(m, 1), 1e-3)   # (the mean of what is painted: nothing isn't a dark ditch)
    n -= detail * slope(lum) * 2
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n *= np.tanh(ln * 1.6) * 0.95 / np.maximum(ln, 1e-6)      # never quite edge-on: something of it still faces the viewer
    return (n * (m[..., None] > 0))[1:-1, 1:-1]


class Sheet:
    """Named images packed into one atlas. add() everything, then build() once."""

    def __init__(self):
        self.pending = {}
        self.stuff = {}                                       # name → (normal, glow, glow_strength, gloss, solid)
        self.regions: dict[str, Region] = {}
        self.anims: dict[str, list[Region]] = {}
        self.anim_names = {}
        self.atlas = None
        self.version = 0                                      # counts builds, so that others see their regions are old
        self.add("white", np.full((1, 1, 4), 255, np.uint8), (0, 0))

    def add(self, name, rgba, origin=None, normal=None, glow=None, gloss=0.0, solid=None, glow_strength=1.0):
        """rgba: (h, w, 4) uint8. origin defaults to bottom centre (feet). The rest is for kor.actors:
        normal: (h, w, 2) float, x right, y down, length ≤ 1, (0, 0) = towards the viewer; or an RGBA8 normal map with green
        up, as drawing programs save it; or "auto": guessed by auto_normal() (call it yourself for more or less of it).
        glow: the light it gives off, RGBA8; or a bool mask (h, w): these pixels glow in their own colour. × glow_strength.
        Only seen where the picture itself is not transparent.
        gloss, solid: 0 … 1, a number or (h, w) values: matt … wet or metal; how much light one pixel stops (None: none)."""
        if self.atlas is not None:
            raise RuntimeError("the sheet is already built")
        if name in self.pending:
            raise ValueError(f"sprite {name!r} added twice")
        self.replace(name, rgba, origin, normal, glow, gloss, solid, glow_strength)

    def replace(self, name, rgba, origin=None, normal=None, glow=None, gloss=0.0, solid=None, glow_strength=1.0):
        """add(), but also over an old image and after build(): call build() again to see it (regions move then)."""
        a = np.asarray(rgba)
        if a.ndim != 3 or a.shape[2] != 4 or a.dtype != np.uint8:
            raise ValueError(f"sprite {name!r}: expected (h, w, 4) uint8, got {a.shape} {a.dtype}")
        h, w = a.shape[:2]
        if isinstance(normal, str):
            if normal != "auto":
                raise ValueError(f"sprite {name!r}: normal is an array or 'auto', not {normal!r}")
            normal = auto_normal(a)
        elif normal is not None:
            n = np.asarray(normal)
            if n.shape == (h, w, 4) and n.dtype == np.uint8:
                n = np.clip((n[..., :2].astype(F32) - 128) / 127, -1, 1) * (1, -1) * (n[..., 3:] > 0)
            if n.shape != (h, w, 2) or n.dtype.kind != "f":
                raise ValueError(f"sprite {name!r}: normal must be ({h}, {w}, 2) float or ({h}, {w}, 4) uint8")
            normal = n.astype(F32)
        if glow is not None:
            glow = np.asarray(glow)
            if not (glow.shape == (h, w) and glow.dtype == bool or glow.shape == (h, w, 4) and glow.dtype == np.uint8):
                raise ValueError(f"sprite {name!r}: glow must be ({h}, {w}, 4) uint8 or a ({h}, {w}) bool mask")
        for what, v in (("gloss", gloss), ("solid", solid)):
            if v is not None and np.shape(v) not in ((), (h, w)):
                raise ValueError(f"sprite {name!r}: {what} must be a number or ({h}, {w}), got {np.shape(v)}")
        self.pending[name] = (a, origin if origin is not None else (w / 2, h))
        self.stuff[name] = (normal, glow, glow_strength, gloss, 0.0 if solid is None else solid)

    def add_anim(self, name, frames, origin=None, **stuff):
        """Frames are also available one by one, as 'name/0', 'name/1' … `stuff` as in add(), the same for every frame."""
        for i, f in enumerate(frames):
            self.add(f"{name}/{i}", f, origin, **stuff)
        self.anims[name] = self.anim_names[name] = [f"{name}/{i}" for i in range(len(frames))]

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
        self.size = (y + shelf, width)
        out = np.zeros((*self.size, 4), np.uint8)
        for name, (a, _) in self.pending.items():
            r = self.regions[name]
            out[r.v:r.v + r.h, r.u:r.u + r.w] = a
        self.anims = {k: [self.regions[f] for f in v] for k, v in self.anim_names.items()}
        return out

    def build(self, dev):
        self.atlas = wp.array(self.pack().astype(F32) / 255, dtype=wp.vec4, device=dev)
        self.version += 1
        self._surfaces = None                                 # (made on first use, from what is in the atlas now)
        self._built = [(self.regions[name], a, self.stuff[name]) for name, (a, _) in self.pending.items()]
        return self

    def surfaces(self):
        """(colour, matter, glow): vec4 atlases in linear light for kor.actors, made on first use. colour: rgb, alpha;
        matter: normal x, y, gloss, solid; glow: rgb. matter and glow are None when no sprite has any."""
        if self._surfaces is None:
            colour = np.zeros((*self.size, 4), F32)
            matter = glow = None
            for r, a, (n, g, strength, gloss, solid) in self._built:
                at = np.s_[r.v:r.v + r.h, r.u:r.u + r.w]
                rgb = to_linear(a[..., :3] / F32(255))
                colour[at] = np.dstack([rgb, a[..., 3] / F32(255)])
                if n is not None or np.any(gloss) or np.any(solid):
                    matter = np.zeros_like(colour) if matter is None else matter
                    matter[at][..., :2] = 0 if n is None else n
                    matter[at][..., 2] = gloss
                    matter[at][..., 3] = solid
                if g is not None:
                    glow = np.zeros_like(colour) if glow is None else glow
                    e = rgb * g[..., None] if g.dtype == bool else to_linear(g[..., :3] / F32(255)) * (g[..., 3:] / F32(255))
                    glow[at][..., :3] = e * strength
            self._surfaces = tuple(None if x is None else wp.array(x, dtype=wp.vec4, device=self.atlas.device)
                                   for x in (colour, matter, glow))
        return self._surfaces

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
            self.tw = self.th = 0
            self.host = np.zeros((self.capacity, FIELDS), F32)
            self.inst = wp.zeros(self.capacity, dtype=vec20, device=d)
        tiles = -(-canvas.W // TILE), -(-canvas.H // TILE)
        if (self.tw, self.th) != tiles:                      # (one batch may draw on canvases of several sizes)
            self.tw, self.th = tiles
            self.count = wp.zeros(self.tw * self.th, dtype=wp.int32, device=canvas.dev)
            self.items = wp.zeros((self.tw * self.th, PER_TILE), dtype=wp.int32, device=canvas.dev)
        if not n:
            return
        self.host[:n] = self.rows
        upload(self, self.inst, self.host, n)
        launch(self, k_bin, dim=self.tw * self.th, device=canvas.dev,
               inputs=[self.inst, n, self.count, self.items, self.tw])
        launch(self, k_sprites, dim=(canvas.H, canvas.W), device=canvas.dev,
               inputs=[canvas.color, canvas.mask, self.inst, self.count, self.items, self.tw, self.sheet.atlas])

    def crowded(self):
        """The most sprites any tile had last flush (a readback; more than PER_TILE means some were left out)."""
        return int(self.count.numpy().max()) if self.inst is not None else 0
