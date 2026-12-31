"""Placeholder art for the river scene, drawn by code: a forest far taller than the people in it, a camp, ruins, a few
living things, and the outlines of the woods behind.

Every sprite is what a thing *is*, not how it is lit: its own colours (bark, moss, cloth) in short ramps, quantised so
that it stays pixel art, dark only where leaves close over each other. Which way a surface faces (`normal`), what gives
off light (`glow`), what is wet or metal (`gloss`) and what stops light (`solid`) go along as extras for kor's light.

    for name, (rgba, origin, extras) in everything().items():
        sheet.add(name, rgba, origin, **extras)

Animation frames are 'name/clip/0', 'name/clip/1' …; `CLIPS` has their durations. `backdrop()` has the layers of woods
and hills as periodic arrays for a shader. Same seed, same art."""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np

F32 = np.float32


# ------------------------------------------------------------------------------------------------- colours and noise

def ramp(*hexes):
    return np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes], F32)


SPRUCE = ramp("16282c", "1d3536", "264540", "33584a", "456c52", "5b7f58")
PINE = ramp("1b2c28", "263e34", "34523e", "476848", "5f7c50", "7a8f5b")
GOLD = ramp("4a3a24", "6b4f2a", "8d692f", "ab8338", "c49c48", "d6b562")
OLIVE = ramp("28341f", "3a4a29", "4f6133", "68783d", "83904b", "9ca45e")
RUST = ramp("48292a", "64362c", "7f4731", "99603e", "ae7a50")
BARK = ramp("241d20", "32282a", "433536", "564541", "6a564d", "7e695b")
REDBARK = ramp("4a2f28", "653f30", "83533b", "9c6848", "b17d58")
BIRCH = ramp("6f6c6c", "9a9790", "bdb9ae", "d4d0c4", "e2dfd4")
MOSS = ramp("2b3826", "3a4a2c", "4b5c34", "5f6e3d", "768049")
STONE = ramp("35383f", "464a50", "5a5e62", "707374", "878985", "9c9d95")
WOOD = ramp("35261f", "4a352a", "614636", "795a44", "907055", "a5866a")
CANVAS = ramp("6d6150", "867862", "9f9078", "b5a78d", "c7baa1")
RED = ramp("4c1720", "6d1c26", "92262c", "b23434", "c74a3e")
FERN = ramp("243526", "32482e", "455e38", "5b7443", "758b52", "8f9f64")
REED = ramp("3d432a", "575c34", "747641", "918f50", "ada764")
SKIN = ramp("7d5142", "a87259", "c79074")


def noise(rng, w, h, sx, sy, octaves=1):
    """Smooth noise 0 … 1 of (h, w) whose features are about sx × sy pixels."""
    out, amp, total = np.zeros((h, w), F32), 1.0, 0.0
    for _ in range(octaves):
        gw, gh = int(w / sx) + 3, int(h / sy) + 3
        g = rng.random((gh, gw), F32)
        x, y = np.arange(w) / sx + rng.random(), np.arange(h) / sy + rng.random()
        ix, iy = x.astype(int), y.astype(int)
        fx, fy = x - ix, (y - iy)[:, None]
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a = g[iy][:, ix] * (1 - fx) + g[iy][:, ix + 1] * fx
        b = g[iy + 1][:, ix] * (1 - fx) + g[iy + 1][:, ix + 1] * fx
        out += amp * (a * (1 - fy) + b * fy)
        total += amp
        amp, sx, sy = amp * 0.5, max(1.0, sx / 2), max(1.0, sy / 2)
    return np.clip((out / total - 0.5) * 1.5 + 0.5, 0, 1)


def wave(rng, n=3, amp=1.0, lo=0.5, hi=3.0):
    """A smooth random curve on 0 … 1, as a function."""
    f, p = rng.uniform(lo, hi, n), rng.uniform(0, 2 * math.pi, n)
    a = amp * rng.uniform(0.4, 1.0, n) / n
    return lambda t: sum(ai * np.sin(2 * math.pi * fi * np.asarray(t) + pi) for ai, fi, pi in zip(a, f, p))


# ------------------------------------------------------------------------------------------------- the drawing board

class Pic:
    """A picture whose (0, 0) is the origin (the foot of the thing), y down. Later strokes cover earlier ones."""

    def __init__(self, left, up, right, down=0):
        self.ox, self.oy = int(left), int(up)
        h, w = int(up + down), int(left + right)
        self.c, self.a = np.zeros((h, w, 3), F32), np.zeros((h, w), bool)
        self.n, self.glow = np.zeros((h, w, 2), F32), np.zeros((h, w, 3), F32)
        self.gloss, self.solid = np.zeros((h, w), F32), np.zeros((h, w), F32)

    def put(self, x, y, rgb, n=(0, 0), solid=0.1, gloss=0.0, glow=None):
        """Pixels at x, y (arrays; the last of several wins)."""
        x, y = np.atleast_1d(np.floor(x).astype(int) + self.ox), np.atleast_1d(np.floor(y).astype(int) + self.oy)
        ok = (x >= 0) & (y >= 0) & (x < self.a.shape[1]) & (y < self.a.shape[0])
        def pick(v, k):
            v = np.asarray(v, F32)
            return v[ok] if v.ndim > k else v
        x, y = x[ok], y[ok]
        self.a[y, x] = True
        self.c[y, x], self.n[y, x] = pick(rgb, 1), pick(n, 1)
        self.solid[y, x], self.gloss[y, x] = pick(solid, 0), pick(gloss, 0)
        self.glow[y, x] = 0 if glow is None else pick(glow, 1)

    def grid(self):
        """The centre of every pixel, in drawing coordinates."""
        h, w = self.a.shape
        return np.arange(w) - self.ox + 0.5, (np.arange(h) - self.oy + 0.5)[:, None]

    def mask(self, m, rgb, **kw):
        y, x = np.nonzero(m)
        pick = lambda v: v[y, x] if isinstance(v, np.ndarray) and v.shape[:2] == m.shape else v
        self.put(x - self.ox, y - self.oy, pick(rgb), **{k: pick(v) for k, v in kw.items()})

    def poly(self, pts):
        """The mask of a polygon (even-odd rule, pixel centres)."""
        X, Y = self.grid()
        m = np.zeros(self.a.shape, bool)
        pts = np.asarray(pts, np.float64)
        for (x0, y0), (x1, y1) in zip(pts, np.roll(pts, -1, 0)):
            if y0 != y1:
                m ^= ((y0 <= Y) != (y1 <= Y)) & (X < x0 + (Y - y0) * (x1 - x0) / (y1 - y0))
        return m

    def ball(self, x, y, rx, ry=None):
        """The mask of an ellipse, and how it bulges (dx, dy, −1 … 1)."""
        X, Y = self.grid()
        d = np.stack(np.broadcast_arrays((X - x) / rx, (Y - y) / (ry or rx)), -1).astype(F32)
        return (d * d).sum(-1) <= 1, d

    def limb(self, pts, r, rgb, tone=None, **kw):
        """A line through pts, radius r (one, or one per point): round, facing sideways at its edges.
        rgb: a colour, or a ramp with tone (0 … 1; an array over the picture is fine)."""
        X, Y = self.grid()
        pts = np.asarray(pts, np.float64)
        r = np.broadcast_to(np.asarray(r, np.float64), (len(pts),))
        best, nrm = np.full(self.a.shape, 9.0), np.zeros(self.a.shape + (2,), F32)
        for (x0, y0), (x1, y1), r0, r1 in zip(pts, pts[1:], r, r[1:]):
            dx, dy = x1 - x0, y1 - y0
            L = dx * dx + dy * dy + 1e-9
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L, 0, 1)
            rr = np.maximum(r0 + (r1 - r0) * t, 0.5)
            ex, ey = (X - x0 - dx * t) / rr, (Y - y0 - dy * t) / rr
            d = np.sqrt(ex * ex + ey * ey)
            k = d < best
            best = np.where(k, d, best)
            nrm[k] = np.stack([ex, ey], -1)[k]
        m = best <= 1.0
        if tone is not None:
            rgb = shade(rgb, np.broadcast_to(np.asarray(tone, F32), m.shape))
        self.mask(m, rgb, n=nrm * 0.8, **kw)
        return m

    def done(self, soft=None):
        """→ (rgba, origin, extras), cropped. Extras hold only what the picture has."""
        ys, xs = np.nonzero(self.a)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        s = np.s_[y0:y1, x0:x1]
        a = self.a[s]
        rgba = np.zeros(a.shape + (4,), np.uint8)
        rgba[..., :3] = np.clip(self.c[s] + 0.5, 0, 255) * a[..., None]
        rgba[..., 3] = a * 255
        n = self.n[s]
        n = n / np.maximum(1.0, np.sqrt((n * n).sum(-1, keepdims=True)) / 0.95)
        extras = {"normal": (n * a[..., None]).astype(F32), "solid": (self.solid[s] * a).astype(F32)}
        if self.glow.any():
            extras["glow"] = self.glow[s].copy()
        if self.gloss.any():
            extras["gloss"] = self.gloss[s] * a
        return rgba, (float(self.ox - x0), float(self.oy - y0)), extras


def bend(p0, p1, p2, n=7):
    """A curve from p0 to p2, pulled towards p1."""
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, np.float64) for p in (p0, p1, p2))
    return p0 * (1 - t) ** 2 + 2 * p1 * t * (1 - t) + p2 * t * t


def shade(colours, tone):
    """tone 0 … 1 → the ramp's colours, in steps."""
    k = np.clip(np.asarray(tone) * len(colours), 0, len(colours) - 1).astype(int)
    return colours[k]


# ------------------------------------------------------------------------------------------------- foliage

# dabs: the few pixels one leaf or tuft of needles is made of
LEAF = [[(0, 0), (1, 0)], [(0, 0), (0, 1)], [(0, 0), (1, 1)], [(0, 0), (1, 0), (0, 1)], [(0, 0), (-1, 1)], [(0, 0)]]
NEEDLE = [[(0, 0), (1, -1), (-1, -1)], [(0, 0), (1, 0), (2, -1)], [(0, 0), (-1, 0), (-2, -1)], [(0, 0), (0, -1)],
          [(0, 0), (1, 1), (-1, 1)]]
DROP = [[(0, 0), (0, 1)], [(0, 0), (0, 1), (0, 2)], [(0, 0), (1, 1)], [(0, 0), (-1, 1)], [(0, 0), (0, 1), (1, 0)]]


class Leaves:
    """Collects dabs from many tufts, then paints them back to front in one go."""

    def __init__(self, rng):
        self.rng, self.parts = rng, []

    def tuft(self, x, y, rx, ry, depth, tone, fill=0.9, crown=None, ragged=0.25):
        """A bunch of leaves: lumpy outline, darkest at its rim, where it recedes behind the next one."""
        rng = self.rng
        n = max(4, int(fill * rx * ry * 3.1))
        a, r = rng.uniform(0, 2 * math.pi, n), np.sqrt(rng.random(n))
        lump = 1 + ragged * (0.6 * np.sin(3 * a + rng.uniform(0, 6)) + 0.6 * np.sin(5 * a + rng.uniform(0, 6)))
        lump += rng.normal(0, ragged * 0.35, n)
        dx, dy = np.cos(a) * r, np.sin(a) * r
        t = tone + 0.20 * (0.55 - r * r) + rng.normal(0, 0.055, n)
        nx, ny = dx * 0.75, dy * 0.75
        if crown is not None:                                   # the whole crown is round too
            cx, cy, cr, ch = crown
            nx, ny = nx * 0.6 + 0.55 * (x - cx) / cr, ny * 0.6 + 0.55 * (y - cy) / ch
        self.add(x + dx * rx * lump, y + dy * ry * lump, depth + 0.9 * (1 - r), t, nx, ny)

    def mass(self, x, y, rx, ry, depth, tone, crown=None, size=3.4, fill=0.9):
        """A bigger body of leaves, made of small tufts that overlap like scales: the lower ones lie behind."""
        rng = self.rng
        n = max(3, int(2.4 * rx * ry / size ** 2))
        a, r = rng.uniform(0, 2 * math.pi, n), np.sqrt(rng.random(n)) * 0.95
        for dx, dy, k in zip(np.cos(a) * r, np.sin(a) * r, rng.random(n)):
            s = size * (0.75 + 0.5 * k)
            self.tuft(x + dx * rx, y + dy * ry, s * 1.25, s * 0.85, depth + 0.35 * k - 0.45 * dy,
                      tone + 0.16 * (k - 0.5) - 0.07 * dy, fill, crown, 0.4)

    def add(self, x, y, depth, tone, nx, ny):
        x = np.atleast_1d(np.asarray(x, F32))
        self.parts.append(np.stack(np.broadcast_arrays(x, y, depth, tone, nx, ny)).astype(F32))

    def paint(self, pic, colours, dabs=LEAF, solid=0.04):
        if not self.parts:
            return
        p = np.concatenate(self.parts, 1)
        p = p[:, np.argsort(p[2], kind="stable")]
        kind = self.rng.integers(0, len(dabs), p.shape[1])
        most = max(len(d) for d in dabs)
        off = np.array([d + [d[-1]] * (most - len(d)) for d in dabs], F32)[kind]      # (leaves, most, 2)
        x, y = np.floor(p[0])[:, None] + off[..., 0], np.floor(p[1])[:, None] + off[..., 1]
        rgb = np.repeat(shade(colours, p[3])[:, None], most, 1).reshape(-1, 3)
        n = np.repeat(np.stack([p[4], p[5]], -1)[:, None], most, 1).reshape(-1, 2)
        pic.put(x.ravel(), y.ravel(), rgb, n=n, solid=solid)
        self.parts = []


# ------------------------------------------------------------------------------------------------- trunks

def trunk(pic, rng, mid, half, top, colours, moss=0.0, fissure=(3.0, 11.0), solid=0.12, base=0.0, low=None):
    """Bark from the ground up to `top` pixels: mid(h), half(h) give the centre and half width at height h (arrays).
    The bark's plates and cracks wrap around the trunk, and its relief goes into the normals. low: other colours below,
    as (ramp, height where they end)."""
    X, Y = pic.grid()
    H = -Y                                                       # height above the ground
    c, r = mid(H), np.maximum(half(H), 0.5)
    u = (X - c) / r
    m = (np.abs(u) <= 1) & (H <= top) & (H > base)
    h, w = pic.a.shape
    R = float(np.max(half(np.linspace(0, top, 20))))
    span = int(R * math.pi) + 4
    around = np.clip((np.arcsin(np.clip(u, -1, 1)) + math.pi / 2) * r, 0, span - 1).astype(int)
    rows = np.broadcast_to(np.arange(h)[:, None], (h, w))
    plates, cracks = noise(rng, span, h, fissure[0], fissure[1], 2), noise(rng, span, h, fissure[0], fissure[1] * 1.6)
    grain = noise(rng, span, h, 1.0, 3.0)
    relief = np.minimum(np.abs(cracks - 0.5) * 5, 1) * 0.6 + plates * 0.4
    gx, gy = np.zeros_like(relief), np.zeros_like(relief)
    gx[:, 1:-1], gy[1:-1] = relief[:, 2:] - relief[:, :-2], relief[2:] - relief[:-2]
    tone = (0.18 + 0.42 * relief + 0.22 * (grain - 0.4))[rows, around]
    rgb = shade(colours, tone)
    if low is not None:                                          # older bark at the foot, with a ragged edge
        k = H + 26 * (plates[rows, around] - 0.5) + 6 * (grain[rows, around] - 0.5) < low[1]
        rgb = np.where(k[..., None], shade(low[0], tone), rgb)
    n = np.stack(np.broadcast_arrays(u * 0.85 - 0.35 * gx[rows, around], -0.35 * gy[rows, around]), -1)
    pic.mask(m, rgb, n=n, solid=solid)
    if moss:
        patch = noise(rng, w, h, 5, 8, 2)
        reach = np.exp(-np.maximum(H, 0) / (14 + 40 * moss))
        side = 0.16 * u * (1 if rng.random() < 0.5 else -1)
        k = m & (patch + side < moss * (0.25 + 0.75 * reach))
        t = 0.2 + 0.7 * noise(rng, w, h, 1.6, 1.6)
        pic.mask(k, shade(MOSS, t), n=n * 0.8, solid=solid)
    return m


def flare(width, power, spread, reach, taper=0.35, top=1.0):
    """A trunk's half width by height: tapering, with roots spreading at the foot."""
    return lambda h: width * (1 - taper * np.clip(np.asarray(h) / top, 0, 1) ** power) + spread * np.exp(
        -np.maximum(np.asarray(h), 0) / reach)


def roots(pic, rng, mid0, half0, n, colours, moss=0.4, solid=0.12):
    for i in range(n):
        s = -1 if i % 2 else 1
        x = mid0 + s * half0 * rng.uniform(0.35, 0.8)
        L = half0 * rng.uniform(0.7, 1.4)
        pts = [(x, -rng.uniform(5, 9)), (x + s * L * 0.5, -rng.uniform(2, 3.4)), (x + s * L, 0.5)]
        t = 0.15 + 0.5 * noise(rng, pic.a.shape[1], pic.a.shape[0], 3, 1.5)
        pic.limb(pts, [half0 * 0.25, half0 * 0.17, 0.6], MOSS if rng.random() < moss else colours, t, solid=solid)


# ------------------------------------------------------------------------------------------------- trees

def near_trunk(rng, kind):
    """A great trunk close by, taller than the screen: bark, moss, broken limbs, a few boughs up high."""
    top, w = 262, (10.5, 13.5, 8.5, 6.0, 11.5, 9.5)[kind]
    pic = Pic(110, top, 110, 3)
    sway, lean = wave(rng, 3, 7, 0.3, 1.4), rng.uniform(-12, 12)
    b0 = sway(0.0)
    mid = lambda h: sway(np.asarray(h) / 260) - b0 + lean * np.asarray(h) / 260
    half = flare(w, 0.8, w * 0.75, 9, 0.42, 260)
    leaf = Leaves(rng)
    needles = kind % 2 == 1
    colours = PINE if needles else OLIVE
    limbs = []
    for i in range(int(rng.integers(5, 8))):                     # the boughs, most of them behind the trunk
        h, s = 146 + 100 * (i + rng.random()) / 7, (-1 if i % 2 else 1)
        L, x0 = rng.uniform(34, 78), float(mid(h))
        pts = bend((x0, -h), (x0 + s * L * 0.55, -h - L * rng.uniform(0.15, 0.5)), (x0 + s * L, -h + L * rng.uniform(-0.2, 0.25)))
        pts[1:-1] += rng.normal(0, 0.9, (5, 2))
        limbs.append((pts, w * rng.uniform(0.18, 0.27), i % 3 == 0))

    def dress(pts, depth, tone):
        """Twigs that leave the bough and hang, each with its own leaves."""
        crown = (pts[4][0], pts[4][1], 36, 26)
        tone += rng.normal(0, 0.03)
        for k in range(2, 7):
            for _ in range(2 if k < 6 else 3):
                a = pts[k] + (pts[k] - pts[k - 1]) * rng.uniform(-0.6, 0.3)
                d = math.copysign(1, pts[-1][0] - pts[0][0])
                e = a + (d * rng.uniform(1, 11), rng.uniform(-6, 12))
                pic.limb([a, (a + e) / 2 + (0, -1), e], 0.5, BARK, 0.25, solid=0.05)
                rx = rng.uniform(5, 11) * (1.25 - 0.1 * k)
                leaf.mass(e[0], e[1], rx, rx * rng.uniform(0.4, 0.65), depth + rng.random() - 0.02 * e[1], tone, crown, 3.2)
                for _ in range(2):                               # a few leaves on their own at the edge
                    leaf.tuft(e[0] + d * rng.uniform(-3, 9), e[1] + rng.uniform(1, 9), 2.2, 1.6, depth, tone, 0.5, crown, 0.5)

    for pts, r, front in limbs:
        if not front:
            pic.limb(pts, np.linspace(r, 0.6, 7), BARK, 0.25, solid=0.08)
            dress(pts, 0, 0.33)
    leaf.paint(pic, colours, NEEDLE if needles else LEAF)
    trunk(pic, rng, mid, half, top, BARK, moss=rng.uniform(0.3, 0.5), fissure=(rng.uniform(2.5, 4), rng.uniform(9, 16)))
    roots(pic, rng, 0, w * 1.3, 5, BARK)
    for _ in range(rng.integers(2, 5)):                          # stubs of lost branches
        h, s = rng.uniform(45, 170), rng.choice([-1, 1])
        x, L = float(mid(h) + s * half(h) * 0.8), rng.uniform(3, 10)
        pic.limb([(x, -h), (x + s * L * 0.6, -h - L * 0.2), (x + s * L, -h - L * 0.7)], [1.8, 1.3, 0.6], BARK, 0.4)
    h = rng.uniform(70, 150)                                     # a scar where a great limb was, grown over
    x = float(mid(h) + rng.uniform(-0.35, 0.35) * half(h))
    for r, k in ((1.0, 4), (0.68, 1), (0.4, 0)):
        ring, d = pic.ball(x, -h, w * 0.30 * r, w * 0.46 * r)
        pic.mask(ring & pic.a, BARK[k], n=d * (0.4 if k == 4 else -0.3), solid=0.12)
    if kind in (1, 4):                                           # brackets of fungus up one side
        s, h0 = rng.choice([-1, 1]), rng.uniform(22, 60)
        for j in range(4):
            h = h0 + j * rng.uniform(5, 7)
            x = float(mid(h) + s * half(h) * 1.1)
            m, d = pic.ball(x, -h, (4.2, 5.2, 3.2, 2.4)[j], 2.4)
            m &= pic.grid()[1] < -h + 0.6
            pic.mask(m, shade(CANVAS, 0.35 + 0.3 * np.abs(d[..., 0])), n=d * 0.7, solid=0.1)
    for pts, r, front in limbs:
        if front:
            pic.limb(pts, np.linspace(r, 0.6, 7), BARK, 0.4, solid=0.08)
            dress(pts, 1, 0.38)
    leaf.paint(pic, colours, NEEDLE if needles else LEAF)
    return pic.done()


def canopy(rng, kind):
    """Leaves that hang into the picture from above it. The origin is the middle of the upper edge."""
    pic = Pic(110, 0, 110, 90)
    leaf, colours = Leaves(rng), (OLIVE, PINE, OLIVE, GOLD)[kind]
    W, crown = rng.uniform(55, 85), (0, 10, 90, 50)
    for i in range(9):                                           # sprays: a thin twig with leaves to both sides, thinner
        s = rng.choice([-1, 1])                                  # towards its tip
        x0 = W * (2 * (i + rng.random()) / 9 - 1)
        L, D = rng.uniform(8, 34), rng.uniform(12, 44) * (1 - 0.5 * abs(x0 / W)) * rng.choice([0.6, 1.0, 1.5])
        pts = bend((x0, -6), (x0 + s * L * 0.8, D * 0.2), (x0 + s * L, D), 9)
        pic.limb(pts, np.linspace(1.3, 0.5, 9), BARK, 0.25, solid=0.08)
        for k in range(9):
            for _ in range(2 if k < 7 else 1):
                e = pts[k] + (rng.normal(0, 5.5 - 0.4 * k), rng.uniform(-3, 4))
                rx = rng.uniform(3.4, 6.5) * (1.15 - 0.07 * k)
                leaf.mass(e[0], e[1], rx, rx * 0.6, i + rng.random(), 0.30 + 0.02 * (i % 4), crown, 2.6, 0.7)
    for _ in range(26):                                          # the closed roof they come out of
        x = rng.uniform(-1, 1)
        leaf.mass(x * W, rng.uniform(-6, 6) * (1 - x * x), 9, 5, rng.uniform(0, 9), 0.27 + rng.normal(0, 0.04), crown, 3.2)
    leaf.paint(pic, colours, NEEDLE if kind == 1 else LEAF)
    return pic.done()


def spruce(rng, height, colours=SPRUCE, width=0.17, gaps=0.2, solid=0.04, stem=1.0):
    """Boughs in whorls that hang like wet sleeves: a curved spine, a fringe of twigs under it. Back ones first."""
    pic = Pic(height * 0.36 + 8, height + 4, height * 0.36 + 8, 2)
    sway = wave(rng, 2, 2.5, 0.3, 1.0)
    s0 = sway(0.0)
    mid = lambda h: (sway(np.asarray(h) / height) - s0)
    r = max(1.2, stem * height / 52)
    bare = height * rng.uniform(0.1, 0.24)
    trunk(pic, rng, mid, flare(r, 1.0, r * 0.7, 4, 0.8, height), height * 0.96, BARK, moss=0.3, fissure=(1.5, 6))
    leaf = Leaves(rng)
    for _ in range(int(rng.integers(3, 6))):                    # dead twigs under the crown
        h, s = rng.uniform(bare * 0.45, bare * 1.3), rng.choice([-1, 1])
        L = rng.uniform(4, 11)
        x = float(mid(h))
        pic.limb([(x, -h), (x + s * L * 0.6, -h + 1), (x + s * L, -h + rng.uniform(1, 4))], 0.5, BARK, 0.3)
    fat = [wave(rng, 3, 0.95, 1, 4.5) for _ in range(2)]           # each side has its own bays and bulges
    h, layer = bare, 0
    while h < height - 3:
        t = (h - bare) / (height - bare)
        reach = height * width * (1 - t) ** 0.86 * (0.45 + 0.55 * min(1, t * 5 + 0.35)) + 1.5
        for side in rng.permutation([-1, 1, 0]):
            if side and rng.random() < gaps * (1 - t):
                continue
            L = reach * (1 + fat[0 if side < 0 else 1](t)) * rng.uniform(0.72, 1.18)
            if side == 0:                                        # a bough that comes towards us: short, broad
                L, d = L * rng.uniform(0.2, 0.55), rng.choice([-1, 1])
            else:
                d = side
            bough(leaf, rng, float(mid(h)) - d * (L * 0.35 if side == 0 else 0), -h + rng.uniform(-1.5, 1.5), d, L * (
                1.5 if side == 0 else 1), (0.30 + 0.25 * (1 - t)) * rng.uniform(0.75, 1.3), min(2 + reach * 0.3, 8),
                layer + (0.5 if side == 0 else 0), 0.38 + 0.08 * t + (0.10 if side == 0 else 0) + rng.normal(0, 0.07),
                reach)
        h += max(2.0, (3.2 + height * 0.024) * (1 - 0.6 * t)) * rng.uniform(0.7, 1.4)
        layer += 1
    x = float(mid(height))
    leaf.add(np.full(6, x), -height + np.arange(6) * 1.0, layer + 2, 0.6, 0, -0.4)
    leaf.paint(pic, colours, DROP, solid)
    return pic.done()


def bough(leaf, rng, x, y, d, L, droop, fringe, depth, tone, reach):
    n = max(3, int(L * 1.7))
    s = np.sort(rng.random(n) ** 0.85)
    px, py = x + d * L * s, y + L * droop * (s ** 1.4) - 0.16 * L * np.maximum(s - 0.72, 0) * 3
    hang = fringe * (0.35 + np.sin(math.pi * np.clip(s, 0, 1) ** 0.75)) * rng.uniform(0.35, 1.0, n)
    most = int(hang.max()) + 1
    for k in range(most):                                        # rows of the fringe, from its hem up to the spine
        k = most - 1 - k
        on = hang >= k
        v = k / max(fringe, 1)
        leaf.add(px[on] + d * k * 0.28 + rng.normal(0, 0.5, on.sum()), py[on] + k, depth + 0.4 * (1 - v) + 0.1 * s[on],
                 tone + 0.26 * s[on] ** 2 - 0.36 * v + rng.normal(0, 0.05, on.sum()), d * (0.15 + 0.6 * s[on]) * min(1, L / 9),
                 -0.55 + 0.9 * v)


def scots_pine(rng, height, colours=PINE, solid=0.04, stem=1.0):
    """A long bare stem, foxy red above, and flat clouds of needles at the ends of crooked limbs."""
    W = height * 0.42 + 10
    pic = Pic(W, height + 10, W, 2)
    curve, lean = wave(rng, 3, height * 0.055, 0.3, 1.5), rng.uniform(-0.07, 0.07) * height
    c0 = curve(0.0)
    mid = lambda h: curve(np.asarray(h) / height) - c0 + lean * np.clip(np.asarray(h) / height, 0, 2) ** 1.5
    r = stem * height / 46
    leaf = Leaves(rng)
    clouds, limbs = [], []
    n = int(rng.integers(6, 9))
    start = rng.uniform(0.5, 0.62)
    for i in range(n):
        t = start + (0.95 - start) * i / (n - 1)
        s = -1 if (i + int(rng.random() < 0.2)) % 2 else 1
        L = height * (0.25 * (1 - (t - start) * 1.45)) * rng.uniform(0.6, 1.15)
        h = t * height
        x0 = float(mid(h))
        e = (x0 + s * L, -h - L * rng.uniform(0.15, 0.6))
        k = (x0 + s * L * 0.62, -h + L * rng.uniform(-0.1, 0.12))
        limbs.append((bend((x0, -h), k, e), r * rng.uniform(0.28, 0.42)))
        clouds.append((e[0], e[1] - 1, 5 + L * 0.42, 3.2 + L * 0.13))
        if L > 13:
            clouds.append((x0 + s * L * 0.55, e[1] - rng.uniform(2, 6), 4 + L * 0.27, 3 + L * 0.1))
    clouds.append((float(mid(height)), -height + 3, height * 0.085, height * 0.045))
    clouds.append((float(mid(height)) + rng.uniform(-6, 6), -height * 0.95, height * 0.12, height * 0.05))
    cy = np.mean([c[1] for c in clouds])
    crown = (float(mid(height * 0.8)), cy, height * 0.24, height * 0.22)
    for x, y, rx, ry in clouds[::2]:                             # the far side of the crown
        leaf.tuft(x * 0.72 + rng.uniform(-3, 3), y + rng.uniform(1, 5), rx * 0.95, ry * 0.95, 0, 0.16, 0.8, crown, 0.35)
    leaf.paint(pic, colours, NEEDLE, solid)
    trunk(pic, rng, mid, flare(r, 1.1, r * 0.8, 5, 0.66, height), height * 0.96, REDBARK, moss=0.22, fissure=(2, 6),
          low=(BARK, height * rng.uniform(0.35, 0.5)))
    for _ in range(3):
        h, s = rng.uniform(0.25, 0.52) * height, rng.choice([-1, 1])
        x, L = float(mid(h)), rng.uniform(4, 9)
        pic.limb([(x, -h), (x + s * L, -h - rng.uniform(-1, 3))], [0.8, 0.5], BARK, 0.35)
    for pts, w in limbs:
        pic.limb(pts, np.linspace(w, 0.55, 7), REDBARK, 0.35)
    order = np.argsort([c[1] for c in clouds])[::-1]
    for i, k in enumerate(order):
        x, y, rx, ry = clouds[k]
        m = max(2, int(rx / 3))
        for j in range(m):                                       # a cloud is a row of overlapping brushes, flat below
            q = (j + 0.5) / m * 2 - 1
            leaf.tuft(x + q * rx * 0.72 + rng.normal(0, 0.8), y - (1 - q * q) * ry * 0.6 + rng.normal(0, 0.7),
                      rx / m + 2.2, ry * 0.66 + 0.8, i + rng.random() * 0.9, 0.42 + rng.normal(0, 0.055), 0.95, crown, 0.3)
    leaf.paint(pic, colours, NEEDLE, solid)
    return pic.done()


def birch(rng, height, colours=GOLD, solid=0.03, stem=1.0):
    """White stem, dark twigs that rise and then hang, leaves in loose strings with the sky between them."""
    W = height * 0.36 + 8
    pic = Pic(W, height * 1.15 + 8, W, 2)
    curve = wave(rng, 3, height * 0.05, 0.4, 1.6)
    c0, lean = curve(0.0), rng.uniform(-0.06, 0.06) * height
    mid = lambda h: curve(np.asarray(h) / height) - c0 + lean * np.asarray(h) / height
    r = stem * height / 50
    half = flare(r, 1.0, r * 0.8, 4, 0.75, height)
    leaf = Leaves(rng)
    twigs = []
    n = int(height / 4.6)
    for i in range(n):                                           # up at a steep angle, then over and down
        t = 0.30 + 0.69 * (i + rng.random()) / n
        h, s = t * height, (-1 if i % 2 else 1)
        L = height * 0.27 * (math.sin(math.pi * min(1, (t - 0.12) * 1.02)) * 0.8 + 0.12) * rng.uniform(0.5, 1.15)
        x0, up = float(mid(h)), L * rng.uniform(0.5, 1.1)
        q = np.linspace(0, 1, 9)
        pts = np.stack([x0 + s * L * q ** 1.1, -h - up * np.sin(q * math.pi * 0.7) + L * 0.35 * q ** 3], -1)
        pts[1:] += rng.normal(0, 0.4, (8, 2))
        twigs.append((pts, int(rng.integers(0, 3))))
    crown = (float(mid(height * 0.66)), -height * 0.66, height * 0.26, height * 0.36)

    def strings(pts, depth, tone):
        for _ in range(int(3 + 0.30 * abs(pts[-1][0] - pts[0][0]))):
            k = rng.uniform(0.25, 1.0) * 8
            i = min(int(k), 7)
            x, y = pts[i] + (pts[i + 1] - pts[i]) * (k - i)
            n = int(rng.uniform(3, 6 + height * 0.05))
            j = np.arange(n)
            wob = np.cumsum(rng.normal(0, 0.45, n))
            for _ in range(2):
                leaf.add(x + wob + rng.normal(0, 1.1, n), y + j * 1.35 + rng.normal(0, 0.6, n), depth + rng.random() * 0.8,
                         tone + 0.13 * j / n + rng.normal(0, 0.08, n), 0.6 * (x - crown[0]) / crown[2] + 0.25 * wob / 3,
                         0.6 * (y - crown[1]) / crown[3] + rng.normal(0, 0.15, n))
        x, y = pts[rng.integers(4, 9)]
        leaf.tuft(x, y + 1, rng.uniform(3, 6), rng.uniform(2, 3.5), depth, tone, 0.55, crown, 0.5)

    dark = ramp("5d4a42")[0]
    for pts, layer in twigs:
        if layer == 0:
            strings(pts, 0, 0.30)
    leaf.paint(pic, colours, LEAF, solid)
    for pts, layer in twigs:                                     # most twigs pass behind the stem
        if layer < 2:
            pic.limb(pts, np.linspace(max(0.5, r * 0.26), 0.5, 9), dark, solid=0.05)
    m = trunk(pic, rng, mid, half, height * 0.97, BIRCH, fissure=(2, 9), solid=0.08)
    X, Y = pic.grid()
    h, w = pic.a.shape
    marks = noise(rng, w, h, 3.2, 1.0) + 0.25 * np.exp(Y / (height * 0.10)) + 0.12 * np.clip(-Y / height, 0, 1)
    pic.mask(m & (marks > 0.80), ramp("2c2627")[0], n=pic.n.copy(), solid=0.08)
    foot = m & (-Y < height * 0.07 + 5 * noise(rng, w, h, 2, 2))
    pic.mask(foot, shade(BARK, 0.2 + 0.4 * noise(rng, w, h, 1.5, 3)), n=pic.n.copy(), solid=0.08)

    for pts, layer in twigs:
        if layer == 2:
            pic.limb(pts, np.linspace(max(0.5, r * 0.26), 0.5, 9), dark, solid=0.05)
    for i, (pts, layer) in enumerate(twigs):
        if layer:
            strings(pts, layer + i * 0.01, 0.36 + 0.08 * layer)
    leaf.paint(pic, colours, LEAF, solid)
    return pic.done()


def far_tree(rng, height, kind):
    """A thin shape in the mist: hardly more than its outline, in two or three close tones."""
    grey = ramp("33474a", "3c5152", "475d5b")
    if kind == "spruce":
        rgba, o, ex = spruce(rng, height, grey, width=rng.uniform(0.09, 0.14), gaps=0.35, stem=0.6)
    else:
        rgba, o, ex = (scots_pine if kind == "pine" else birch)(rng, height, grey, stem=0.55)
    a = rgba[..., 3] > 0
    stem = a & ~(rgba[..., :3][:, :, None] == grey.astype(np.uint8)).all(-1).any(-1)
    rgba[stem, :3] = ramp("384a4d")[0].astype(np.uint8)
    return rgba, o, {"normal": ex["normal"] * 0.5}


def trees(seed=1):
    """near/0…5: trunks that leave the top of the screen; spruce, pine, birch: the middle woods; far/0…9: outlines."""
    out = {}
    for i in range(6):
        out[f"near/{i}"] = near_trunk(np.random.default_rng((seed, 1, i)), i)
    for i in range(4):
        out[f"canopy/{i}"] = canopy(np.random.default_rng((seed, 6, i)), i)
    for i, h in enumerate((168, 146, 124, 104, 90)):
        out[f"spruce/{i}"] = spruce(np.random.default_rng((seed, 2, i)), h, width=(0.17, 0.2, 0.18, 0.22, 0.24)[i])
    for i, h in enumerate((170, 152, 136, 118)):
        out[f"pine/{i}"] = scots_pine(np.random.default_rng((seed, 3, i)), h)
    for i, h in enumerate((150, 132, 116, 98)):
        out[f"birch/{i}"] = birch(np.random.default_rng((seed, 4, i)), h, OLIVE if i == 2 else GOLD)
    for i, h in enumerate((128, 112, 98, 84, 118, 100, 90, 104, 92, 70)):
        kind = "spruce" if i in (0, 1, 2, 3, 9) else "pine" if i < 7 else "birch"
        out[f"far/{i}"] = far_tree(np.random.default_rng((seed, 5, i)), h, kind)
    return out


# ------------------------------------------------------------------------------------------------- undergrowth

def bush(rng, W, H, colours, berries=False):
    pic = Pic(W + 8, H + 8, W + 8, 2)
    leaf, crown = Leaves(rng), (0, -H * 0.45, W, H * 0.6)
    for _ in range(9):
        s = rng.uniform(-1, 1)
        pic.limb(bend((s * 3, 0), (s * W * 0.3, -H * 0.5), (s * W * 0.8, -H * rng.uniform(0.5, 1.0) * (1 - 0.5 * s * s))),
                 np.linspace(1.0, 0.5, 7), BARK, 0.3, solid=0.05)
    n = int(W * H / 26) + 4
    edge = wave(rng, 3, 0.55, 0.6, 2.4)
    for i in range(n):
        q = i / n
        x = rng.uniform(-1, 1)
        top = H * (1 - x * x) ** 0.6 * (0.9 + float(edge(x * 0.5 + 0.5)))
        y = -top * (1 - q) * rng.uniform(0.75, 1.0) - 2
        r = rng.uniform(3, 5.5)
        leaf.mass(x * W * 0.88, y, r * 1.2, r * 0.75, i * 0.3, 0.30 + 0.12 * (1 - q) + rng.normal(0, 0.05), crown, 2.5, 0.75)
    for _ in range(int(W * 0.8)):                                # sprigs that stick out
        a = rng.uniform(math.pi * 1.04, math.pi * 1.96)
        x, y = math.cos(a) * W * 0.95, math.sin(a) * H * 1.02
        leaf.tuft(x, y, 1.8, 1.8, n * 0.3, 0.5, 0.45, crown, 0.6)
    leaf.paint(pic, colours, LEAF, 0.06)
    if berries:
        ys, xs = np.nonzero(pic.a[:-6])
        for k in rng.integers(0, len(ys), int(W * 0.9)):
            x, y = xs[k] - pic.ox, ys[k] - pic.oy
            pic.put([x, x + 1, x, x + 1], [y, y, y + 1, y + 1], RED[[3, 2, 2, 1]], solid=0.06, gloss=0.4)
    return pic.done()


def fern(rng, size):
    """Fronds that arch out of one point, leaflets along both sides, shorter towards the tip."""
    pic = Pic(size * 1.5, size * 1.5, size * 1.5, 3)
    n = int(rng.integers(7, 10))
    spread = np.linspace(-1, 1, n) + rng.normal(0, 0.09, n)
    for i in np.argsort(-np.abs(spread) + rng.uniform(0, 0.8, n)):
        s, L = spread[i], size * rng.uniform(0.75, 1.15)
        p2 = np.array([s * L * 1.12, -L * (0.98 - 0.85 * abs(s) ** 1.6)])
        pts = bend((s * 1.5, 0), (s * L * 0.42, -L * (1.12 - 0.35 * abs(s))), p2, int(L * 1.3))
        tone = rng.uniform(0.3, 0.62)
        d = np.gradient(pts, axis=0)
        d /= np.hypot(*d.T)[:, None] + 1e-6
        for k, (p, (dx, dy)) in enumerate(zip(pts, d)):
            q = k / (len(pts) - 1)
            reach = size * 0.24 * math.sin(math.pi * min(1, q * 0.86 + 0.12)) ** 0.8
            if k % 2 == 0 and q > 0.3:
                for side in (-1, 1):
                    j = np.arange(0, reach, 0.7)
                    x, y = p[0] + (side * -dy + dx * 0.55) * j, p[1] + (side * dx + dy * 0.55) * j + 0.03 * j * j
                    pic.put(x, y, shade(FERN, tone + 0.18 * j / max(reach, 1) + 0.12 * q - 0.05), solid=0.04,
                            n=(0.6 * s, side * dx * 0.5 - 0.3))
            pic.put(p[0], p[1], shade(FERN, tone - 0.2), n=(0.4 * s, -0.4), solid=0.04)
    return pic.done()


def blades(rng, n, W, H, colours, lean=0.0, cattails=0, solid=0.04):
    """Grass or reeds: single blades, each its own height, lean and tone."""
    pic = Pic(W + H, H * 1.35 + 6, W + H, 3)
    order = np.sort(rng.random(n))
    for i, q in enumerate(order):
        x0 = rng.normal(0, 0.42) * W
        h = H * rng.uniform(0.45, 1.1) * (1 - 0.35 * min(1, abs(x0) / W))
        s = lean + x0 / W * 0.35 + rng.normal(0, 0.18)
        k = np.arange(int(h) + 1)
        t = k / max(h, 1)
        x = x0 + s * h * t ** 2.1
        y = -k + np.abs(s) * h * 0.35 * t ** 4 + (1 if rng.random() < 0.4 else 0)
        tone = 0.12 + 0.5 * q + 0.32 * t + rng.normal(0, 0.05)
        pic.put(x, y, shade(colours, tone), n=(np.stack([np.full(len(t), 0.3 * np.sign(s)), -0.5 * t], -1)), solid=solid)
        if H > 14 and rng.random() < 0.5:                        # broad at the foot
            pic.put(x[:len(x) // 2] + 1, y[:len(x) // 2], shade(colours, tone[:len(x) // 2] - 0.12), solid=solid)
    for _ in range(cattails):
        x0, h, s = rng.normal(0, 0.3) * W, H * rng.uniform(0.95, 1.25), lean + rng.normal(0, 0.08)
        pts = bend((x0, 0), (x0, -h * 0.6), (x0 + s * h, -h), int(h))
        pic.put(pts[:, 0], pts[:, 1], shade(colours, 0.45), solid=solid)
        e = pts[-3]
        for dx in (0, 1):
            pic.put(np.full(6, e[0] + dx), e[1] + np.arange(6), ramp("6b4531", "553526")[dx], n=(dx - 0.4, 0), solid=0.1)
    return pic.done()


def heather(rng, W):
    pic = Pic(W + 5, 16, W + 5, 2)
    mauve = ramp("4d3547", "6c4660", "8b5c78", "a87790")
    for i in range(int(W * 3.2)):
        x = rng.uniform(-1, 1)
        h = int(rng.uniform(4, 10) * (1 - 0.6 * x * x))
        k = np.arange(h)
        s = x * 0.35 + rng.normal(0, 0.12)
        q = rng.random() * 0.25
        rgb = np.where((k > h * 0.45)[:, None], shade(mauve, 0.15 + q + 0.6 * k / h), shade(OLIVE, 0.1 + q + 0.4 * k / h))
        pic.put(x * W + s * k, -k, rgb, n=(s, -0.4), solid=0.03)
    return pic.done()


def toadstools(rng, n):
    pic = Pic(12, 12, 12, 1)
    for i in range(n):
        x, h, r = (i - (n - 1) / 2) * 5 + rng.uniform(-1, 1), int(rng.uniform(2, 7)), rng.uniform(1.8, 3.2)
        pic.limb([(x, 0), (x + 0.3, -h)], 0.6, CANVAS, 0.7, solid=0.05)
        m, d = pic.ball(x + 0.3, -h, r, r * 0.95)
        m &= pic.grid()[1] < -h + 0.2
        pic.mask(m, shade(RUST, 0.45 + 0.35 * (np.abs(d[..., 0]) < 0.45)), n=d * 0.8, gloss=0.25, solid=0.05)
    return pic.done()


def facets(rng, pic, x, y, rx, ry, colours, moss=0.4, n=11, tilt=0.0, solid=0.35, flat=0.35):
    """A boulder: the solid that is left between random cutting planes, so it has faces and edges, not a round blob."""
    X, Y = pic.grid()
    c, s = math.cos(tilt), math.sin(tilt)
    u, v = ((X - x) * c + (Y - y) * s) / rx, ((Y - y) * c - (X - x) * s) / ry
    a = np.linspace(0, 2 * math.pi, n, False) + rng.uniform(0, 0.9 * 2 * math.pi / n, n)
    z = np.where(np.arange(n) % 3 == 0, rng.uniform(0.7, 1.1, n), rng.uniform(0.0, 0.55, n))
    nx, ny = np.append(np.cos(a), 0.1), np.append(np.sin(a), -0.1)
    d, nz = np.append(rng.uniform(0.84, 1.0, n), rng.uniform(0.75, 0.9)), np.append(z, 1.0)
    k = (d - nx * u[..., None] - ny * v[..., None]) / np.maximum(nz, 1e-3)
    face = np.argmin(k, -1)
    m = (k.min(-1) > 0) & (Y < 1)
    second = np.partition(k, 1, -1)[..., 1] - k.min(-1)
    h, w = m.shape
    rough, spots = noise(rng, w, h, 5, 4, 3), noise(rng, w, h, 1.4, 1.4)
    tone = 0.30 + 0.24 * rng.random(n + 1)[face] + 0.34 * (rough - 0.4) + 0.10 * (spots - 0.5) + 0.10 * (second < 0.08)
    ln = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    fx, fy = nx / ln, ny / ln
    N = np.stack([(fx * c - fy * s)[face], (fy * c + fx * s)[face]], -1)
    N += 0.3 * np.stack([np.gradient(rough, axis=1), np.gradient(rough, axis=0)], -1) * -4
    pic.mask(m, shade(colours, tone), n=N, solid=solid)
    if moss:
        up = -N[..., 1] * 0.5 + 0.75 * noise(rng, w, h, 6, 3, 2) - 0.1 * (1 + v)
        g = m & (up > 0.80 - moss * 0.6)
        pic.mask(g, shade(MOSS, 0.15 + 0.7 * noise(rng, w, h, 2, 1.5)), n=N * 0.8, solid=solid)
    return m


def rock(rng, W, H, moss=0.4, more=2):
    pic = Pic(W * 2, H * 1.4 + 4, W * 2, 1)
    for i in range(more):
        s = rng.choice([-1, 1]) if i else 1
        facets(rng, pic, s * W * rng.uniform(0.6, 1.0), -H * 0.18, W * 0.5, H * 0.5, STONE, moss)
    facets(rng, pic, 0, -H * 0.35, W, H * 0.68, STONE, moss, tilt=rng.uniform(-0.2, 0.2))
    return pic.done()


def rings(pic, x, y, rx, ry, rng):
    """The cut end of a log."""
    m, d = pic.ball(x, y, rx, ry)
    r = np.sqrt((d * d).sum(-1))
    pic.mask(m, shade(WOOD, 0.62 + 0.18 * (np.floor(r * rx / 1.3) % 2) - 0.5 * (r > 0.86) + 0.1 * rng.random(m.shape)),
             n=(0, 0), solid=0.4)


def stump(rng, r):
    pic = Pic(r * 3, r * 2.6 + 8, r * 3, 2)
    h = r * rng.uniform(1.2, 1.7)
    trunk(pic, rng, lambda q: np.asarray(q) * 0.05, flare(r, 1, r * 0.6, 4, 0.1, h), h, BARK, 0.5, (2.5, 6), 0.4)
    roots(pic, rng, 0, r * 1.2, 4, BARK, 0.5, 0.4)
    rings(pic, h * 0.05, -h, r * 0.93, r * 0.34, rng)
    X, Y = pic.grid()                                            # where it tore instead of being cut
    e = -h - 5 * np.maximum(0, noise(rng, pic.a.shape[1], 1, 2, 1)[0] - 0.15) * (X > r * 0.25)
    pic.mask((Y > e) & (Y < -h + 1) & (X > r * 0.25) & (X < r * 0.92), shade(WOOD, 0.45 + 0.3 * noise(
        rng, pic.a.shape[1], pic.a.shape[0], 1, 5)), n=(0.4, -0.2), solid=0.4)
    leaf = Leaves(rng)
    for _ in range(3):
        leaf.tuft(rng.uniform(-r, r), -1, 3.5, 2, 1, 0.45)
    leaf.paint(pic, MOSS)
    return pic.done()


def log(rng, L, r, fallen=True):
    """A trunk on its side: bark that runs along it, moss above, the cut end to the right."""
    pic = Pic(L / 2 + 14, r * 2 + 22, L / 2 + 14, 3)
    X, Y = pic.grid()
    sag = wave(rng, 2, r * 0.5, 0.4, 1.2)
    t = (X + L / 2) / L
    c, rr = -r - 0.2 + sag(t) * fallen, r * (0.72 + 0.28 * np.clip(t, 0, 1)) if fallen else np.full_like(X, r)
    v = (Y - c) / rr
    h, w = pic.a.shape
    end = 3 * noise(rng, 1, h, 1, 2)[:, :1] * fallen
    m = (np.abs(v) <= 1) & (t > 0) & (t < 1) & (X > -L / 2 + end * 1.5)
    plates, grain = noise(rng, w, h, 9, 2.2, 2), noise(rng, w, h, 4, 1)
    tone = 0.16 + 0.5 * plates + 0.2 * (grain - 0.5)
    N = np.stack(np.broadcast_arrays(0 * X, v * 0.85 + 0.4 * np.gradient(plates, axis=0)), -1)
    pic.mask(m, shade(BARK, tone), n=N, solid=0.4)
    g = m & (0.8 * noise(rng, w, h, 7, 3, 2) - 0.32 * v > (0.45 if fallen else 0.66))
    pic.mask(g, shade(MOSS, 0.15 + 0.7 * noise(rng, w, h, 2, 1.5)), n=N * 0.8, solid=0.4)
    rings(pic, L / 2 - 0.5, float(c[0][-20] if np.ndim(c) > 1 else -r), r * 0.42, r * 0.97, rng)
    if fallen:
        for i in range(3):                                       # what is left of its branches
            x, K = (rng.uniform(0, 0.25) + (-0.44, -0.18, 0.08)[i]) * L, (13, 5, 8)[i] * rng.uniform(0.7, 1.2)
            s = rng.uniform(-1.0, 0.3)
            pic.limb([(x, -r * 1.7), (x + s * K * 0.35, -r * 1.7 - K * 0.6), (x + s * K, -r * 1.7 - K * 0.9)],
                     [1.6, 1.1, 0.5], BARK, 0.35)
        leaf = Leaves(rng)
        for _ in range(int(L / 9)):
            leaf.tuft(rng.uniform(-0.5, 0.5) * L, rng.uniform(-2, 0), rng.uniform(3, 6), 1.8, 1, 0.45, 0.7)
        leaf.paint(pic, MOSS)
    return pic.done()


def undergrowth(seed=1):
    out = {}
    new = lambda *k: np.random.default_rng((seed, 20) + k)
    for i, (W, H, c, b) in enumerate(((17, 17, OLIVE, False), (23, 15, PINE, True), (13, 21, OLIVE, False),
                                      (20, 12, RUST, False), (28, 20, PINE, False))):
        out[f"bush/{i}"] = bush(new(0, i), W, H, c, b)
    for i, s in enumerate((12, 16, 10, 20)):
        out[f"fern/{i}"] = fern(new(1, i), s)
    for i, (n, W, H, k) in enumerate(((26, 11, 26, 2), (34, 16, 21, 3), (16, 6, 32, 1), (24, 13, 15, 0))):
        out[f"reed/{i}"] = blades(new(2, i), n, W, H, REED, 0.08, k)
    for i, (n, W, H) in enumerate(((10, 4, 7), (15, 7, 6), (8, 3, 10), (20, 10, 5), (12, 5, 9), (26, 14, 7))):
        out[f"grass/{i}"] = blades(new(3, i), n, W, H, (OLIVE, FERN)[i % 2], 0.05)
    for i, W in enumerate((9, 14)):
        out[f"heather/{i}"] = heather(new(4, i), W)
    for i, n in enumerate((2, 3)):
        out[f"toadstool/{i}"] = toadstools(new(5, i), n)
    for i, (W, H, m, k) in enumerate(((16, 15, 0.45, 3), (24, 19, 0.6, 3), (9, 8, 0.3, 2), (13, 22, 0.4, 2), (6, 5, 0.2, 1),
                                      (30, 13, 0.5, 4))):
        out[f"rock/{i}"] = rock(new(6, i), W, H, m, k)
    out["stump/0"], out["stump/1"] = stump(new(7, 0), 7), stump(new(7, 1), 10)
    out["log/0"], out["log/1"] = log(new(8, 0), 82, 6.5), log(new(8, 1), 56, 4.6)
    return out


# ------------------------------------------------------------------------------------------------- the camp

LAMP = np.array([3.2, 1.5, 0.45], F32)                           # linear light, as `emit` in kor.gbuffer
EMBER = np.array([2.2, 0.55, 0.10], F32)
RUNE = np.array([0.16, 0.95, 0.85], F32)


def beam(pic, rng, p0, p1, r, colours=WOOD, tone=0.45, solid=0.3):
    """A pole or board whose grain runs along it."""
    X, Y = pic.grid()
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    along, across = ((X - p0[0]) * dx + (Y - p0[1]) * dy) / L, ((Y - p0[1]) * dx - (X - p0[0]) * dy) / L
    g = noise(rng, int(2 * r) + 4, int(L) + 4, 1.0, 9)
    m = (along >= 0) & (along <= L) & (np.abs(across) <= r)
    a, c = np.clip(along, 0, L).astype(int), np.clip(across + r, 0, 2 * r).astype(int)
    t = tone + rng.normal(0, 0.05) + 0.4 * (g[a, c] - 0.5) - 0.22 * (across > r - 1) * (r > 1)
    q = across / max(r, 1)
    pic.mask(m, shade(colours, t), n=np.stack([-dy / L * q * 0.7, dx / L * q * 0.7], -1), solid=solid)
    return m


def board(pic, rng, x0, y0, x1, y1, colours=WOOD, tone=0.45, solid=0.3, upright=False):
    if upright:
        return beam(pic, rng, ((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), abs(x1 - x0) / 2, colours, tone, solid)
    return beam(pic, rng, (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2), abs(y1 - y0) / 2, colours, tone, solid)


def lantern(pic, x, y, big=1):
    """A little cage of iron with a flame in it; (x, y) is the ring it hangs from."""
    iron = ramp("2e2a2c", "4a4344")
    w = 1 + big
    pic.put([x], [y], iron[1], solid=0.0)
    X = np.arange(-w, w + 1)
    pic.put(x + X[1:-1], np.full(len(X) - 2, y + 1), iron[0], solid=0.0, gloss=0.5)
    pic.put(x + X, np.full(len(X), y + 2), iron[1], solid=0.0, gloss=0.5)
    h = 2 + big
    for j in range(h):
        core = np.maximum(0, 1 - np.abs(X) / (w + 0.5))[:, None]
        rgb = np.where(np.abs(X)[:, None] == w, ramp("9c6a34")[0], ramp("ffd98a")[0] * core + ramp("f0a04a")[0] * (1 - core))
        pic.put(x + X, np.full(len(X), y + 3 + j), rgb, solid=0.0, glow=LAMP * (0.35 + 0.9 * core))
    pic.put(x + X, np.full(len(X), y + 3 + h), iron[0], solid=0.0, gloss=0.5)


def tent(rng):
    """Canvas over a ridge pole, open in front; folds where it hangs, patches, a red pennant."""
    pic = Pic(34, 44, 40, 2)
    X, Y = pic.grid()
    ridge0, ridge1, foot = (-11, -30), (19, -27), 0
    cloth = noise(rng, pic.a.shape[1], pic.a.shape[0], 3, 9)
    beam(pic, rng, (-11, 0), (-10.5, -35), 0.8, tone=0.4)
    k = np.linspace(0, 1, 9)                                     # the long side: ridge sags, hem is pegged in scallops
    top = np.stack([ridge0[0] + 30 * k, ridge0[1] + 3 * k + 2.2 * np.sin(math.pi * k)], -1)
    hem = np.stack([5 + 31 * k, foot - 1.6 * np.abs(np.sin(k * math.pi * 4))], -1)
    m = pic.poly(np.concatenate([top, hem[::-1]]))
    u = (X - (ridge0[0] + (Y - ridge0[1]) * 16 / 30)) / 30           # along the cloth, 0 … 1
    f = np.sin(u * 2 * math.pi * 4 + 0.8 + 2 * cloth)
    down = np.clip((Y + 30) / 30, 0, 1)
    pic.mask(m, shade(CANVAS, 0.52 + 0.16 * f * down + 0.35 * (cloth - 0.5)),
             n=np.stack(np.broadcast_arrays(0.30 + 0.35 * np.cos(u * 25 + 1.6) * down, -0.45), -1), solid=0.12)
    front = [(-30, 0), (-24, -10), (-17, -21), ridge0, (-5, -19), (1, -9), (5, 0)]
    m = pic.poly(front)
    pic.mask(m, shade(CANVAS, 0.40 + 0.4 * (cloth - 0.5) + 0.12 * np.sin(X * 0.9 + Y * 0.12)), n=(-0.35, -0.15), solid=0.12)
    gape = pic.poly([(-17, 0), (-14, -12), (-11, -25), (-8.5, -13), (-6, 0)])
    pic.mask(gape, shade(ramp("1f191b", "2b2220", "3b2d26"), np.clip(1 + Y / 16, 0, 0.99) * np.ones_like(X)), solid=0.02)
    pic.poly(front)
    for a, b in (((-17.5, 0), (-11.5, -25)), ((-5.5, 0), (-10.6, -25))):     # flaps folded back
        beam(pic, rng, a, b, 1.1, CANVAS, 0.8, 0.1)
    pic.mask(pic.poly([(13, -14), (18, -14), (19, -9), (14, -9)]), shade(RED, 0.35 + 0.5 * cloth), n=(0.3, -0.45), solid=0.12)
    for x0, y0, x1 in ((-30, -4, -34), (-26, -9, -33), (35, -4, 39)):       # guy ropes
        k = np.linspace(0, 1, 12)
        pic.put(x0 + (x1 - x0) * k, y0 * (1 - k) - 1, CANVAS[1], solid=0.0)
    k = np.arange(9)
    for j in range(4):                                           # the pennant
        on = k < 9 - 1.6 * abs(j - 1.5)
        pic.put(-10 + k[on], -36 + j + np.round(np.sin(k[on] * 0.7)), shade(RED, 0.75 - 0.06 * k[on]), n=(0, -0.1), solid=0.05)
    return pic.done()


def fire_ring(rng):
    """Stones around charred logs and embers; the flame itself is a shader's work."""
    pic = Pic(16, 14, 16, 3)
    for x in (-9, -5, 0, 5, 9):
        facets(rng, pic, x + rng.uniform(-1, 1), -2.5, 2.7, 2.2, STONE[:4], 0)
    coal = ramp("1d1717", "2a2020", "3a2a26", "57352a")
    for p, q in (((-7, -1), (3, -8)), ((7, -1), (-2, -8.5)), ((-5, -2), (6, -4)), ((0, -1), (1, -9))):
        beam(pic, rng, p, q, 1.3, coal, 0.5, 0.05)
    hot = noise(rng, 32, 17, 2, 1.5) > 0.42
    Y, X = np.nonzero(hot & pic.a & (np.abs(pic.grid()[0]) < 6) & (pic.grid()[1] > -5))
    pic.put(X - pic.ox, Y - pic.oy, ramp("d8602a", "f0964a")[rng.integers(0, 2, len(X))], solid=0.0,
            glow=EMBER * rng.uniform(0.4, 1.2, len(X))[:, None].astype(F32))
    for x in (-11, -7, -2, 3, 7, 11):
        facets(rng, pic, x + rng.uniform(-0.7, 0.7), -0.6, rng.uniform(2.3, 3.3), 2.6, STONE[:5], 0.1)
    return pic.done()


def pole_lantern(rng):
    pic = Pic(8, 42, 16, 2)
    beam(pic, rng, (0, 1), (0.6, -36), 1.2, tone=0.4)
    beam(pic, rng, (-3, -33), (11, -36.5), 0.8, tone=0.5)
    beam(pic, rng, (1, -27), (6, -34.5), 0.6, tone=0.35)
    lantern(pic, 9, -34, 1)
    for x in (-3, 3):
        facets(rng, pic, x, -0.8, 2.6, 2.2, STONE, 0.4)
    return pic.done()


def crate(pic, rng, x, y, w, h, tone=0.5):
    for i in range(max(2, round(h / 4))):
        k = max(2, round(h / 4))
        board(pic, rng, x, y - h + i * h / k, x + w, y - h + (i + 1) * h / k, tone=tone + rng.normal(0, 0.07))
    board(pic, rng, x, y - h, x + 2, y, tone=tone + 0.15, upright=True)
    board(pic, rng, x + w - 2, y - h, x + w, y, tone=tone + 0.12, upright=True)
    pic.put([x, x + w - 1], [y - h + 1, y - h + 1], ramp("35312f")[0], gloss=0.6, solid=0.3)


def barrel(pic, rng, x, y, w, h):
    X, Y = pic.grid()
    half = w / 2 * (0.84 + 0.16 * np.sqrt(np.clip(1 - ((Y - y + h / 2) / (h / 2 + 1)) ** 2, 0, 1)))
    u = (X - x) / half
    m = (np.abs(u) <= 1) & (Y > y - h) & (Y < y)
    stave = np.floor(np.arcsin(np.clip(u, -1, 1)) * 2.6 + 9).astype(int)
    pic.mask(m, shade(WOOD, 0.34 + 0.2 * rng.random(20)[stave] + 0.2 * (noise(rng, *m.shape[::-1], 1, 5) - 0.5)),
             n=np.stack(np.broadcast_arrays(u * 0.85, 0 * Y), -1), solid=0.3)
    hoop = m & ((np.abs(Y - y + h * 0.78) < 0.6) | (np.abs(Y - y + h * 0.2) < 0.6))
    pic.mask(hoop, ramp("4d4a4c")[0], n=np.stack(np.broadcast_arrays(u * 0.85, 0 * Y), -1), solid=0.3, gloss=0.6)
    pic.mask(m & (Y < y - h + 1), WOOD[4], n=(0, -0.7), solid=0.3)


def stores(rng, kind):
    pic = Pic(26, 32, 26, 1)
    if kind == 0:
        crate(pic, rng, -13, 0, 13, 12)
        crate(pic, rng, 1, 0, 11, 9, 0.42)
        crate(pic, rng, -10, -12, 10, 8, 0.58)
        m = pic.poly([(-1, -9), (2, -10), (11, -10), (13, -8), (12.5, -3), (10, -5), (7, -3), (4, -5.5), (0, -4)])
        pic.mask(m, shade(RED, 0.4 + 0.4 * noise(rng, *m.shape[::-1], 2, 5)), n=(0.1, -0.4), solid=0.3)
    elif kind == 1:
        barrel(pic, rng, -5, 0, 11, 14)
        crate(pic, rng, 2, 0, 10, 8)
        m, d = pic.ball(7, -11, 4.2, 3.6)
        pic.mask(m, shade(CANVAS, 0.45 + 0.3 * noise(rng, *m.shape[::-1], 2, 2)), n=d * 0.8, solid=0.3)
        pic.put([7, 8, 7], [-15, -16, -16], CANVAS[1], solid=0.1)
    else:                                                        # split firewood
        for j, n in enumerate((6, 5, 4)):
            for i in range(n):
                x, y = (i - (n - 1) / 2) * 4.6 + rng.uniform(-0.4, 0.4), -2.2 - j * 3.9
                m, d = pic.ball(x, y, 2.5, 2.4)
                pic.mask(m, BARK[2], n=d * 0.6, solid=0.4)
                m, d = pic.ball(x, y, 1.8, 1.7)
                pic.mask(m, WOOD[int(rng.integers(3, 6))], solid=0.4)
    return pic.done()


def palisade(rng, kind):
    """Sharpened trunks, lashed to two rails. 24 px wide: pieces stand side by side."""
    pic = Pic(12, 46, 12, 2)
    xs = np.linspace(-9.6, 9.6, 5)
    for x in xs + 2.4:                                           # those behind fill the gaps
        if x < 11:
            beam(pic, rng, (x, 1), (x, -28 - rng.uniform(0, 3)), 1.6, BARK, 0.2, 0.5)
    for i, x in enumerate(xs):
        h = 34 + rng.uniform(-3, 3) - (9 if kind == 2 and i in (2, 3) else 0)
        lean = rng.normal(0, 0.5)
        beam(pic, rng, (x, 1), (x + lean, -h), 2.35, BARK, 0.48 + rng.normal(0, 0.06), 0.5)
        pic.mask(pic.poly([(x + lean - 2.4, -h), (x + lean + 0.4, -h - 6), (x + lean + 2.4, -h)]),
                 WOOD[4 - i % 2], n=(0.1 if i % 2 else -0.2, -0.3), solid=0.5)
    for y in (-9, -24):
        beam(pic, rng, (-12, y), (12, y - 0.01), 1.3, WOOD, 0.4, 0.5)
        for x in xs:
            pic.put([x - 1, x, x + 1, x], [y - 1, y, y + 1, y - 2], CANVAS[1], n=(0, -0.2), solid=0.5)
    if kind == 1:                                                # a round shield hangs there
        for r, c in ((5.2, WOOD[1]), (4.3, RED[2]), (1.6, ramp("8b8a88")[0])):
            m, d = pic.ball(0.5, -17, r)
            pic.mask(m, c, n=d * 0.4, solid=0.5, gloss=0.7 if r < 2 else 0.1)
        pic.put(0.5 + np.arange(-3, 4), np.full(7, -17), CANVAS[3], solid=0.5)
    return pic.done()


def tower(rng):
    """Four legs, crossed braces, a platform with a roof of bark shingles, a ladder, a lamp for the watch."""
    pic = Pic(28, 84, 28, 2)
    deck, eaves = -44, -62
    for x0, x1 in ((-8, -6.5), (9.5, 7.5)):                      # the legs behind
        beam(pic, rng, (x0, 0), (x1, deck), 1.1, BARK, 0.25, 0.1)
    for a, b in (((-13, -3), (11, -22)), ((13, -3), (-11, -22)), ((-11, -23), (10, -42)), ((11, -23), (-10, -42))):
        beam(pic, rng, a, b, 0.8, WOOD, 0.28, 0.1)
    for s in (-1, 1):
        beam(pic, rng, (s * 14.5, 1), (s * 10.5, eaves), 1.6, BARK, 0.5, 0.2)
    beam(pic, rng, (-13, -22), (13, -22.3), 1.1, WOOD, 0.4, 0.2)
    for x in (1.0, 6.5):                                         # the ladder
        beam(pic, rng, (x, 0), (x - 1.5, deck), 0.6, WOOD, 0.62, 0.1)
    for y in np.arange(-4, deck, -4):
        pic.put(np.arange(1, 6) - y * -0.034, np.full(5, y), WOOD[4], n=(0, -0.3), solid=0.1)
    pic.mask(pic.poly([(-10, deck), (-9.5, eaves), (9.5, eaves), (10, deck)]), ramp("2a2222")[0], solid=0.0)
    lantern(pic, -4, eaves + 1, 0)
    board(pic, rng, -16, deck - 1, 16, deck + 2, tone=0.5)
    for x in (-15, -8.5, -2, 4.5, 11):                           # the parapet
        board(pic, rng, x, deck - 9 + rng.uniform(-1, 1), x + 5.2, deck - 1, tone=0.45 + rng.normal(0, 0.08), upright=True)
    beam(pic, rng, (-16, deck - 6), (16, deck - 6.01), 0.9, WOOD, 0.6)
    X, Y = pic.grid()                                            # the roof, course by course from the eaves up
    for j in range(5):
        y, w, up = eaves + 2 - j * 3.2, 17.5 * (1 - j / 5.6), 4.6
        drop = np.array([rng.uniform(0, 1.8) for _ in range(16)])[np.clip((X + 24) / 3.2, 0, 15).astype(int)]
        m = (np.abs(X + 0.2 * j) < w + (Y - y) * 0.5) & (Y < y + drop - 0.4) & (Y > y - up)
        t = rng.random(40)[np.clip((X + 24 + j * 1.6) / 3.2, 0, 39).astype(int)]
        pic.mask(m, shade(BARK, 0.35 + 0.35 * t - 0.25 * (Y > y - 0.8)), n=np.stack(
            np.broadcast_arrays(X / 30, np.full_like(Y, -0.5)), -1), solid=0.3)
        g = m & (noise(rng, *m.shape[::-1], 5, 2) > 0.66)
        pic.mask(g, shade(MOSS, 0.2 + 0.5 * t), n=(0, -0.5), solid=0.3)
    beam(pic, rng, (-0.8, eaves - 13), (-0.6, eaves - 20), 0.6, WOOD, 0.4, 0.1)
    return pic.done()


def jetty(rng):
    """Boards on posts over the water. The origin is at its left end, at the height of the bank."""
    pic = Pic(3, 16, 74, 26)
    for x in (12, 36, 60):                                       # far posts
        beam(pic, rng, (x + 3, 20), (x + 3, -1), 1.1, BARK, 0.18, 0.15)
    for x in (9, 33, 57):
        beam(pic, rng, (x, 25), (x, -7 if x != 33 else 0), 1.6, BARK, 0.42, 0.25)
        pic.put([x - 1, x, x + 1], [-7 if x != 33 else 0] * 3, WOOD[4], n=(0, -0.6), solid=0.25)
    x = 0.0
    while x < 68:                                                # boards seen from the edge, none quite level
        w = rng.uniform(4, 6.5)
        dy = rng.uniform(-0.6, 0.6)
        board(pic, rng, x, dy - 1, x + w - 0.4, dy + 1.4, tone=0.55 + rng.normal(0, 0.1))
        x += w
    beam(pic, rng, (0, 3), (68, 3.3), 1.0, WOOD, 0.25, 0.25)
    for x in (9, 57):                                            # rope around the post heads
        pic.put([x - 1, x, x + 1, x - 1, x, x + 1], [-4, -4, -4, -3, -3, -3], CANVAS[[1, 2, 1, 2, 1, 0]], solid=0.25)
    k = np.linspace(0, 1, 60)
    pic.put(9 + 48 * k, -4 + 4.5 * np.sin(math.pi * k), CANVAS[1], solid=0.05)
    return pic.done()


def boat(rng):
    pic = Pic(26, 14, 26, 6)
    X, Y = pic.grid()
    u = X / 23
    rim = -4 - 3.2 * np.abs(u) ** 2.4
    keel = 4.2 * (1 - np.abs(u) ** 3.2) ** 0.7 - 0.6
    pic.mask((np.abs(u) < 0.95) & (Y > rim - 1.4) & (Y < rim + 0.5), WOOD[0], solid=0.2)
    for x in (-10, 1, 11):
        board(pic, rng, x, -6, x + 3, -4.2, tone=0.6)
    v = (Y - rim) / np.maximum(keel - rim, 1)
    m = (np.abs(u) < 1) & (v >= 0) & (v <= 1)
    strake = np.clip(v * 4, 0, 3).astype(int)
    pic.mask(m, shade(WOOD, 0.2 + 0.1 * rng.random(4)[strake] + 0.13 * ((v * 4) % 1 < 0.6) + 0.3 * (noise(
        rng, *m.shape[::-1], 7, 1) - 0.4)), n=np.stack(np.broadcast_arrays(u * 0.5, 0.2 + v * 0.5), -1), solid=0.3)
    pic.mask(m & (Y < rim + 1.1), WOOD[4], n=(0, -0.5), solid=0.3)
    beam(pic, rng, (-6, -9), (19, -5), 0.6, WOOD, 0.75, 0.1)
    return pic.done()


def camp(seed=1):
    new = lambda *k: np.random.default_rng((seed, 30) + k)
    out = {"tent": tent(new(0)), "campfire": fire_ring(new(1)), "seat/0": log(new(2), 24, 3.4, False),
           "seat/1": log(new(3), 17, 3.0, False), "lantern_pole": pole_lantern(new(4)), "tower": tower(new(5)),
           "jetty": jetty(new(6)), "boat": boat(new(7))}
    for i in range(3):
        out[f"stores/{i}"] = stores(new(8, i), i)
        out[f"palisade/{i}"] = palisade(new(9, i), i)
    return out


# ------------------------------------------------------------------------------------------------- ruins

def blocks(rng, row, col):
    """Masonry: a tone per stone and a dark joint, from two coordinates that count stones."""
    r = np.floor(row).astype(int)
    c = np.floor(col + 0.5 * (r % 2)).astype(int)
    fr, fc = row - r, (col + 0.5 * (r % 2)) - c
    t = rng.random((97, 89))[r % 97, c % 89]
    return t, fr, fc


def ivy(rng, leaf, x, y, n, L):
    for _ in range(n):
        m = int(L * rng.uniform(0.4, 1.1))
        j = np.arange(m)
        wob = np.cumsum(rng.normal(0, 0.55, m)) + rng.normal(0, 3)
        for _ in range(2):
            leaf.add(x + wob + rng.normal(0, 0.9, m), y + j, 1 + rng.random(), 0.3 + 0.3 * rng.random(m), 0.1 * wob, -0.2)


def arch(rng):
    """What is left of a bridge or a gate: one pillar whole, the ring broken off past its crown, stones in the grass."""
    pic = Pic(56, 86, 60, 3)
    X, Y = pic.grid()
    h, w = pic.a.shape
    X2, Y2 = np.broadcast_to(X, (h, w)), np.broadcast_to(Y, (h, w))
    rough, pit = noise(rng, w, h, 4, 4, 3), noise(rng, w, h, 1.3, 1.3)
    R0, R1, cy = 23.0, 34.0, -38.0
    r, a = np.hypot(X, Y - cy), np.arctan2(-(Y - cy), X)         # the angle grows from the right side over the crown
    left = (X < -R0 + 0.0) & (X > -R1 - 1.5) & (Y > cy) & (Y < 1)
    right = (X > R0) & (X < R1 + 1.5) & (Y > cy + 14 + 5 * rough + 0.5 * (X - R0)) & (Y < 1)
    ring = (r > R0 - 0.5) & (r < R1 + 0.5) & (Y <= cy) & (a > 1.02 + 0.16 * rough + 0.10 * (np.floor((r - R0) / 6) % 2))
    wall = (Y <= cy + 4) & (r >= R1) & (X < -2 - 0.3 * (Y - cy + 34) + 5 * rough) & (X > -R1 - 1.5) & (
        Y > cy - 38 + 10 * rough + 0.25 * (X + 34))
    for m, row, col in ((wall, (Y2 + 90) / 6.0, (X2 + 60) / 9.0), (left | right, (Y2 + 90) / 7.0, (X2 + 64.5) / 8.2),
                        (ring, (r - R0) / 6.1, a * 4.4)):
        t, fr, fc = blocks(rng, row, col)
        gap = (fr < 0.17) | (fc < 0.12)
        tone = 0.42 + 0.26 * (t - 0.4) + 0.42 * (rough - 0.5) + 0.14 * (pit - 0.5) - 0.3 * gap
        N = np.stack([np.clip(fc - 0.55, -0.5, 0.5) * 0.9, np.clip(fr - 0.58, -0.5, 0.5) * 0.9], -1) - 0.0
        pic.mask(m, shade(STONE, tone), n=N, solid=0.5)
    ledge = (Y > cy - 1) & (Y < cy + 2) & (X > -R1 - 4) & (X < -R0 + 2)       # where the arch springs
    pic.mask(ledge, shade(STONE, 0.6 + 0.3 * (rough - 0.5)), n=(0, -0.4), solid=0.5)
    above = np.vstack([np.zeros((2, w), bool), pic.a[:-2]])
    g = pic.a & (noise(rng, w, h, 6, 5, 2) + 0.35 * ~above + 0.10 * (Y > -9) > 0.74)
    pic.mask(g, shade(MOSS, 0.15 + 0.7 * noise(rng, w, h, 2, 1.5)), n=pic.n * 0.7, solid=0.5)
    leaf = Leaves(rng)
    ivy(rng, leaf, -30, -66, 5, 38)
    ivy(rng, leaf, -8, -72, 3, 14)
    ivy(rng, leaf, 28, -25, 2, 12)
    leaf.paint(pic, OLIVE, LEAF, 0.05)
    for x, W, H in ((14, 5, 4), (43, 7, 5), (51, 4, 3), (-41, 5, 4)):
        facets(rng, pic, x, -H * 0.4, W, H, STONE, 0.5, 8)
    return pic.done()


def pillar(rng):
    """A drum column that lost its upper half."""
    pic = Pic(14, 44, 16, 2)
    X, Y = pic.grid()
    h, w = pic.a.shape
    rough = noise(rng, w, h, 4, 4, 2)
    u = X / 6.2
    m = (np.abs(u) <= 1) & (Y > -35 + 9 * rough + 0.8 * X) & (Y < 0)
    fr = ((Y + 60) / 9.5) % 1
    N = np.stack(np.broadcast_arrays(u * 0.85 + 0.25 * np.cos(np.arcsin(np.clip(u, -1, 1)) * 7), 0.3 * (fr - 0.5)), -1)
    pic.mask(m, shade(STONE, 0.5 + 0.4 * (rough - 0.5) - 0.3 * (fr < 0.11) - 0.10 * (np.sin(np.arcsin(
        np.clip(u, -1, 1)) * 7) > 0.3)), n=N, solid=0.5)
    pic.mask((np.abs(X) < 9) & (Y > -4.5), shade(STONE, 0.55 + 0.4 * (rough - 0.5)), n=(0, -0.2), solid=0.5)
    g = pic.a & (noise(rng, w, h, 4, 5, 2) + 0.12 * (Y > -7) > 0.68)
    pic.mask(g, shade(MOSS, 0.2 + 0.6 * rough), n=pic.n * 0.7, solid=0.5)
    return pic.done()


def standing_stone(rng, H, W, marks):
    """A tall slab set up by somebody; the marks on it glow faintly."""
    pic = Pic(W * 2 + 4, H + 6, W * 2 + 4, 2)
    lean = rng.uniform(-0.09, 0.09)
    m = facets(rng, pic, lean * H * 0.5, -H * 0.47, W, H * 0.56, STONE, 0.28, 13, lean)
    foot = m & (-pic.grid()[1] < 5 + 5 * noise(rng, *m.shape[::-1], 4, 2))
    pic.mask(foot, shade(MOSS, 0.15 + 0.6 * noise(rng, *m.shape[::-1], 2, 1.5)), n=pic.n * 0.7, solid=0.35)
    signs = (["..#..", ".#.#.", "#...#", ".#.#.", "..#..", "..#..", "#####"], ["#...#", ".#.#.", "..#..", "..#..", "..#.."],
             [".###.", "#...#", "#.#.#", "#..#.", ".#..."], ["#.#.#", "#.#.#", ".###.", "..#..", "..#.."])
    y = -H * 0.80
    for k in range(marks):
        s = signs[k % 4]
        Y, X = np.nonzero(np.array([[c == "#" for c in row] for row in s]))
        q = rng.uniform(0.45, 1.0)
        pic.put(X - 2 - y * lean, y + Y, ramp("6fc7b8")[0] * q + STONE[2] * (1 - q), n=(0, 0), solid=0.1, glow=RUNE * 0.55 * q)
        y += len(s) + 2
    return pic.done()


def ruins(seed=1):
    new = lambda *k: np.random.default_rng((seed, 40) + k)
    return {"arch": arch(new(0)), "pillar": pillar(new(1)), "menhir/0": standing_stone(new(2), 42, 8, 3),
            "menhir/1": standing_stone(new(3), 28, 7, 2), "menhir/2": standing_stone(new(4), 19, 6, 0)}


# ------------------------------------------------------------------------------------------------- looking at it

def save_png(path, rgb):
    """(h, w, 3 or 4) uint8 → a PNG, without needing an image library."""
    a = np.ascontiguousarray(rgb, np.uint8)
    h, w, n = a.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, -1)], 1).tobytes()
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if n == 3 else 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def contact_sheet(sprites, width=640, zoom=3, back=(112, 122, 126), black=False, pad=4):
    """All sprites on one page, standing on their shelves. black: outlines only, to see whether they still read."""
    shelves, row, x = [], [], pad
    for name, s in sprites.items():
        w = s[0].shape[1]
        if row and x + w + pad > width:
            shelves.append(row)
            row, x = [], pad
        row.append((x, s))
        x += w + pad
    shelves.append(row)
    hs = [max(s[0].shape[0] for _, s in r) + pad for r in shelves]
    page = np.empty((sum(hs) + pad, width, 3), np.uint8)
    page[:] = back
    y = 0
    for r, h in zip(shelves, hs):
        y += h
        for x, (rgba, _, _) in r:
            a = rgba[..., 3:] / 255
            v = page[y - rgba.shape[0]:y, x:x + rgba.shape[1]]
            v[:] = v * (1 - a) + (0 if black else rgba[..., :3]) * a
    return page.repeat(zoom, 0).repeat(zoom, 1)
