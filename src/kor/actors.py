"""Sprites that live on the GPU: `Actors` holds position, velocity, clip and so on as columns there, and the kernels do the
rest: which frame a clip shows now, where things have moved to, how the wind bends them. What doesn't change costs nothing.

How they draw. Every actor has a rank (z, then age). The canvas is split into tiles, and each tile has one bit per rank: an actor
sets its bit in the tiles it touches. That sorts them for free: a pixel walks its tile's bits from the highest rank down, blending
front to back, and stops at the first opaque texel, so thirty layers cost little more than the few in front. A second level of
bits skips the empty words. No list can overflow, no write races, and three launches of a fixed size."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .gbuffer import Surface, put_surface
from .launch import launch
from .util import F32
from .wind import Wind, WindState, wind_at

TILE = 16
AREA = TILE * TILE
vec8 = wp.types.vector(length=8, dtype=float)
vec12 = wp.types.vector(length=12, dtype=float)
vec16 = wp.types.vector(length=16, dtype=float)

# The columns, on the host and on the device: one array, column after column, so that neighbours that change together (x and y)
# travel as one block. `order`: the slot of the actor with this rank (not per actor, but it changes when y-sorting does).
COLS = ("order", "x", "y", "vx", "vy", "since", "clip", "start", "rate", "flip", "alpha", "flash", "glow", "r", "g", "b", "lit",
        "sx", "sy", "angle", "sway", "far")
C = {name: i for i, name in enumerate(COLS)}
C_ORDER, C_X, C_Y, C_VX, C_VY, C_SINCE, C_CLIP, C_START, C_RATE, C_FLIP, C_ALPHA, C_FLASH, C_GLOW, C_R, C_G, C_B, C_LIT, C_SX, \
    C_SY, C_ANGLE, C_SWAY, C_FAR = range(len(COLS))             # (constants, for the kernels)
DEFAULT = np.array([c in ("rate", "alpha", "glow", "r", "g", "b", "lit", "sx", "sy") for c in COLS], F32)
TIMES = ("since", "start")                                    # kept as float64 on the host: see _times()
BRIDGE = 16384                                                # floats sent for nothing rather than starting another copy
EPOCH = 1024.0                                                # seconds after which times are counted from a new zero


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return 31 - __clz((int)m);
#else
    int b = 0;
    if (m >> 16) { b += 16; m >>= 16; }
    if (m >> 8) { b += 8; m >>= 8; }
    if (m >> 4) { b += 4; m >>= 4; }
    if (m >> 2) { b += 2; m >>= 2; }
    return b + (int)(m >> 1);
#endif
""")
def top_bit(m: wp.uint32) -> int:
    """The position of the highest bit set; m must not be 0."""
    ...


@wp.kernel
def k_unmark(bits: wp.array(dtype=wp.uint32)):
    bits[wp.tid()] = wp.uint32(0)


@wp.kernel
def k_place(cols: wp.array2d(dtype=float), n: int, clips: wp.array(dtype=wp.vec4), frames: wp.array(dtype=vec8), t: float,
            camera: wp.vec2, wind: WindState, blows: int, W: int, H: int, tw: int, words: int, sums: int,
            geo: wp.array(dtype=vec16), look: wp.array(dtype=vec12), bits: wp.array(dtype=wp.uint32)):
    """One thread per rank: what the actor looks like now, and in which tiles."""
    k = wp.tid()
    if k >= n:
        return
    i = int(cols[C_ORDER, k])
    clip = int(cols[C_CLIP, i])
    alpha = cols[C_ALPHA, i]
    if clip < 0 or alpha <= 0.0:
        return

    c = clips[clip]                                         # first frame, count, seconds in all, loops?
    age = (t - cols[C_START, i]) * cols[C_RATE, i]
    if c[3] > 0.0:
        age = age - wp.floor(age / c[2]) * c[2]
    f = int(c[0])
    last = f + int(c[1]) - 1
    while f < last and age >= frames[f][6]:
        f = f + 1
    fr = frames[f]                                          # u v w h · origin · when it ends
    w = fr[2]
    h = fr[3]
    sx = cols[C_SX, i]
    sy = cols[C_SY, i]
    if w <= 0.0 or sx == 0.0 or sy == 0.0:
        return
    if cols[C_FLIP, i] != 0.0:
        sx = -sx

    dt = t - cols[C_SINCE, i]
    wx = cols[C_X, i] + cols[C_VX, i] * dt
    x = wx - camera[0]
    y = cols[C_Y, i] + cols[C_VY, i] * dt - camera[1]
    ox = fr[4]
    oy = fr[5]
    co = float(1.0)
    si = float(0.0)
    if cols[C_ANGLE, i] != 0.0:
        co = wp.cos(cols[C_ANGLE, i])
        si = wp.sin(cols[C_ANGLE, i])
    else:                                                   # texel edges on pixel edges, as in SpriteBatch
        x = wp.floor(x + 0.5)
        y = wp.floor(y + 0.5)
        if wp.abs(sx) == 1.0 and wp.abs(sy) == 1.0:
            ox = wp.floor(ox)

    # the box around the (possibly rotated) rectangle: centre ± |cos|,|sin| extents
    mx = (0.5 * w - ox) * sx
    my = (0.5 * h - oy) * sy
    hx = 0.5 * w * wp.abs(sx)
    hy = 0.5 * h * wp.abs(sy)
    cx = x + co * mx - si * my
    cy = y + si * mx + co * my
    ex = wp.abs(co) * hx + wp.abs(si) * hy
    ey = wp.abs(si) * hx + wp.abs(co) * hy
    bend = float(0.0)
    if blows != 0 and cols[C_SWAY, i] != 0.0:
        bend = cols[C_SWAY, i] * wind_at(wind, wx)
        e = (wp.abs(cy - y) + ey) / (2.0 * hy)
        reach = wp.abs(bend) * e * e + 1.0
        ex = ex + reach
    if not (cx + ex > 0.0 and cx - ex < float(W) and cy + ey > 0.0 and cy - ey < float(H)):
        return                                              # out of sight (or not a number)

    geo[k] = vec16(x, y, ox, oy, co / sx, si / sx, -si / sy, co / sy, fr[0], fr[1], w, h, bend, 0.5 / hy, 0.0, 0.0)
    flash = wp.clamp(cols[C_FLASH, i], 0.0, 1.0)
    look[k] = vec12(cols[C_R, i], cols[C_G, i], cols[C_B, i], wp.min(alpha, 1.0), flash, cols[C_LIT, i] * (1.0 - flash),
                    cols[C_GLOW, i] * (1.0 - flash), cols[C_FAR, i], co * wp.sign(sx), si * wp.sign(sx),
                    wp.sign(sx) * wp.sign(sy), 0.0)

    tx0 = wp.max(int(cx - ex), 0) // TILE                    # (int() rounds towards 0: fine left of and above the canvas)
    ty0 = wp.max(int(cy - ey), 0) // TILE
    tx1 = wp.min(int(wp.ceil(cx + ex)) - 1, W - 1) // TILE
    ty1 = wp.min(int(wp.ceil(cy + ey)) - 1, H - 1) // TILE
    word = k // 32
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            base = (ty * tw + tx) * (sums + words)
            wp.atomic_or(bits, base + word // 32, wp.uint32(1) << wp.uint32(word % 32))
            wp.atomic_or(bits, base + sums + word, wp.uint32(1) << wp.uint32(k % 32))


@wp.kernel
def k_actors(g: Surface, geo: wp.array(dtype=vec16), look: wp.array(dtype=vec12), bits: wp.array(dtype=wp.uint32),
             tw: int, words: int, sums: int, colour: wp.array2d(dtype=wp.vec4), matter: wp.array2d(dtype=wp.vec4),
             glow: wp.array2d(dtype=wp.vec4), has_matter: int, has_glow: int):
    """One thread per pixel, a tile's pixels next to each other: they read the same actors."""
    tile, q = wp.tid()
    j = (tile % tw) * TILE + q % TILE
    i = (tile // tw) * TILE + q // TILE
    if j >= g.W or i >= g.H:
        return
    base = tile * (sums + words)
    px = float(j) + 0.5
    py = float(i) + 0.5
    thru = float(1.0)                                       # how much is still seen of what lies behind
    albedo = wp.vec3(0.0, 0.0, 0.0)
    emit = wp.vec3(0.0, 0.0, 0.0)
    normal = wp.vec2(0.0, 0.0)
    rest = wp.vec4(0.0, 0.0, 0.0, 0.0)                      # lit, gloss, solid, far
    s = int(sums) - 1
    while s >= 0 and thru > 0.0:
        m1 = wp.uint32(bits[base + s])
        while m1 != wp.uint32(0) and thru > 0.0:
            b1 = top_bit(m1)
            m1 = m1 ^ (wp.uint32(1) << wp.uint32(b1))
            word = s * 32 + b1
            m0 = wp.uint32(bits[base + sums + word])
            while m0 != wp.uint32(0) and thru > 0.0:
                b0 = top_bit(m0)
                m0 = m0 ^ (wp.uint32(1) << wp.uint32(b0))
                k = word * 32 + b0
                a = geo[k]
                dx = px - a[0]
                dy = py - a[1]
                if a[12] != 0.0:                            # the wind shifts whole rows by whole pixels
                    e = dy * a[13]
                    dx = dx - wp.floor(a[12] * e * e + 0.5)
                u = a[4] * dx + a[5] * dy + a[2]
                v = a[6] * dx + a[7] * dy + a[3]
                if u >= 0.0 and v >= 0.0 and u < a[10] and v < a[11]:
                    ay = int(a[9]) + int(v)
                    ax = int(a[8]) + int(u)
                    tx = colour[ay, ax]
                    if tx[3] > 0.0:
                        l = look[k]
                        op = thru * tx[3] * l[3]
                        fl = l[4]
                        albedo += wp.vec3(tx[0] * l[0] * (1.0 - fl) + fl, tx[1] * l[1] * (1.0 - fl) + fl,
                                          tx[2] * l[2] * (1.0 - fl) + fl) * op
                        if has_matter != 0:
                            mt = matter[ay, ax]
                            nx = mt[0]
                            ny = mt[1] * l[10]
                            normal += wp.vec2(l[8] * nx - l[9] * ny, l[9] * nx + l[8] * ny) * op
                            rest += wp.vec4(l[5], mt[2], mt[3], l[7]) * op
                        else:
                            rest += wp.vec4(l[5], 0.0, 0.0, l[7]) * op
                        if has_glow != 0:
                            gl = glow[ay, ax]
                            emit += wp.vec3(gl[0] * l[0], gl[1] * l[1], gl[2] * l[2]) * (op * l[6])
                        thru = thru * (1.0 - tx[3] * l[3])
                        if thru < 0.0001:                   # behind this nothing makes a difference
                            thru = 0.0
        s = s - 1
    if thru < 1.0:
        a1 = 1.0 - thru
        d = 1.0 / a1
        put_surface(g, i, j, albedo * d, a1, rest[0] * d, normal * d, rest[1] * d, emit * d, rest[2] * d, rest[3] * d)


class Actors:
    """Sprites from `sheet` (already built). add() gives handles (ints, valid until remove()); set() changes any columns of
    one actor or of thousands, and may be called as often as you like: flush() sends what changed in one or a few blocks.

    x, y      world pixels, y down, where the image's origin is
    vx, vy    pixels/s: the GPU moves it, from (x, y) at time `since` (see move())
    clip      the name of a clip (set_clips(), Sheet.add_anim) or of a single image, or the number clip() gives
    start     when the clip began, `rate` how fast it runs. Changing the rate of a running clip makes it jump.
    flip      mirrored;  scale, or sx, sy;  angle: radians, clockwise on screen
    tint      (r, g, b), factors in linear light;  alpha;  flash: 0 … 1 towards white, seen in the dark too
    glow      factor for what the image gives off;  lit: 1 seen by the light, 0 shown as drawn;  far: 0 … 1, for the mist
    sway      how many pixels a wind of 1 shifts the end of the image that is a full height away from its origin
    z         order: higher is in front; equal: the later added. Changing it sorts all actors on the host (~1 ms for 10,000)

    Beyond `capacity` add() gives a handle that draws nothing, and counts it in `dropped`."""

    def __init__(self, sheet, capacity=4096, clips=None):
        self.sheet, self.capacity = sheet, int(capacity)
        self.dropped = 0
        cap = self.capacity + 1                               # the last slot takes what is over capacity, and is never drawn
        self.host = np.repeat(DEFAULT[:, None], cap, 1)
        self.host[C_CLIP] = -1
        self.time = {c: np.zeros(cap) for c in TIMES}
        self.z = np.zeros(cap, F32)
        self.born = np.zeros(cap, np.int64)
        self.births = 0
        self.live = np.zeros(cap, bool)
        self.live[-1] = True
        self.free = np.arange(self.capacity)[::-1].copy()     # a stack: free[:nfree]
        self.nfree = self.capacity
        self.lo, self.hi = [cap] * len(COLS), [0] * len(COLS)  # what changed in each column since the last flush
        self.sent = 0                                         # floats copied to the device in the last flush
        self.unsorted = False
        self.n = 0                                            # ranks in use
        self.epoch = 0.0
        self.ids, self.names, self.clips = {}, [], {}
        self.version = None
        self.dev = None
        self.set_clips(clips or {})

    def __len__(self):
        return self.capacity - self.nfree

    # ── clips ──
    def set_clips(self, clips):
        """{name: (names of the frames in the sheet, seconds of each (or one number for all), loop)}. Adds to those there are;
        a clip given again changes for everyone who plays it."""
        for name, (frames, secs, loop) in clips.items():
            secs = np.broadcast_to(np.asarray(secs, float), len(frames)) if len(frames) else ()
            if not len(secs) or min(secs) < 0 or sum(secs) <= 0:
                raise ValueError(f"clip {name!r}: needs frames, and durations ≥ 0 that aren't all 0")
            for f in frames:
                if f not in self.sheet.regions:
                    raise KeyError(f"clip {name!r}: the sheet has no image {f!r}")
            self.clips[name] = (tuple(frames), tuple(map(float, secs)), bool(loop))
        self.version = None

    def clip(self, name) -> int:
        """The number of a clip or image, for arrays of them. It stays the same when clips or the sheet are loaded again."""
        i = self.ids.get(name)
        if i is None:
            if name not in self.clips and name not in self.sheet.anim_names and name not in self.sheet.regions:
                raise KeyError(f"no clip or image {name!r}")
            i = self.ids[name] = len(self.names)
            self.names.append(name)
            self.version = None
        return i

    def _tables(self):
        clips, frames, regions = [], [], self.sheet.regions
        for name in self.names:
            if name in self.clips:
                names, secs, loop = self.clips[name]
            elif name in self.sheet.anim_names:
                names = self.sheet.anim_names[name]
                secs, loop = [0.1] * len(names), True
            else:
                names, secs, loop = [name], [1.0], False
            clips.append((len(frames), len(names), sum(secs), loop))
            end = 0.0
            for f, s in zip(names, secs):
                end += s
                r = regions.get(f)                            # (None: gone since the sheet was loaded again)
                frames.append((r.u, r.v, r.w, r.h, r.ox, r.oy, end, 0) if r else (0, 0, 0, 0, 0, 0, end, 0))
        self.h_clips = np.array(clips or [(0, 1, 1, 0)], F32)
        self.d_clips = wp.array(self.h_clips, dtype=wp.vec4, device=self.dev)
        self.d_frames = wp.array(np.array(frames or [(0,) * 8], F32), dtype=vec8, device=self.dev)
        none = wp.zeros((1, 1), dtype=wp.vec4, device=self.dev)
        self.atlases = [none if a is None else a for a in self.sheet.surfaces()]
        self.version = self.sheet.version

    # ── instances ──
    def add(self, clip, x=0.0, y=0.0, *, n=None, **cols):
        """One actor → its handle; or, with n or any array among the arguments, that many → an array of handles."""
        cols |= {"clip": clip, "x": x, "y": y}
        if n is None:
            sizes = {len(v) for c, v in cols.items() if np.ndim(v) == (2 if c == "tint" else 1)
                     and not (c == "scale" and isinstance(v, tuple))}
            if len(sizes - {1}) > 1:
                raise ValueError(f"arrays of different lengths: {sorted(sizes)}")
            n = min(sizes, key=lambda k: k == 1) if sizes else None
        if n == 0:
            return np.zeros(0, int)
        m = 1 if n is None else n
        take = min(m, self.nfree)
        self.dropped += m - take
        h = np.full(m, self.capacity)
        h[:take] = self.free[self.nfree - take:self.nfree][::-1]
        self._check(cols)                                     # (before anything has changed)
        self.nfree -= take
        self.live[h] = True
        self.born[h] = np.arange(self.births, self.births + m)
        self.births += m
        i = int(h[0]) if n is None else h
        lo, hi = h.min(), h.max()
        for c in range(1, len(COLS)):                         # what the slot's last owner left (most columns are as they were)
            if (self.host[c, i] != DEFAULT[c]).any() and COLS[c] not in TIMES:
                self.host[c, i] = DEFAULT[c]
                self._touch(c, lo, hi)
        for c in TIMES:
            self.time[c][i] = 0.0
            self._touch(C[c], lo, hi)
        self.z[i] = 0.0
        self.unsorted = True
        self.set(i, **cols)
        return i if n is None else h

    def remove(self, h):
        """Frees the handles; a later add() may give the same numbers again."""
        h = np.unique(h)
        h = h[h != self.capacity]
        if not len(h):
            return
        if h[0] < 0 or h[-1] > self.capacity or not self.live[h].all():
            raise KeyError(f"no such actor among {h}")
        self.live[h] = False
        self.host[C_CLIP, h] = -1
        self._touch(C_CLIP, h[0], h[-1])
        self.free[self.nfree:self.nfree + len(h)] = h[::-1]
        self.nfree += len(h)

    def clear(self):
        self.remove(np.flatnonzero(self.live[:-1]))

    def _check(self, cols):
        for c in cols:
            if c not in C and c not in ("tint", "scale", "z") or c == "order":
                raise TypeError(f"actors have no {c!r}")
        v = cols.get("clip")
        if isinstance(v, str):
            cols["clip"] = self.clip(v)
        elif isinstance(v, (list, tuple)) or getattr(v, "dtype", np.dtype(int)).kind == "U":
            cols["clip"] = np.array([self.clip(c) if isinstance(c, str) else c for c in v])
        if v is not None and not (np.min(cols["clip"], initial=0) >= 0 and np.max(cols["clip"], initial=0) < len(self.names)):
            raise KeyError(f"no clip number {np.max(cols['clip'])}")

    def set(self, h, **cols):
        """Changes columns of one actor (a handle) or many (an array of handles; values: arrays, or one for all)."""
        if type(h) is int or np.ndim(h) == 0:
            h = lo = hi = int(h)
            ok = 0 <= h <= self.capacity and self.live[h]
        else:
            h = np.asarray(h, np.intp)
            if not len(h):
                return
            lo, hi = int(h.min()), int(h.max())
            ok = lo >= 0 and hi <= self.capacity and self.live[h].all()
        if not ok:
            raise KeyError(f"no such actor among {h}")
        self._check(cols)
        for c, v in cols.items():
            if c == "tint":
                v = np.asarray(v, F32)
                for q in range(3):
                    self.host[C_R + q, h] = v[..., q]
                    self._touch(C_R + q, lo, hi)
            elif c == "scale":
                for q, s in zip((C_SX, C_SY), v if isinstance(v, tuple) else (v, v)):
                    self.host[q, h] = s
                    self._touch(q, lo, hi)
            elif c == "z":
                old = self.z[h]
                self.z[h] = v
                if not self.unsorted:
                    self.unsorted = not np.array_equal(old, self.z[h])
            else:
                if c in TIMES:
                    self.time[c][h] = v
                else:
                    self.host[C[c], h] = v
                self._touch(C[c], lo, hi)

    def get(self, h, column):
        """The values of a column, as last set (x, y: where movement began; see where())."""
        return (self.z if column == "z" else self.time[column] if column in TIMES else self.host[C[column]])[h]

    def where(self, h, t):
        """(x, y) at time t, with the velocity counted in: what the GPU draws."""
        dt = t - self.time["since"][h]
        return self.host[C_X, h] + self.host[C_VX, h] * dt, self.host[C_Y, h] + self.host[C_VY, h] * dt

    def move(self, h, vx, vy, t):
        """From time t on, moves with this velocity from where it is then; no more calls are needed while it stays the same."""
        x, y = self.where(h, t)
        self.set(h, x=x, y=y, vx=vx, vy=vy, since=t)

    def _touch(self, c, lo, hi):
        if lo < self.lo[c]:
            self.lo[c] = int(lo)
        if hi >= self.hi[c]:
            self.hi[c] = int(hi) + 1

    # ── drawing ──
    def _sort(self):
        i = np.flatnonzero(self.live[:-1])
        z = (self.z[i] + F32(0)).view(np.int32).astype(np.int64)  # a float's bits, in the order of the numbers (+0: −0 is 0)
        z ^= (z >> 31) & 0x7FFFFFFF
        if self.births > 2 ** 31:                             # one key for both, so one quick sort is enough
            self.born[i[np.argsort(self.born[i])]] = np.arange(len(i))
            self.births = len(i)
        i = i[np.argsort((z << 32) | self.born[i])]
        self.n = len(i)
        if self.n:
            self.host[C_ORDER, :self.n] = i
            self._touch(C_ORDER, 0, self.n - 1)
        self.unsorted = False

    def _times(self, t):
        """Times go to the device as float32 seconds since `epoch`, which is never long ago, so that an animation is as smooth
        after ten hours as in the first minute. What began long before it is told as if it had begun lately."""
        if abs(t - self.epoch) > EPOCH:
            self.epoch = float(t)
            for c in TIMES:
                self._touch(C[c], 0, self.capacity - 1)
        for c in TIMES:
            lo, hi = self.lo[C[c]], self.hi[C[c]]
            if lo >= hi:
                continue
            s = np.s_[lo:hi]
            at = self.time[c][s]
            old = np.flatnonzero(self.epoch - at > EPOCH)
            if len(old):
                j = old + lo
                if c == "since":                              # go on from where it has come to
                    j = j[(self.host[C_VX, j] != 0) | (self.host[C_VY, j] != 0)]
                    x, y = self.where(j, self.epoch)
                    self.host[C_X, j], self.host[C_Y, j], self.time[c][j] = x, y, self.epoch
                    if len(j):
                        self._touch(C_X, j[0], j[-1])
                        self._touch(C_Y, j[0], j[-1])
                else:                                         # whole rounds don't count; a clip played once is over
                    k = self.host[C_CLIP, j].astype(int)
                    j, k = j[k >= 0], k[k >= 0]
                    total, loop = self.h_clips[k, 2], self.h_clips[k, 3] > 0
                    rate = self.host[C_RATE, j].astype(float)
                    run = (self.epoch - self.time[c][j]) * rate
                    run = np.where(loop, run % total, np.clip(run, -1, total + 1))
                    go = rate != 0
                    self.time[c][j[go]] = self.epoch - run[go] / rate[go]
                at = self.time[c][s]
            self.host[C[c], s] = np.maximum(at - self.epoch, -1e6)

    def _send(self):
        """Copies the changed columns, neighbours in one go."""
        S, runs = self.capacity + 1, []
        for c in range(len(COLS)):
            if self.lo[c] < self.hi[c]:
                a, b = c * S + self.lo[c], c * S + self.hi[c]
                if runs and a - runs[-1][1] <= BRIDGE:
                    runs[-1][1] = b
                else:
                    runs.append([a, b])
                self.lo[c], self.hi[c] = S, 0
        self.sent = sum(b - a for a, b in runs)
        for a, b in runs:
            wp.copy(self.flat, self.staged, a, a, b - a)

    def flush(self, gbuffer, camera=(0, 0), t=0.0, wind=None):
        """Draws all actors as they are at time t. Once a frame. camera: the world position of the canvas's top left corner."""
        g = gbuffer.g
        if self.dev is None:
            d = self.dev = gbuffer.dev
            self.cols = wp.array(self.host, dtype=float, device=d)
            self.flat = self.cols.flatten()
            self.staged = wp.array(self.host.reshape(-1), dtype=float, device="cpu", copy=False)
            self.geo = wp.zeros(self.capacity, dtype=vec16, device=d)
            self.look = wp.zeros(self.capacity, dtype=vec12, device=d)
            self.words = -(-self.capacity // 32)
            self.sums = -(-self.words // 32)
            self.tiles = None
            self.calm = WindState()
        tiles = (-(-gbuffer.W // TILE), -(-gbuffer.H // TILE))
        if tiles != self.tiles:
            self.tiles, self.count = tiles, tiles[0] * tiles[1]
            self.bits = wp.zeros(self.count * (self.words + self.sums), dtype=wp.uint32, device=self.dev)
        if self.version != self.sheet.version:
            self._tables()
        if self.unsorted:
            self._sort()
        self._times(t)
        self._send()
        if not len(self):
            return
        camera = wp.vec2(math.floor(camera[0]), math.floor(camera[1]))  # whole pixels, so everything scrolls in step
        state = wind.state if isinstance(wind, Wind) else wind
        d, tw = self.dev, tiles[0]
        launch(self, k_unmark, dim=self.bits.size, device=d, inputs=[self.bits])
        launch(self, k_place, dim=self.capacity, device=d,
               inputs=[self.cols, self.n, self.d_clips, self.d_frames, float(t - self.epoch), camera,
                       self.calm if state is None else state, int(state is not None), gbuffer.W, gbuffer.H, tw, self.words,
                       self.sums, self.geo, self.look, self.bits])
        colour, matter, glow = self.atlases
        launch(self, k_actors, dim=(self.count, AREA), device=d,
               inputs=[g, self.geo, self.look, self.bits, tw, self.words, self.sums, colour, matter, glow,
                       int(matter.size > 1), int(glow.size > 1)])

    def crowded(self):
        """The most actors any tile had in the last flush (a readback, for tuning; there is no limit)."""
        if self.dev is None:
            return 0
        b = self.bits.numpy().reshape(self.count, -1)[:, self.sums:]
        return int(np.unpackbits(b.copy().view(np.uint8), axis=1).sum(1).max())
