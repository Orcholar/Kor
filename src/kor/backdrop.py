"""What a scene has besides sprites, computed for each frame: the sky, land as height lines, fire and its
smoke, rain.

Everything here writes surfaces (kor.gbuffer) and is launched at the canvas's size. Colours are linear light: to_linear()
turns drawn ones into them."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from .gbuffer import Surface, put_surface
from .launch import launch, upload
from .util import F32, mix
from .wind import WindState, wind_at

wp.set_module_options({"enable_backward": False})


# ── sky ──
@dataclass(frozen=True)
class Sky:
    """Frozen, so that mix() can go from one to the next and an unchanged sky costs nothing."""
    top: tuple = (0.10, 0.22, 0.36)
    mid: tuple = (0.32, 0.50, 0.56)
    low: tuple = (0.72, 0.72, 0.58)
    horizon: float = 170.0                   # the row at which `low` is reached
    light: tuple = (0.6, 0.6, 0.56)          # what falls from it on the scene (LightField.solve(sky=))
    stars: float = 0.0
    disc: tuple = (340.0, 48.0, 0.0)         # sun or moon: x, y on the canvas, radius (0: none)
    disc_color: tuple = (1.0, 1.0, 1.0)
    halo: float = 0.0                        # the glow around it
    clouds: float = 0.0                      # how much of the sky they cover, 0 … 1
    cloud_color: tuple = (0.8, 0.8, 0.8)

    mix = staticmethod(mix)


@wp.struct
class GSky:
    top: wp.vec3
    mid: wp.vec3
    low: wp.vec3
    horizon: float
    stars: float
    disc: wp.vec3
    disc_color: wp.vec3
    halo: float
    clouds: float
    cloud_color: wp.vec3


@wp.func
def _bits(i: int, j: int):
    h = wp.uint32(i) * wp.uint32(0x1E3779B1) ^ wp.uint32(j) * wp.uint32(0x65EBCA77)
    h = (h ^ (h >> wp.uint32(15))) * wp.uint32(0x42B2AE3D)
    return h ^ (h >> wp.uint32(13))


@wp.func
def _rand(i: int, j: int):
    return float(_bits(i, j) & wp.uint32(0xFFFF)) / 65535.0


@wp.kernel
def k_sky(g: Surface, s: GSky, drift: float, t: float):
    y, x = wp.tid()
    fx = float(x) + 0.5
    fy = float(y) + 0.5
    v = wp.clamp(fy / wp.max(s.horizon, 0.01), 0.0, 1.0)
    c = wp.where(v < 0.6, wp.lerp(s.top, s.mid, v / 0.6), wp.lerp(s.mid, s.low, (v - 0.6) / 0.4))
    # Stars are colour, not emission: single bright pixels would throw visible rays into the light field.
    if s.stars > 0.0:
        r = _rand(x, y)
        if r > 0.9984:
            m = _rand(x + 7919, y)
            twinkle = 0.75 + 0.25 * wp.sin(t * (0.8 + 2.0 * _rand(x, y + 7919)) + m * 40.0)
            c = c + wp.vec3(0.85, 0.92, 1.0) * (s.stars * (0.06 + 0.8 * m * m * m) * twinkle * wp.max(1.0 - v * 1.1, 0.0))
    if s.disc[2] > 0.0:
        dx = fx - s.disc[0]
        dy = fy - s.disc[1]
        d = wp.sqrt(dx * dx + dy * dy)
        near = d / s.disc[2]
        c = c + s.disc_color * (s.halo * (0.30 / (1.0 + near * near * 0.35) + 0.10 * wp.exp(-d * 0.011)))
        if d < s.disc[2]:                                    # a few flat seas, so that it reads as a moon; a sun outshines them
            spots = wp.noise(wp.uint32(5), wp.vec2(dx * 0.28, dy * 0.28)) + 0.5 * wp.noise(wp.uint32(6), wp.vec2(dx * 0.6, dy * 0.6))
            c = s.disc_color * wp.where(spots > 0.12, 0.72, 1.0)
    if s.clouds > 0.0:
        q = wp.vec2((fx + drift) * 0.0085, fy * 0.030)
        n = wp.noise(wp.uint32(11), q) + 0.5 * wp.noise(wp.uint32(12), wp.vec2(q[0] * 2.3 + t * 0.004, q[1] * 2.1))
        n = n + 0.27 * wp.noise(wp.uint32(13), wp.vec2(q[0] * 5.6, q[1] * 4.6 + t * 0.006))
        a = wp.smoothstep(0.62 - 1.05 * s.clouds, 1.02 - 1.05 * s.clouds, n)
        a = wp.floor(a * 6.0 + 0.5) / 6.0 * (0.90 - 0.45 * v)                # a few steps: banks with edges, not haze
        lower = wp.noise(wp.uint32(11), wp.vec2(q[0], q[1] + 0.22))          # what lies beneath decides how light the edge is
        c = wp.lerp(c, s.cloud_color * (0.80 + 0.35 * wp.clamp(n - lower, -0.6, 1.0)), a)
    g.albedo[y, x] = c
    g.lit[y, x] = 0.0
    g.normal[y, x] = wp.vec2(0.0, 0.0)
    g.gloss[y, x] = 0.0
    g.emit[y, x] = wp.vec3(0.0, 0.0, 0.0)
    g.solid[y, x] = 0.0
    g.far[y, x] = 1.0


class SkyDome:
    """Draws a Sky: draw(gbuffer, sky, wind, t) covers the whole canvas (so nothing needs wiping before)."""

    def __init__(self):
        self.sky, self.gpu = None, GSky()

    def draw(self, gbuffer, sky, wind=None, t=0.0):
        if sky is not self.sky:
            self.sky = sky
            for name in ("top", "mid", "low", "disc", "disc_color", "cloud_color"):
                setattr(self.gpu, name, wp.vec3(*(float(v) for v in getattr(sky, name))))
            for name in ("horizon", "stars", "halo", "clouds"):
                setattr(self.gpu, name, float(getattr(sky, name)))
        # (clouds are far away: they pass at a fraction of the wind's pace)
        drift = -(wind.state.travel * 0.045) if wind is not None else 0.0
        launch(self, k_sky, dim=(gbuffer.H, gbuffer.W), device=gbuffer.dev,
               inputs=[gbuffer.g, self.gpu, float(drift), float(t % 7200.0)])


# ── land ──
@dataclass
class Ridge:
    """One line of land (hills, a distant forest's outline, the ground). heights: pixels above `y` for each column, repeated for
    ever. The top `edge` rows have edge_color (grass on soil)."""
    heights: object
    y: float
    color: tuple
    parallax: float = 1.0                    # how much of the camera's way it moves: 0 … 1
    far: float = 0.0
    lit: float = 1.0
    solid: float = 0.0
    edge: float = 0.0
    edge_color: tuple = (0.1, 0.15, 0.05)
    grain: float = 0.12                      # how much its colour varies from patch to patch


vec16 = wp.types.vector(length=16, dtype=float)


@wp.kernel
def k_land(g: Surface, rows: wp.array(dtype=vec16), heights: wp.array(dtype=float), n: int, shift: wp.array(dtype=wp.vec2i)):
    """The first ridge that reaches this high, from the front, is the one seen."""
    y, x = wp.tid()
    for k in range(n):
        r = rows[k]
        size = int(r[1])
        wx = x + shift[k][0]
        wy = y + shift[k][1]
        i = wx % size
        if i < 0:
            i = i + size
        at = int(r[0])
        h = heights[at + i]
        depth = float(wy) - (r[3] - h)                       # rows below the line
        if depth < 0.0:
            continue
        c = wp.vec3(r[4], r[5], r[6])
        grain = wp.noise(wp.uint32(k + 40), wp.vec2(float(wx) * 0.09, float(wy) * 0.16)) \
            + 0.6 * wp.noise(wp.uint32(k + 60), wp.vec2(float(wx) * 0.45, float(wy) * 0.6))
        slope = wp.clamp((heights[at + (i + size - 2) % size] - heights[at + (i + 2) % size]) * 0.25, -0.7, 0.7)
        edge = wp.where(r[10] > 0.0, r[10] + 1.5 * _rand(wx, k), 0.0)
        nrm = wp.vec2(slope * 0.6, -0.25)
        if depth < edge:
            c = wp.vec3(r[11], r[12], r[13])
            grain = grain + (_rand(wx, wy) - 0.5) * 1.2
            nrm = wp.vec2(slope, -0.75)
        steps = wp.floor(grain * 3.0 + 0.5) / 3.0
        put_surface(g, y, x, c * wp.max(1.0 + r[14] * steps * 2.0, 0.0), 1.0, r[8], nrm, 0.0, wp.vec3(0.0, 0.0, 0.0), r[9], r[7])
        return


class Land:
    """Ridges, first at the back. They are fixed; build a new Land for others."""

    def __init__(self, ridges):
        self.ridges, self.rows = list(ridges), None

    def _build(self, dev):
        rows, lines, at = [], [], 0
        for r in reversed(self.ridges):
            h = np.asarray(r.heights, F32).ravel()
            if not len(h):
                raise ValueError("a ridge needs at least one height")
            rows.append([at, len(h), r.parallax, r.y, *r.color, r.far, r.lit, r.solid, r.edge, *r.edge_color, r.grain, 0])
            lines.append(h)
            at += len(h)
        self.rows = wp.array(np.array(rows, F32).reshape(-1, 16), dtype=vec16, device=dev)
        self.heights = wp.array(np.concatenate(lines), dtype=float, device=dev)
        self.shift = wp.zeros(len(rows), dtype=wp.vec2i, device=dev)

    def draw(self, gbuffer, camera=(0, 0)):
        if not self.ridges:
            return
        if self.rows is None or self.rows.device != wp.get_device(gbuffer.dev):
            self._build(gbuffer.dev)
        # Rounded here and not in the kernel: its 32-bit floats now and then round the other way than Stage does for the
        # actors, and for a frame they would slide a pixel on the ground.
        upload(self, self.shift, np.array([[math.floor(c * r.parallax + 0.5) for c in camera] for r in reversed(self.ridges)], np.int32))
        launch(self, k_land, dim=(gbuffer.H, gbuffer.W), device=gbuffer.dev,
               inputs=[gbuffer.g, self.rows, self.heights, len(self.ridges), self.shift])

    def height(self, x, ridge=-1):
        """The row of a ridge's surface at world column x: where to stand."""
        r = self.ridges[ridge]
        return r.y - np.asarray(r.heights)[np.floor(np.asarray(x)).astype(int) % len(r.heights)]


# ── fire ──
vec8 = wp.types.vector(length=8, dtype=float)
FLAME = ((1.3, 0.17, 0.02), (2.5, 0.60, 0.06), (3.4, 1.45, 0.22), (3.9, 2.70, 0.95))    # from its hem to its heart


@wp.kernel
def k_fires(g: Surface, fires: wp.array(dtype=vec8), n: int, camera: wp.vec2, wind: WindState, t: float,
            c0: wp.vec3, c1: wp.vec3, c2: wp.vec3, c3: wp.vec3):
    y, x = wp.tid()
    fx = float(x) + 0.5 + camera[0]
    fy = float(y) + 0.5 + camera[1]
    zero = wp.vec3(0.0, 0.0, 0.0)
    for k in range(n):
        f = fires[k]                                         # x base w h · seed smoke far
        w = f[2]
        h = f[3]
        up = f[1] - fy
        if up < 0.0 or w <= 0.0 or h <= 0.0:
            continue
        s = wp.uint32(int(f[4]))
        push = wind_at(wind, f[0])
        tall = 5.0 * h
        if f[5] > 0.0 and up > 0.6 * h and up < tall:       # smoke: puffs that rise, widen and lean with the wind
            q = up / tall
            mid = f[0] + push * up * (0.35 + 1.1 * q) + 5.0 * q * wp.sin(up * 0.045 - t * 0.9 + f[4])
            wide = w * 0.45 + up * 0.20
            d = (fx - mid) / wide
            if wp.abs(d) < 1.0:
                m = wp.noise(s + wp.uint32(3), wp.vec2((fx - push * up) * 0.085, up * 0.062 - t * 1.15))
                m = m + 0.5 * wp.noise(s + wp.uint32(4), wp.vec2(fx * 0.19, up * 0.14 - t * 1.9))
                a = (1.0 - d * d) * (0.95 + 1.6 * m) * wp.min((q - 0.10) * 7.0, 1.0) * (1.0 - q)
                a = wp.floor(wp.clamp(a, 0.0, 1.0) * 5.0 + 0.4) / 5.0 * 0.75 * f[5]
                if a > 0.0:
                    put_surface(g, y, x, wp.vec3(0.50, 0.48, 0.48), a, 1.0, wp.vec2(d * 0.5, 0.2), 0.0, zero, 0.0, f[6])
        v = up / h                                           # 0 at the base, 1 at the usual tip
        if v >= 1.3:
            continue
        r = (fx - f[0]) - push * h * 0.55 * v * v            # the wind bends it
        if wp.abs(r) > w:
            continue
        rise = t * 2.6
        r = r + w * 0.16 * v * wp.noise(s, wp.vec2(t * 1.7, v * 1.5 - rise * 0.5))
        m = wp.noise(s + wp.uint32(1), wp.vec2(r / w * 4.5, v * 3.0 - rise))
        m = m + 0.5 * wp.noise(s + wp.uint32(2), wp.vec2(r / w * 9.0, v * 6.0 - rise * 1.7))
        half = w * 0.5 * wp.sqrt(wp.clamp(1.15 - v, 0.0, 1.0)) * (0.82 + 0.35 * wp.min(v * 5.0, 1.0))
        d = r / wp.max(half, 0.5)
        heat = (1.0 - d * d) * wp.max(1.25 - v, 0.04) + m * (0.35 + 0.9 * v) - 0.12
        if heat <= 0.12:
            continue
        step = int(heat * 4.0)
        c = c0
        if step == 1:
            c = c1
        if step == 2:
            c = c2
        if step > 2:
            c = c3
        put_surface(g, y, x, zero, 1.0, 0.0, wp.vec2(0.0, 0.0), 0.0, c, 0.0, f[6])


class Fires:
    """Flames with their smoke and the light they throw. `rows`: x, base y, width, height, seed, smoke (0 … 1), far, light;
    change them at any time (height 0: out). The flame that is seen lights little by itself, being small, so each fire also
    adds a lamp that flickers: light = 1 suits a campfire."""
    color = (1.0, 0.42, 0.11)

    def __init__(self, capacity=16):
        self.rows, self.n, self.dev_rows = np.zeros((capacity, 8), F32), 0, None

    def add(self, x, y, w=12.0, h=22.0, *, smoke=1.0, far=0.0, light=1.0):
        """A fire standing on (x, y); returns its row number."""
        if self.n == len(self.rows):
            raise ValueError(f"no room for more than {self.n} fires")
        self.rows[self.n] = x, y, w, h, 17 * self.n + 3, smoke, far, light
        self.n += 1
        return self.n - 1

    @staticmethod
    def flicker(t, seed=0):
        """The brightness of a fire at time t, around 1; never regular, never a strobe."""
        s = seed * 1.7
        return 1.0 + 0.07 * math.sin(t * 7.1 + s) + 0.06 * math.sin(t * 11.3 + 2.1 * s) + 0.05 * math.sin(t * 17.9 + 0.6 * s) \
            + 0.06 * math.sin(t * 2.3 + s)

    def draw(self, gbuffer, light=None, camera=(0, 0), wind=None, t=0.0):
        """light: the LightField that gets the lamps."""
        if not self.n:
            return
        if self.dev_rows is None or self.dev_rows.device != wp.get_device(gbuffer.dev):
            self.dev_rows, self.sent = wp.zeros(len(self.rows), dtype=vec8, device=gbuffer.dev), None
        now = self.rows[:self.n].tobytes()
        if now != self.sent:
            self.sent = now
            upload(self, self.dev_rows, self.rows, self.n)
        cam = float(math.floor(camera[0] + 0.5)), float(math.floor(camera[1] + 0.5))
        launch(self, k_fires, dim=(gbuffer.H, gbuffer.W), device=gbuffer.dev,
               inputs=[gbuffer.g, self.dev_rows, self.n, wp.vec2(*cam), wind.state if wind is not None else CALM,
                       float(t % 3600.0), *(wp.vec3(*c) for c in FLAME)])
        if light is None:
            return
        for x, y, w, h, seed, _, _, power in self.rows[:self.n].tolist():
            if h > 0 and power > 0:
                p = power * self.flicker(t, seed) * 26.0
                sway = 0.8 * math.sin(t * 5.3 + seed)
                at = x - cam[0] + sway, y - cam[1] - 0.45 * h
                light.lamp(*at, max(1.0, 0.30 * w), tuple(p * c for c in self.color))
                # and a wide faint one: a real fire also shines on things from in front of the picture's plane
                light.lamp(at[0], at[1] - 0.3 * h, 2.4 * w, tuple(0.075 * p * c for c in self.color))


CALM = WindState()


# ── rain ──
@wp.kernel
def k_rain(g: Surface, amount: float, slant: float, t: float, camera: wp.vec2, line: float):
    """Streaks in three depths; the near ones are longer, faster and fewer."""
    y, x = wp.tid()
    if amount <= 0.0 or float(y) >= line:
        return
    for k in range(3):
        near = 1.0 + 0.6 * float(k)
        size = 34.0 * near                                    # one drop per column in this many rows
        col = int(wp.floor(float(x) + camera[0] * (0.4 + 0.3 * float(k)) - slant * float(y)))
        u = float(y) - t * 330.0 * near + 997.0 * _rand(col, 31 + k)
        n = int(wp.floor(u / size))
        if _rand(col + 53 * n, 57 + k) > amount * 0.22:
            continue
        v = u - float(n) * size
        if v < 5.0 * near:
            put_surface(g, y, x, wp.vec3(0.75, 0.8, 0.85), 0.10 + 0.07 * float(k), 1.0, wp.vec2(0.0, 0.0), 0.0,
                        wp.vec3(0.0, 0.0, 0.0), 0.0, 0.0)


class Rain:
    """draw(gbuffer, amount 0 … 1, …): it falls the way the wind blows, down to the row `line`."""

    def draw(self, gbuffer, amount, camera=(0, 0), wind=None, t=0.0, line=1e9):
        if amount <= 0:
            return
        s = wind.state if wind is not None else CALM          # (the mean wind: a gust would bend all streaks at once)
        launch(self, k_rain, dim=(gbuffer.H, gbuffer.W), device=gbuffer.dev,
               inputs=[gbuffer.g, float(amount), float(0.5 * s.steady + 0.2 * s.gust), float(t % 600.0),
                       wp.vec2(float(math.floor(camera[0] + 0.5)), 0.0), float(line)])
