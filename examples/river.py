"""A river, a forest far taller than the people in it, a camp and its fire: what kor's stage looks like when it is used.

    uv run python examples/river.py                      walk with A/D or the left stick, Shift runs
    uv run python examples/river.py --hour 21 --pace 0   T skips an hour, F11 fullscreen, Esc quits

The art is river_art.py, drawn flat. Light, wind, mist, water, smoke and weather are all computed, for each frame."""

from __future__ import annotations

import argparse
import math
from dataclasses import replace

import numpy as np
import river_art as art

from kor.actors import Actors
from kor.app import App, Game
from kor.backdrop import Fires, Land, Ridge, Sky, mix
from kor.finish import DAY, DUSK, NIGHT, Water
from kor.font import add_font
from kor.gbuffer import to_linear
from kor.particles import Particles
from kor.sprites import Sheet
from kor.stage import Stage

W, H = 480, 270
WORLD = 1500                                                 # px from end to end
GROUND, SHORE = 189, 203
FIRE_X = 742


def hx(s, k=1.0):
    return tuple(float(v) * k for v in to_linear([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)]))


# ── the day ──
MOON = (300.0, 40.0, 13.0)
SUN = (128.0, 150.0, 11.0)
DAWN_SKY = Sky(hx("4d6076"), hx("a58d90"), hx("f0c08a"), 176, (0.42, 0.34, 0.30), 0.0, (352.0, 158.0, 11.0), hx("ffe2b0", 1.6), 0.5, 0.35, hx("caa6a0"))
DAY_SKY = Sky(hx("6f9fb6"), hx("a9c6c8"), hx("e2dfc8"), 176, (0.66, 0.66, 0.58), 0.0, (352.0, 40.0, 9.0), hx("fff4d8", 1.5), 0.25, 0.42, hx("e8e8e0"))
DUSK_SKY = Sky(hx("454066"), hx("a85a68"), hx("f3a25c"), 172, (0.36, 0.23, 0.21), 0.10, SUN, hx("ffd08a", 1.8), 0.75, 0.40, hx("c47a72"))
NIGHT_SKY = Sky(hx("081020"), hx("122038"), hx("22405a"), 176, (0.030, 0.050, 0.085), 1.0, MOON, hx("dfe8ee", 0.95), 0.10, 0.22, hx("1d2c44"))
DAWN = replace(mix(DAY, DUSK, 0.45), mist=2.1, mist_low=0.55, mist_rise=52.0, mist_color=(0.92, 0.78, 0.68))
DAY = replace(DAY, sun=(0.55, 0.50, 0.38), sun_from=(0.50, -0.86))
DAWN = replace(DAWN, sun=(0.75, 0.44, 0.24), sun_from=(0.80, -0.60))
DUSK = replace(DUSK, sun=(0.85, 0.38, 0.16), sun_from=(-0.82, -0.57))
NIGHT = replace(NIGHT, sun=(0.050, 0.080, 0.125), sun_from=(0.55, -0.83))
HOURS = [(0.0, NIGHT, NIGHT_SKY), (4.8, NIGHT, NIGHT_SKY), (6.6, DAWN, DAWN_SKY), (9.0, DAY, DAY_SKY), (16.0, DAY, DAY_SKY),
         (18.8, DUSK, DUSK_SKY), (19.4, DUSK, DUSK_SKY), (21.2, NIGHT, NIGHT_SKY), (24.0, NIGHT, NIGHT_SKY)]


def mood(hour):
    hour %= 24
    for (h0, l0, s0), (h1, l1, s1) in zip(HOURS, HOURS[1:]):
        if h0 <= hour <= h1:
            k = (hour - h0) / (h1 - h0)
            k = k * k * (3 - 2 * k)
            sky = mix(s0, s1, k)
            if s0.disc != s1.disc:                           # sun and moon don't slide into each other: one sinks, one rises
                a, up = (s0, 1 - 2 * k) if k < 0.5 else (s1, 2 * k - 1)
                sky = replace(sky, disc=(a.disc[0], a.disc[1] + 70 * (1 - up), a.disc[2]), halo=a.halo * up,
                              disc_color=tuple(c * min(1, 1.6 * up) for c in a.disc_color))
            return mix(l0, l1, k), sky


def hills(rng, n, amp, waves):
    """A line of n heights that joins up with itself."""
    x = np.arange(n) / n * 2 * np.pi
    y = sum(rng.uniform(0.4, 1) / k * np.sin(k * x + rng.uniform(0, 6.3)) for k in waves)
    return amp * (y - y.min()) / np.ptp(y)


class Scene:
    """Everything there is, without a window: update(dt), draw(stage)."""

    def __init__(self, dev=None, seed=3, hour=17.5, pace=1 / 6):
        self.hour, self.pace, self.t = hour, pace, 0.0       # pace: hours a second
        self.stage = Stage(W, H, dev)
        self.stage.water = Water(SHORE)
        rng = np.random.default_rng(seed)
        self.sheet = sheet = Sheet()
        for name, (rgba, origin, extras) in art.everything().items():
            sheet.add(name, rgba, origin, **extras)
        add_font(sheet)
        sheet.build(self.stage.dev)
        near = hills(rng, WORLD * 2, 5, (9, 14, 23))
        self.hills = Land([Ridge(hills(rng, 900, 52, (2, 3, 5, 9)), 138, hx("7d93a0"), 0.04, 0.95),
                           Ridge(80 + hills(rng, 1100, 34, (3, 5, 8, 17, 41, 73, 111)), 172, hx("5c7479"), 0.09, 0.80, grain=0.05)])
        self.rise = Land([Ridge(hills(rng, 1300, 12, (4, 7, 12)), 176, hx("3f5145"), 0.42, 0.42, edge=2, edge_color=hx("4b6044"))])
        self.ground = Land([Ridge(near, GROUND + 2, hx("41372e"), 1.0, 0.0, solid=1.0, edge=3, edge_color=hx("59693a"), grain=0.2)])
        self._forest(rng)
        self._camp(rng)
        self.sparks = Particles(400, glow=True, seed=seed, power=3.0)
        self.flies = Particles(60, glow=True, seed=seed + 1, power=1.6)
        self.leaves = Particles(160, seed=seed + 2)
        self.x, self.v, self.camera = FIRE_X - 190.0, 0.0, (FIRE_X - 300.0, 0.0)

    def _row(self, rng, names, step, y, parallax, cap=256, **look):
        """Trees along the whole world at one depth, unevenly spaced."""
        a, x = Actors(self.sheet, cap), -120.0
        end = WORLD * parallax + W * (1 - parallax) + 160
        while x < end:
            s = 1 if rng.random() < 0.5 else -1
            a.add(str(rng.choice(names)), x, y + rng.uniform(-1, 3), flip=s < 0, z=float(rng.random()), **look)
            x += step * rng.uniform(0.35, 1.7)
        return a

    def _forest(self, rng):
        far, spruce = [f"far/{i}" for i in range(10)], [f"spruce/{i}" for i in range(5)]
        pine, birch = [f"pine/{i}" for i in range(4)], [f"birch/{i}" for i in range(4)]
        self.rows = [(self._row(rng, far, 15, 172, 0.16, far=0.72, sway=1.5), 0.16),
                     (self._row(rng, far + spruce[2:], 21, 176, 0.28, far=0.52, sway=2), 0.28)]
        self.mid = self._row(rng, spruce * 2 + pine * 2 + birch, 40, 184, 0.55, far=0.27, sway=3)
        a = self.near = Actors(self.sheet, 1024)
        x = -60.0
        while x < WORLD + 60:                                # the great trunks, with clearings: where people live is open
            if abs(x - FIRE_X) > 120:
                a.add(f"near/{rng.integers(6)}", x, self._y(x) + 2, z=0.0, flip=bool(rng.random() < 0.5), far=0.06, sway=2)
            x += rng.uniform(60, 190)
        for _ in range(26):
            x = float(rng.uniform(0, WORLD))
            if abs(x - FIRE_X) > 100:
                a.add(str(rng.choice(spruce[3:] + birch[2:])), x, self._y(x) + 1, z=0.5, far=0.10, sway=3)
        small = [f"bush/{i}" for i in range(5)] + [f"fern/{i}" for i in range(4)] * 2 + [f"rock/{i}" for i in (0, 2, 3, 4)] + \
            ["heather/0", "heather/1", "stump/0", "log/1", "toadstool/1"]
        for x in np.arange(0, WORLD, 13) + rng.uniform(-6, 6, len(np.arange(0, WORLD, 13))):
            if abs(x - FIRE_X) > 70 or rng.random() < 0.3:
                a.add(str(rng.choice(small)), x, self._y(x) + rng.integers(1, 4), z=1 + rng.random(), sway=1)
        for x in rng.uniform(0, WORLD, 260):
            a.add(f"grass/{rng.integers(6)}", x, self._y(x) + rng.integers(1, 6), z=3 + rng.random(), sway=1.5)
        for x in rng.uniform(0, WORLD, 50):
            if abs(x - FIRE_X) > 60:
                a.add(f"reed/{rng.integers(4)}", x, SHORE + rng.integers(-1, 2), z=5 + rng.random(), sway=3)
        f = self.front = Actors(self.sheet, 256)            # before the water: reeds and leaves close to the eye
        for x in rng.uniform(-100, WORLD * 1.5, 34):
            f.add(f"reed/{rng.integers(3)}", x, H + rng.integers(2, 12), scale=1.0, far=-1.0, sway=5, tint=(0.5, 0.55, 0.6))
        for x in np.arange(-100, WORLD * 1.5, 210):
            if rng.random() < 0.75:
                f.add(f"canopy/{rng.integers(4)}", x + rng.uniform(-60, 60), -rng.integers(0, 16), far=-1.0, sway=4, tint=(0.5, 0.55, 0.6))

    def _y(self, x):
        return float(self.ground.height(x))

    def _camp(self, rng):
        a, y, z = self.near, self._y, 2.2
        a.add("tent", FIRE_X - 66, y(FIRE_X - 66) + 2, z=z)
        a.add("tower", FIRE_X + 132, y(FIRE_X + 132) + 2, z=z - 1)
        for i, x in enumerate((176, 199, 222)):
            a.add(f"palisade/{i}", FIRE_X + x, y(FIRE_X + x) + 2, z=z)
        a.add("stores/0", FIRE_X - 104, y(FIRE_X - 104) + 2, z=z + .1)
        a.add("stores/2", FIRE_X + 88, y(FIRE_X + 88) + 2, z=z)
        a.add("lantern_pole", FIRE_X + 58, y(FIRE_X + 58) + 2, z=z)
        a.add("seat/0", FIRE_X - 24, y(FIRE_X - 24) + 4, z=z + .3)
        a.add("seat/1", FIRE_X + 23, y(FIRE_X + 23) + 4, z=z + .3)
        a.add("campfire", FIRE_X, y(FIRE_X) + 3, z=z + .2)
        a.add("jetty", FIRE_X + 40, SHORE - 3, z=6)
        a.add("arch", 330, y(330) + 2, z=0.8, far=0.08)
        a.add("menhir/0", 1180, y(1180) + 2, z=1)
        a.add("menhir/1", 1212, y(1212) + 2, z=1.1)
        a.add("menhir/2", 1150, y(1150) + 2, z=1.1)
        self.fires = Fires()
        self.fires.add(FIRE_X, y(FIRE_X) - 1, 14, 20)

    # ── time ──
    def update(self, dt, walk=0.0):
        self.t += dt
        self.hour = (self.hour + self.pace * dt) % 24
        self.stage.wind.update(dt)
        self.v += (walk - self.v) * min(1, dt * 9)
        self.x = min(max(self.x + self.v * dt, 40), WORLD - 40)
        goal = min(max(self.x + 60 * np.sign(self.v) * (abs(self.v) > 5) - W / 2, 0), WORLD - W)
        self.camera = (self.camera[0] + (goal - self.camera[0]) * min(1, dt * 1.6), 0.0)
        r, push = self.sparks.rng, float(self.stage.wind.at(FIRE_X))
        if r.random() < dt * 9:
            self.sparks.emit(1, FIRE_X, GROUND - 16, speed=(14, 34), angle=(-1.9 + push * .5, -1.2 + push * .5), life=(0.8, 2.4),
                             color=(1, .5, .16), gravity=-7, drag=0.5, spread=(3, 3))
        self.sparks.update(dt)

    def draw(self, stage=None, alpha=1.0):
        s = self.stage
        s.look, sky = mood(self.hour)
        s.begin(self.camera, self.t)
        s.sky(sky)
        s.land(self.hills)
        for row, parallax in self.rows:
            s.actors(row, parallax)
        s.land(self.rise)
        s.actors(self.mid, 0.55)
        s.land(self.ground)
        s.actors(self.near)
        s.fires(self.fires)
        s.particles(self.sparks)
        s.actors(self.front, 1.5)
