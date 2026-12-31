"""A river, a forest far taller than the people in it, a camp and its fire: what kor's stage looks like when it is used.

    uv run python examples/river.py                      ride with A/D or the left stick; F or pad Y: off and on the horse
    uv run python examples/river.py --hour 21 --pace 0   T skips an hour, R calls rain, F11 fullscreen, Esc quits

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
from kor.finish import DAY, DUSK, NIGHT, STORM, Water
from kor.font import TextLayer, add_font, text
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
STORM_SKY = Sky(hx("39444c"), hx("56636a"), hx("7b8685"), 176, (0.24, 0.27, 0.29), 0.0, (300.0, 40.0, 0.0), clouds=1.0,
                cloud_color=hx("5a666c"))
WATER = Water(SHORE)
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
    """Everything there is, without a window: update(dt, walk), draw()."""

    def __init__(self, stage=None, seed=3, hour=17.5, pace=1 / 6):
        self.hour, self.pace, self.t = hour, pace, 0.0       # pace: hours a second
        self.storm, self.storm_to = 0.0, 0.0
        self.stage = stage or Stage(W, H)
        rng = np.random.default_rng(seed)
        self.sheet = sheet = Sheet()
        self.clips = art.load(sheet, 1)
        add_font(sheet)
        sheet.build(self.stage.dev)
        b = art.backdrop(1)
        self.hills = Land([Ridge(b["hills"][0] + 10, 150, hx("7d93a0"), 0.03, 0.95, grain=0.04),
                           Ridge(b["top"][0] + 12, 174, hx("66808a"), 0.07, 0.86, grain=0.03),
                           Ridge(b["top"][1], 174, hx("56706f"), 0.11, 0.78, grain=0.05)])
        self.rise = Land([Ridge(hills(rng, 1300, 12, (4, 7, 12)), 176, hx("3f5145"), 0.42, 0.42, edge=2, edge_color=hx("4b6044"))])
        self.ground = Land([Ridge([0.0], GROUND + 2, hx("41372e"), 1.0, 0.0, solid=1.0, grain=0.2)])
        self._forest(rng)
        self._camp(rng)
        self._life(rng)
        self._mood()
        self.sparks = Particles(400, glow=True, seed=seed, power=3.0)
        self.flies = Particles(120, glow=True, seed=seed + 1, power=1.6)
        self.leaves = Particles(200, seed=seed + 2)
        self.v, self.face, self.camera = 0.0, 1, (FIRE_X - 380.0, 0.0)
        self.hud, self.hint = TextLayer(sheet, lit=1), "A / D: ride    F: dismount    T: an hour on    R: rain"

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
        a = self.near = Actors(self.sheet, 1024, clips=self.clips)
        for i, x in enumerate(range(-128, WORLD + 128, 128)):
            a.add(f"ground/{i % 4}", x, GROUND, z=-1)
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
        a.add("jetty", FIRE_X + 52, SHORE - 5, z=6, far=-0.01)
        a.add("arch", 330, y(330) + 2, z=0.8, far=0.08)
        a.add("menhir/0", 1180, y(1180) + 2, z=1)
        a.add("menhir/1", 1212, y(1212) + 2, z=1.1)
        a.add("menhir/2", 1150, y(1150) + 2, z=1.1)
        self.fires = Fires()
        self.fires.add(FIRE_X, y(FIRE_X) - 1, 14, 20)

    def _life(self, rng):
        a, z = self.near, 2.8
        self.x = self.horse_x = FIRE_X - 250.0
        self.riding, self.was = True, None
        self.dt, self.x0, self.camera0 = 0.0, self.x, FIRE_X - 380.0
        self.me = a.add("rider/idle", self.x, GROUND + 2, z=3)
        self.horse = a.add("horse/idle", self.x, GROUND + 1, z=2.7, alpha=0.0)
        a.add("camper/sit", FIRE_X - 25, GROUND + 3, z=z)
        self.chop_x = FIRE_X + 92
        a.add("block", self.chop_x + 13, GROUND + 3, z=z)
        a.add("camper/chop", self.chop_x, GROUND + 3, z=z + .01)
        self.chop, self.chop_at = self.clips["camper/chop"], -1
        a.add("heron/idle", 505, SHORE + 1, z=6, flip=True)
        self.boat = a.add("boat", FIRE_X + 150, SHORE + 3, z=6.1, far=-0.01)
        self.deer = [dict(h=a.add(f"{k}/graze", x, GROUND + 2, z=1.9 + i / 10, start=-2.1 * i, flip=i % 2 == 0), kind=k, x=float(x),
                          home=float(x), state="graze", until=3.0 + 2 * i, face=-1 if i % 2 == 0 else 1)
                     for i, (k, x) in enumerate((("stag", 1105), ("doe", 1072), ("doe", 1250), ("doe", 212)))]
        far = self.birds = Actors(self.sheet, 64, clips=self.clips)
        for i in range(14):                                  # they fly by themselves: position and frame are the GPU's work
            far.add("crow/fly", -60 - 14 * (i // 2) - rng.uniform(0, 8), 62 + 7 * (i % 2 * 2 - 1) * (i // 2) * .5 + rng.uniform(-3, 3),
                    vx=17.0, start=-rng.uniform(0, 1), far=0.55)
        self.flock = 0.0
        self.torches = Actors(self.sheet, 8, clips=self.clips)
        self.band = np.array([self.torches.add("raider/walk", 0.0, 184, start=-0.17 * i, far=0.18, alpha=0.0) for i in range(5)])
        self.band_x = None

    # ── time ──
    def update(self, dt, walk=0.0):
        self.t, self.dt, self.x0, self.camera0 = self.t + dt, dt, self.x, self.camera[0]
        self.hour = (self.hour + self.pace * dt) % 24
        self.stage.wind.update(dt)
        self.storm += min(max(self.storm_to - self.storm, -dt / 7), dt / 7)
        self.stage.wind.steady, self.stage.wind.gust = 0.13 + 0.42 * self.storm, 0.35 + 0.55 * self.storm
        self._mood()
        self._me(dt, walk)
        self._deer(dt)
        self._night(dt)
        self._air(dt)
        goal = min(max(self.x + 60 * np.sign(self.v) * (abs(self.v) > 5) - W / 2, 0), WORLD - W)
        self.camera = (self.camera[0] + (goal - self.camera[0]) * min(1, dt * 1.6), 0.0)
        i = self.chop.index(self.t)
        if i != self.chop_at and i == 5:                     # the axe comes down
            self.leaves.emit(5, self.chop_x + 13, GROUND - 5, speed=(25, 60), angle=(-2.6, -0.6), life=(0.5, 1.1), color=(.72, .56, .36),
                             gravity=170, floor=GROUND + 2)
        self.chop_at = i
        self.near.set(self.boat, y=SHORE + 3 + round(0.7 * math.sin(self.t * 1.1)))
        r, push = self.sparks.rng, float(self.stage.wind.at(FIRE_X))
        if r.random() < dt * 9:
            self.sparks.emit(1, FIRE_X, GROUND - 16, speed=(14, 34), angle=(-1.9 + push * .5, -1.2 + push * .5), life=(0.8, 2.4),
                             color=(1, .5, .16), gravity=-7, drag=0.5, spread=(3, 3))
        self.sparks.update(dt)

    def _mood(self):
        s = self.stage
        s.look, self.sky = mood(self.hour)
        s.water = WATER
        if self.storm > 0:
            bright = min(1.0, sum(self.sky.light) / 1.6)     # a storm at night is dark, too
            wild = replace(STORM, saturation=0.84, ambient=tuple(a + (b - a) * bright for a, b in zip(s.look.ambient, STORM.ambient)))
            s.look = mix(s.look, wild, self.storm * 0.85)
            self.sky = replace(mix(self.sky, STORM_SKY, self.storm * 0.8 * bright),
                               clouds=self.sky.clouds + (1.0 - self.sky.clouds) * self.storm,
                               disc=(*self.sky.disc[:2], self.sky.disc[2] if self.storm < 0.35 else 0.0),
                               disc_color=tuple(c * max(0.0, 1 - 2.8 * self.storm) for c in self.sky.disc_color),
                               halo=self.sky.halo * max(0.0, 1 - 2.8 * self.storm))
            s.water = replace(WATER, ripple=1.0 + 0.8 * self.storm)

    def mount(self):
        """Off the horse, or on again if it stands close."""
        if self.riding or abs(self.x - self.horse_x) < 26:
            self.riding = not self.riding
            self.horse_x = self.x
            self.near.set(self.horse, x=self.x, flip=self.face < 0, alpha=0.0 if self.riding else 1.0)
            self.x += 0 if self.riding else 14 * self.face
            self.x0 = self.x

    def _me(self, dt, walk):
        top = 78.0 if self.riding else 27.0
        self.v += (walk * top - self.v) * min(1, dt * (3 if self.riding else 10))
        self.x = min(max(self.x + self.v * dt, 40), WORLD - 40)
        speed, who = abs(self.v), "rider" if self.riding else "wanderer"
        if speed > 2:
            self.face = 1 if self.v > 0 else -1
        clip = f"{who}/idle" if speed < 2 else "rider/trot" if self.riding and speed > 30 else f"{who}/walk"
        at = dict(x=self.x, flip=self.face < 0)
        if clip != self.was:
            self.was = clip
            at |= dict(clip=clip, start=self.t, rate=1.0)
            if not clip.endswith("idle"):                    # the feet keep up with the ground
                at["rate"] = (78.0 if clip == "rider/trot" else 27.0) / art.PACE[clip]
        self.near.set(self.me, **at)

    def _deer(self, dt):
        for d in self.deer:
            old = d["state"]
            d["until"] -= dt
            if old != "run" and abs(self.x - d["x"]) < 85:
                d["state"], d["until"], d["face"] = "run", 2.4, 1 if d["x"] > self.x else -1
            elif d["until"] < 0:
                d["state"], d["until"] = ("idle", 2.2) if old != "idle" else ("graze", 5.0 + d["home"] % 3)
            if d["state"] == "run":
                d["x"] += d["face"] * 100 * dt
                if not 30 < d["x"] < WORLD - 30:             # at the world's end they turn round
                    d["face"] = -d["face"]
                    d["x"] = min(max(d["x"], 31), WORLD - 31)
            if d["state"] != old or old == "run":
                more = dict(clip=f"{d['kind']}/{d['state']}", start=self.t) if d["state"] != old else {}
                self.near.set(d["h"], x=d["x"], flip=d["face"] < 0, **more)

    def _night(self, dt):
        """After dark a band with torches passes behind the trees."""
        if self.band_x is None and (self.hour > 21.3 or self.hour < 3):
            self.band_x = self.camera[0] * 0.55 + W + 30
        if self.band_x is not None:
            self.band_x -= 19 * dt
            on = self.band_x > self.camera[0] * 0.55 - 160
            self.torches.set(self.band, x=self.band_x + np.array([0, 17, 29, 48, 61]), alpha=float(on), flip=True)
            if not on and 5 < self.hour < 20:
                self.band_x = None

    def _air(self, dt):
        r, cam, wind = self.leaves.rng, self.camera[0], self.stage.wind
        if r.random() < dt * (2.2 + 9 * self.storm):
            self.leaves.emit(1, cam + r.uniform(-80, W), r.uniform(10, 120), speed=(2, 12), life=(6, 11), drag=0.9, gravity=16,
                             color=((.80, .55, .16), (.70, .38, .14), (.45, .47, .18))[r.integers(3)], floor=GROUND + r.uniform(0, 5))
        fall = (self.leaves.life > 0) & (self.leaves.grav < 50) & (self.leaves.pos[:, 1] < self.leaves.floor)
        if fall.any():
            p = self.leaves.pos[fall]
            self.leaves.vel[fall, 0] += (70 * wind.at(p[:, 0]) + 14 * np.sin(self.t * 2.6 + p[:, 1] * 0.13)) * dt
        self.leaves.update(dt)
        dark = self.hour > 20.3 or self.hour < 4.5
        if dark and self.storm < 0.3 and r.random() < dt * 9:
            self.flies.emit(1, cam + r.uniform(0, W), GROUND - 3 - r.random() ** 2 * 60, speed=(2, 9), life=(1.2, 3.6),
                            color=(.62, .85, .22), jitter=.25)
        self.flies.vel += r.normal(0, 14, self.flies.vel.shape) * dt
        self.flies.update(dt)
        self.flock += dt
        if self.flock > 70:                                  # the crows come round again
            self.flock = 0.0
            i = np.flatnonzero(self.birds.get(np.arange(14), "vx") > 0)
            self.birds.set(i, x=self.camera[0] * 0.1 - 60 - 7.0 * i, since=self.t)

    def draw(self, alpha=1.0):
        """alpha: how far between the last tick and this one (kor.app): what moves is drawn there."""
        s, t = self.stage, self.t - (1 - alpha) * self.dt
        camera = self.camera0 + (self.camera[0] - self.camera0) * alpha
        self.near.set(self.me, x=self.x0 + (self.x - self.x0) * alpha)
        s.begin((camera, 0.0), t)
        s.sky(self.sky)
        s.land(self.hills)
        s.actors(self.birds, 0.1)
        for row, parallax in self.rows:
            s.actors(row, parallax)
        s.land(self.rise)
        s.actors(self.torches, 0.55)
        s.actors(self.mid, 0.55)
        s.land(self.ground)
        s.actors(self.near)
        s.fires(self.fires)
        s.particles(self.leaves)
        s.particles(self.sparks)
        s.particles(self.flies)
        s.actors(self.front, 1.5)
        s.rain(self.storm)
        left = min(1.0, max(0.0, 9 - self.t)) if self.hint else 0.0
        self.hud.begin()
        if left > 0:
            text(self.hud, self.hint, W / 2, 10, (0.95, 0.92, 0.85), align=0.5, alpha=round(left, 1))
        s.overlay.show(self.hud)


class River(Game):
    def __init__(self, **options):
        self.options = options

    def load(self, app):
        self.scene = Scene(app.canvas, **self.options)
        for name, *keys in (("left", "a", "left", "pad_left"), ("right", "d", "right", "pad_right"), ("mount", "f", "pad_y"),
                            ("hour", "t", "pad_rb"), ("rain", "r", "pad_x"), ("quit", "escape", "pad_back")):
            app.input.bind(name, *keys)

    def update(self, dt):
        inp, s = self.app.input, self.scene
        if inp.pressed("quit"):
            self.app.quit()
        if inp.pressed("mount"):
            s.mount()
        if inp.pressed("hour"):
            s.hour += 1
        if inp.pressed("rain"):
            s.storm_to = 1.0 - s.storm_to
        s.update(dt, inp.axis("left", "right") or inp.stick("left")[0])

    def draw(self, stage, alpha):
        self.scene.draw(alpha)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="kor's stage: a river, a forest, a camp")
    ap.add_argument("--hour", type=float, default=17.5, help="0 … 24")
    ap.add_argument("--pace", type=float, default=1 / 6, help="hours that pass in a second; 0: time stands still")
    ap.add_argument("--seconds", type=float, default=None, help="closes by itself")
    a = ap.parse_args()
    print(App("river", canvas=Stage(W, H), window=(1920, 1080)).run(River(hour=a.hour, pace=a.pace), seconds=a.seconds))
