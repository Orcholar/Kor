"""The lit pixel look, tied together: a canvas whose pixels know what they are, light that is computed, and a finish.

    stage = Stage(480, 270)
    stage.look, stage.water = NIGHT, Water(y=196)

    def draw(self, stage, alpha):                    # as an App's canvas: App("game", canvas=stage)
        stage.begin(camera, t)
        stage.sky(sky)                               # from the back to the front …
        stage.land(hills)
        stage.actors(trees, parallax=0.5)
        stage.actors(people)
        stage.fires(fires)
        stage.particles(sparks)                      # … and App presents it: light is solved, then the picture finished

The modules underneath (kor.gbuffer, light, finish, actors, backdrop) can be used by themselves; see DESIGN.md."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .backdrop import Rain, SkyDome
from .finish import Finish, Look, Overlay
from .gbuffer import GBuffer
from .light import LightField
from .wind import Wind


class Stage:
    def __init__(self, W=480, H=270, dev=None):
        self.W, self.H = W, H
        self.g = GBuffer(W, H, dev)
        self.dev = self.g.dev
        self.light = LightField(W, H, self.dev)
        self.finish = Finish(self.g, self.light, self.dev)
        self.overlay = Overlay(W, H, self.dev)       # HUD: see kor.finish.Overlay
        self.wind = Wind()                           # call wind.update(dt) once a tick
        self.look, self.water = Look(), None         # replace them at any time; Look.mix() goes from one to another
        self.sky_light = (0.0, 0.0, 0.0)             # what falls from above; sky() sets it
        self.camera, self.t = (0.0, 0.0), 0.0
        self._dome, self._rain, self._solved = SkyDome(), Rain(), False

    # ── drawing, from the back to the front ──
    def begin(self, camera=(0.0, 0.0), t=0.0, color=None):
        """Starts a frame. camera: the world position of the top-left corner; t: seconds. color (linear light): fills the
        canvas; only needed if no sky() covers it."""
        self.camera, self.t, self._solved = (float(camera[0]), float(camera[1])), float(t), False
        self.light.forget_lamps()                    # of a frame that was drawn but never shown
        if color is not None:
            self.g.wipe(color)

    def sky(self, sky):
        self.sky_light = sky.light
        self._dome.draw(self.g, sky, self.wind, self.t)

    def land(self, land):
        land.draw(self.g, self.camera)

    def actors(self, actors, parallax=1.0):
        """parallax: how much of the camera's way this layer goes; far ones less."""
        actors.flush(self.g, self._cam(parallax), self.t, self.wind)

    def particles(self, particles, parallax=1.0):
        particles.flush(self.g, self._cam(parallax))

    def fires(self, fires, parallax=1.0):
        fires.draw(self.g, self.light, self._cam(parallax), self.wind, self.t)

    def rain(self, amount):
        """0 … 1; it falls before everything drawn so far, and ends at the water."""
        self._rain.draw(self.g, amount, self.camera, self.wind, self.t, self.water.y if self.water else self.H)

    def lamp(self, x, y, radius, color, parallax=1.0):
        """A light at a world position whose source isn't drawn; this frame only."""
        cam = self._cam(parallax)
        self.light.lamp(x - cam[0], y - cam[1], radius, color)

    def _cam(self, parallax):
        return math.floor(self.camera[0] * parallax + 0.5), math.floor(self.camera[1] * parallax + 0.5)

    @property
    def fade(self):
        """0: black, 1: the picture."""
        return self.finish.fade

    @fade.setter
    def fade(self, v):
        self.finish.fade = v

    def cut(self):
        """Call when the scene changes at once: the light of the old one must not linger."""
        self.light.reset()

    # ── what App needs of a canvas ──
    def present(self, pix, w, h):
        if not self._solved:                         # (a second present of the same frame must not bounce the light again)
            self._solved = True
            self.light.solve(self.g, sky=self.sky_light)
        self.finish.render(pix, w, h, self.look, self.water, self.overlay, self.wind, self.t, self.camera)

    def image(self, w=None, h=None):
        """The frame as a PIL image, at the canvas's size or any other (a readback: for tests and screenshots)."""
        from PIL import Image
        w, h = w or self.W, h or self.H
        pix = wp.zeros(w * h, dtype=wp.uint32, device=self.dev)
        self.present(pix, w, h)
        return Image.fromarray(np.ascontiguousarray(pix.numpy().view(np.uint8).reshape(h, w, 4)[::-1, :, :3]), "RGB")
