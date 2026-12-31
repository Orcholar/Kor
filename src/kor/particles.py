"""Particles: simulated on the host with numpy (thousands cost tens of µs a tick), drawn by kernels. They are packed and
sent once per tick, in world coordinates: frames in between only pass another camera.

Solid particles go through an id buffer (the newest slot wins a pixel), so the result doesn't depend on thread order.
Glowing ones add light and belong after Canvas.light(). On a Stage (a GBuffer), solid ones are lit like everything else and
glowing ones light the scene."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from .gbuffer import Surface, put_surface, to_linear1
from .launch import launch, upload
from .util import F32

vec6 = wp.types.vector(length=6, dtype=float)                # x y size r g b


@wp.kernel
def k_ids_clear(ids: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    ids[i, j] = -1


@wp.kernel
def k_ids(ids: wp.array2d(dtype=wp.int32), p: wp.array(dtype=vec6), n: int, camera: wp.vec2, W: int, H: int):
    k = wp.tid()
    if k >= n:
        return
    q = p[k]
    s = int(q[2])
    x0 = int(wp.floor(q[0])) - int(camera[0])                # (the camera is whole: taken off before the floor, rounding
    y0 = int(wp.floor(q[1])) - int(camera[1])                # could push a particle into the next pixel)
    for y in range(wp.max(y0, 0), wp.min(y0 + s, H)):
        for x in range(wp.max(x0, 0), wp.min(x0 + s, W)):
            wp.atomic_max(ids, y, x, k)


@wp.kernel
def k_solid(color: wp.array2d(dtype=wp.vec3), mask: wp.array2d(dtype=float), ids: wp.array2d(dtype=wp.int32),
            p: wp.array(dtype=vec6)):
    i, j = wp.tid()
    k = ids[i, j]
    if k >= 0:
        color[i, j] = wp.vec3(p[k][3], p[k][4], p[k][5])
        mask[i, j] = 1.0


@wp.kernel
def k_glow(color: wp.array2d(dtype=wp.vec3), ids: wp.array2d(dtype=wp.int32), p: wp.array(dtype=vec6)):
    i, j = wp.tid()
    k = ids[i, j]
    if k >= 0:
        color[i, j] = color[i, j] + wp.vec3(p[k][3], p[k][4], p[k][5])


@wp.kernel
def k_solid_surface(g: Surface, ids: wp.array2d(dtype=wp.int32), p: wp.array(dtype=vec6), far: float):
    i, j = wp.tid()
    k = ids[i, j]
    if k >= 0:
        c = wp.vec3(to_linear1(p[k][3]), to_linear1(p[k][4]), to_linear1(p[k][5]))
        put_surface(g, i, j, c, 1.0, 1.0, wp.vec2(0.0, 0.0), 0.0, wp.vec3(0.0, 0.0, 0.0), 0.0, far)


@wp.kernel
def k_glow_surface(g: Surface, ids: wp.array2d(dtype=wp.int32), p: wp.array(dtype=vec6), power: float):
    i, j = wp.tid()
    k = ids[i, j]
    if k >= 0:
        g.emit[i, j] = g.emit[i, j] + wp.vec3(to_linear1(p[k][3]), to_linear1(p[k][4]), to_linear1(p[k][5])) * power


class Particles:
    """far, power: on a Stage only: how deep in the mist they are, and how bright the glowing ones."""

    def __init__(self, capacity=2048, glow=False, seed=0, far=0.0, power=2.0):
        self.cap, self.glow, self.far, self.power = capacity, glow, far, power
        self.rng = np.random.default_rng(seed)
        self.rows = np.zeros((capacity, 6), F32)              # as the device wants them: x y size r g b
        self.pos, self.size, self.col = self.rows[:, :2], self.rows[:, 2], self.rows[:, 3:]
        self.vel = np.zeros((capacity, 2), F32)
        self.life, self.span, self.grav, self.drag, self.floor = (np.zeros(capacity, F32) for _ in range(5))
        self.next = 0
        self.dev_p = None
        self.dirty = True                                     # changed since it was sent (set it if you write the arrays)
        self._decay = None                                    # (dt, drag, what they leave of the speed)

    def emit(self, n, x, y, *, speed=(10, 60), angle=(0.0, 2 * np.pi), life=(0.3, 0.8), color=(1, 1, 1), jitter=0.1,
             gravity=0.0, drag=0.0, size=1, spread=(0, 0), floor=1e9):
        """n particles from (x, y) ± spread. speed, angle (radians, y down) and life are (low, high) ranges.
        floor: the y they come to rest on."""
        n = min(int(n), self.cap)
        if n <= 0:
            return
        r = self.rng
        i = (self.next + np.arange(n)) % self.cap
        self.next = (self.next + n) % self.cap
        a, s = r.uniform(*angle, n), r.uniform(*speed, n)
        self.pos[i] = np.column_stack([x + r.uniform(-1, 1, n) * spread[0], y + r.uniform(-1, 1, n) * spread[1]])
        self.vel[i] = np.column_stack([np.cos(a) * s, np.sin(a) * s])
        self.col[i] = np.clip(np.asarray(color, F32) * r.uniform(1 - jitter, 1 + jitter, (n, 1)), 0, 1)
        self.life[i] = self.span[i] = r.uniform(*life, n)
        self.grav[i], self.drag[i], self.size[i], self.floor[i] = gravity, drag, size, floor
        self.dirty = True

    def update(self, dt):
        if not (self.life > 0).any():
            return
        self.dirty = True
        self.life -= dt                                       # (the dead just get deader: cheaper than picking out the live)
        self.vel[:, 1] += self.grav * dt
        if self._decay is None or self._decay[0] != dt or not np.array_equal(self._decay[1], self.drag):
            self._decay = dt, self.drag.copy(), np.exp(-self.drag * dt) if self.drag.any() else None
        if self._decay[2] is not None:
            self.vel[:, 0] *= self._decay[2]
            self.vel[:, 1] *= self._decay[2]
        self.pos += self.vel * dt
        down = self.pos[:, 1] > self.floor
        if down.any():
            self.pos[down, 1] = self.floor[down]
            self.vel[down] = 0

    @property
    def alive(self):
        return int((self.life > 0).sum())

    def flush(self, canvas, camera=(0, 0)):
        if self.dev_p is None:
            self.dev_p = wp.zeros(self.cap, dtype=vec6, device=canvas.dev)
            self.ids = None
            self.host = np.zeros((self.cap, 6), F32)
            self.dirty = True
        if self.ids is None or self.ids.shape != (canvas.H, canvas.W):
            self.ids = wp.zeros((canvas.H, canvas.W), dtype=wp.int32, device=canvas.dev)
        if self.dirty:
            self.dirty = False
            i = np.flatnonzero(self.life > 0)
            n = self.n = len(i)
            if n:
                np.take(self.rows, i, axis=0, out=self.host[:n], mode="clip")      # ("raise" would go through a copy)
                if self.glow:
                    fade = np.minimum(1, 2 * self.life[i] / self.span[i])
                    for c in (3, 4, 5):                       # (8× faster than numpy's (n, 3) × (n, 1))
                        self.host[:n, c] *= fade
                upload(self, self.dev_p, self.host, n)
        n = self.n
        if not n:
            return
        cam = wp.vec2(float(math.floor(camera[0])), float(math.floor(camera[1])))
        dim, d = (canvas.H, canvas.W), canvas.dev
        launch(self, k_ids_clear, dim=dim, device=d, inputs=[self.ids])
        launch(self, k_ids, dim=self.cap, device=d, inputs=[self.ids, self.dev_p, n, cam, canvas.W, canvas.H])
        surface = getattr(canvas, "g", None)
        if surface is not None:
            launch(self, k_glow_surface if self.glow else k_solid_surface, dim=dim, device=d,
                   inputs=[surface, self.ids, self.dev_p, float(self.power if self.glow else self.far)])
        elif self.glow:
            launch(self, k_glow, dim=dim, device=d, inputs=[canvas.color, self.ids, self.dev_p])
        else:
            launch(self, k_solid, dim=dim, device=d, inputs=[canvas.color, canvas.mask, self.ids, self.dev_p])
