"""Particles: simulated on the host with numpy (thousands cost tens of µs), drawn by kernels.

Solid particles go through an id buffer (the newest slot wins a pixel), so the result doesn't depend on thread order.
Glowing ones add light and belong after Canvas.light()."""

from __future__ import annotations

import numpy as np
import warp as wp

from .launch import launch
from .util import F32

vec6 = wp.types.vector(length=6, dtype=float)                # x y size r g b


@wp.kernel
def k_ids_clear(ids: wp.array2d(dtype=wp.int32)):
    i, j = wp.tid()
    ids[i, j] = -1


@wp.kernel
def k_ids(ids: wp.array2d(dtype=wp.int32), p: wp.array(dtype=vec6), n: int, W: int, H: int):
    k = wp.tid()
    if k >= n:
        return
    q = p[k]
    s = int(q[2])
    x0 = int(wp.floor(q[0]))
    y0 = int(wp.floor(q[1]))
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


class Particles:
    def __init__(self, capacity=2048, glow=False, seed=0):
        self.cap, self.glow = capacity, glow
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((capacity, 2), F32)
        self.vel = np.zeros((capacity, 2), F32)
        self.col = np.zeros((capacity, 3), F32)
        self.life, self.span, self.grav, self.drag, self.size, self.floor = (np.zeros(capacity, F32) for _ in range(6))
        self.next = 0
        self.dev_p = None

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

    def update(self, dt):
        live = self.life > 0
        if not live.any():
            return
        self.life[live] -= dt
        self.vel[:, 1] += self.grav * dt
        self.vel *= np.exp(-self.drag * dt)[:, None]
        self.pos += self.vel * dt
        down = self.pos[:, 1] > self.floor
        self.pos[down, 1] = self.floor[down]
        self.vel[down] = 0

    @property
    def alive(self):
        return int((self.life > 0).sum())

    def flush(self, canvas, camera=(0, 0)):
        if self.dev_p is None:
            self.dev_p = wp.zeros(self.cap, dtype=vec6, device=canvas.dev)
            self.ids = wp.zeros((canvas.H, canvas.W), dtype=wp.int32, device=canvas.dev)
            self.host = np.zeros((self.cap, 6), F32)
        i = np.flatnonzero(self.life > 0)
        n = len(i)
        if not n:
            return
        self.host[:n, :2] = self.pos[i] - np.floor(np.asarray(camera, F32))
        self.host[:n, 2] = self.size[i]
        fade = np.minimum(1, 2 * self.life[i] / self.span[i])[:, None] if self.glow else 1
        self.host[:n, 3:] = self.col[i] * fade
        wp.copy(self.dev_p, wp.array(self.host, dtype=vec6, device="cpu", copy=False), count=n)
        dim, d = (canvas.H, canvas.W), canvas.dev
        launch(self, k_ids_clear, dim=dim, device=d, inputs=[self.ids])
        launch(self, k_ids, dim=self.cap, device=d, inputs=[self.ids, self.dev_p, n, canvas.W, canvas.H])
        if self.glow:
            launch(self, k_glow, dim=dim, device=d, inputs=[canvas.color, self.ids, self.dev_p])
        else:
            launch(self, k_solid, dim=dim, device=d, inputs=[canvas.color, canvas.mask, self.ids, self.dev_p])
