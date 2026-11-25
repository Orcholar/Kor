"""Scenes. A scene is set up once on the host (numpy: `Scene.setup`, 40–400 ms at 4K) and drawn every frame
by kernels (`GScene.draw`). `prepare()` does the slow host part on a worker thread without any Warp calls;
`GScene.commit()` then only copies the packed arrays to the device on the main thread."""

from __future__ import annotations

import concurrent.futures
import threading

import numpy as np
import warp as wp

from .util import F32


class Ctx:
    """What a scene sees each frame: time, the sample grid's size and shape, and what the music is doing.
    Apps extend it (subclass with more __slots__) with whatever their scenes react to."""
    __slots__ = ("t", "dt", "W", "H", "a", "sx", "sy", "beat", "kick", "snare", "level", "info")


class Scene:
    """Draws (ch, fg, bg) for a W×H *pixel* grid every frame.
    a = pixel height/width (2 for text cells, 1 for half-blocks and braille dots);
    sx/sy = pixels per cell across/down. Scenes use them so shapes keep their
    proportions and motion keeps its on-screen speed in every mode."""

    name = "scene"

    def __init__(self, rng):
        self.rng = rng
        self.size = None
        self.init()
        self.recolor()

    def init(self):
        pass

    def recolor(self):  # the 'c' key: a fresh colour scheme
        pass

    def setup(self, W, H):
        pass

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def u(self, lo, hi, n=None):
        return self.rng.uniform(lo, hi, n)

    def ensure(self, c):
        """Run setup if the pixel grid changed (also used by the GPU renderer)."""
        if self.size != (c.W, c.H, c.a):
            self.size = (c.W, c.H, c.a)
            self.a, self.sx, self.sy = c.a, c.sx, c.sy
            self.dens = min(1.0, 2.0 / (c.sx * c.sy))
            cols = np.arange(c.W, dtype=F32)
            rows = np.arange(c.H, dtype=F32)
            self.X, self.Y = np.meshgrid((cols - c.W / 2) / (c.H * c.a / 2), (rows - c.H / 2) / (c.H / 2))
            self.R = np.hypot(self.X, self.Y)
            self.rows, self.cols = np.mgrid[0:c.H, 0:c.W]
            self.setup(c.W, c.H)


class Packed:
    """A device array that pack() left in host memory, for commit() to copy over."""
    __slots__ = ("a", "dtype")

    def __init__(self, a, dtype):
        self.a, self.dtype = a, dtype


def in_background(fn, *args):
    """Run fn on a daemon thread (so quitting never waits for it); returns a Future."""
    fut = concurrent.futures.Future()

    def run():
        try:
            fut.set_result(fn(*args))
        except BaseException as e:
            fut.set_exception(e)
    threading.Thread(target=run, daemon=True, name="kor-scene-prep").start()
    return fut


def prepare(gs, size, recolor=False):
    """The slow part of bringing up a scene (numpy setup: 40–400 ms at 4K), without any Warp calls, so it can
    run on a worker thread. Warp's docs don't cover using it from several host threads, so the device copies
    are left to commit() on the main thread."""
    if recolor:
        gs.cpu.recolor()                     # a new time of day; re-runs setup at the current size
    else:
        c = Ctx()
        c.W, c.H, c.a, c.sx, c.sy = size
        gs.cpu.ensure(c)
    gs.pack((size[0], size[1]))
    return gs


class GScene:
    """Wraps a host Scene (`cpu`): reuses its one-time setup, draws each frame with kernels (subclasses: draw)."""

    def __init__(self, cpu, dev):
        self.cpu, self.dev = cpu, dev
        self.sized = None
        self.seed = 1
        self.packing = None

    @property
    def name(self):
        return self.cpu.name

    def recolor(self):
        self.cpu.recolor()
        self.__dict__.pop("_colours", None)
        self.upload()

    def ensure(self, c):
        if self.sized != (c.W, c.H):
            self.cpu.ensure(c)
            self.sized = (c.W, c.H)
            self.__dict__.pop("_colours", None)
            self.upload()

    def colours(self, make):
        """Colours that depend only on the scene's time of day, made on first use instead of every frame."""
        col = self.__dict__.get("_colours")
        if col is None:
            col = self._colours = make()
        return col

    def pack(self, sized):
        """upload() with every array left in host memory (no Warp calls): safe on a worker thread."""
        self.packing = sized
        try:
            self.upload()
        except BaseException:
            self.packing = None
            raise

    def commit(self):
        """Main thread: copy what pack() prepared to the device (only the host→device copies are left)."""
        def put(v):
            if isinstance(v, Packed):
                return wp.array(v.a, dtype=v.dtype, device=self.dev)
            if isinstance(v, list):
                return [put(x) for x in v]
            if isinstance(v, tuple):
                return tuple(put(x) for x in v)
            if isinstance(v, dict):
                return {k: put(x) for k, x in v.items()}
            return v
        for k, v in list(vars(self).items()):
            setattr(self, k, put(v))
        self.sized, self.packing = self.packing, None

    # helpers
    def arr(self, a, dtype=float):
        a = np.ascontiguousarray(a, F32) if dtype is wp.vec3 else np.ascontiguousarray(a)
        if self.packing:
            return Packed(a, dtype)
        return wp.array(a, dtype=dtype, device=self.dev)

    def stops(self, pts):
        """A colour ramp as (positions, colours) arrays for ramp() in kernels."""
        xs = np.array([p for p, _ in pts], F32)
        cs = np.array([c for _, c in pts], F32) / 255
        return self.arr(xs), self.arr(cs, wp.vec3)
