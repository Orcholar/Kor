"""Frame times of named scenes, without a window, against the budget (DESIGN.md: a 360 Hz screen, RTX 3060 Ti).

    uv run python tools/bench.py                       every scene; the exit code is 1 if one is over its budget
    uv run python tools/bench.py text sprites --frames 2000 --rounds 5
    uv run python tools/bench.py --load my_scenes.py   a file that registers more (from bench import scene)

A scene is a factory(dev) → (canvas, draw): `draw(i)` draws frame i on the canvas, which has present(pix, w, h):

    @scene("many trees", python=0.4)                   # its own budget where it differs, in ms
    def trees(dev):
        ...
        return canvas, draw

What is measured, per frame, at 1920×1080:
  python   draw + present + submitting the frame: what the game's thread is busy with
  gpu      from then until the GPU has finished (it can start earlier only where a frame is split, see kor.launch)
  frame    both together: they overlap in a game, so this is the cautious figure
Other programs only ever make these larger, so a scene is run several times and its best round counts."""

from __future__ import annotations

import argparse
import gc
import runpy
import sys
import time

import numpy as np
import warp as wp

from kor.launch import FrameGraph

BUDGET = {"python": 0.5, "gpu": 1.8, "frame": 2.8}            # ms: the medians of the first two, the p99 of the last
SCENES = {}


def scene(name, **budget):
    if not budget.keys() <= BUDGET.keys():
        raise ValueError(f"a budget has {', '.join(BUDGET)}, not {', '.join(budget)}")

    def add(factory):
        SCENES[name] = factory, BUDGET | budget
        return factory
    return add


# ── scenes ──
def _sheet(dev, sizes=(8, 16, 24, 32)):
    from kor.font import add_font
    from kor.sprites import Sheet
    s, rng = Sheet(), np.random.default_rng(0)
    for n in sizes:
        a = rng.integers(60, 255, (n, n, 4)).astype(np.uint8)
        a[..., 3] = np.where(np.hypot(*(np.mgrid[:n, :n] - (n - 1) / 2)) < n / 2, 255, 0)
        s.add(f"ball{n}", a)
    add_font(s)
    return s.build(dev)


@scene("sprites", python=1.2)                                 # (a Python call per sprite: kor.actors is for more than this)
def sprites(dev):
    """400 moving, turning sprites through a SpriteBatch, 40 lights."""
    from kor.canvas import Canvas
    from kor.sprites import SpriteBatch
    cv, b, rng = Canvas(480, 270, dev), SpriteBatch(_sheet(dev)), np.random.default_rng(1)
    at = [(float(x), float(y), f"ball{n}", float(a)) for x, y, n, a in
          zip(rng.uniform(0, 480, 400), rng.uniform(0, 270, 400), rng.choice([8, 16, 24, 32], 400), rng.uniform(-3, 3, 400))]
    lights = np.column_stack([rng.uniform(0, 480, 40), rng.uniform(0, 270, 40), rng.uniform(20, 60, 40), rng.random((40, 3))])

    def draw(i):
        cv.clear((0.2, 0.25, 0.35), 1.0)
        b.begin((i * 0.3, 0))
        for x, y, name, a in at:
            b.draw(name, x + i * 0.3, y, angle=a + i * 0.01)
        b.flush(cv)
        cv.light((0.3, 0.3, 0.4), lights)
    return cv, draw


def _hud(b, i):
    from kor.font import text
    b.begin()
    for k in range(6):                                        # ~190 glyphs with their shadows; one number changes
        text(b, f"line {k} of a status", 6, 6 + 12 * k, (1, 0.9, 0.6))
    text(b, f"score {i // 120}", 474, 6, align=1.0)
    b.rect(200, 250, 80, 10, (0.8, 0.3, 0.2))


@scene("text")
def text_batch(dev):
    """A HUD in a SpriteBatch: text() remembers its lines, the batch is sent every frame."""
    from kor.canvas import Canvas
    from kor.sprites import SpriteBatch
    cv, b = Canvas(480, 270, dev), SpriteBatch(_sheet(dev), lit=0.0)

    def draw(i):
        cv.clear((0.2, 0.25, 0.35))
        _hud(b, i)
        b.flush(cv)
    return cv, draw


@scene("text layer", python=0.15)
def text_layer(dev):
    """The same HUD in a TextLayer: sent only when it changes."""
    from kor.canvas import Canvas
    from kor.font import TextLayer
    cv, b = Canvas(480, 270, dev), TextLayer(_sheet(dev), lit=0.0)

    def draw(i):
        cv.clear((0.2, 0.25, 0.35))
        _hud(b, i)
        b.flush(cv)
    return cv, draw


@scene("particles")
def particles(dev):
    """2 × 4000 particles, simulated at 60 Hz, drawn at 360."""
    from kor.canvas import Canvas
    from kor.particles import Particles
    cv, solid, glow = Canvas(480, 270, dev), Particles(4000, seed=1), Particles(4000, glow=True, seed=2)
    for p in (solid, glow):
        p.emit(4000, 240, 135, speed=(0, 60), life=(1e4, 2e4), spread=(230, 120), color=(0.5, 0.3, 0.2))

    def draw(i):
        cv.clear((0.2, 0.25, 0.35))
        for p in (solid, glow):
            if i % 6 == 0:
                p.emit(20, 240, 135, life=(1, 3), color=(1, 0.7, 0.3))
                p.update(1 / 60 if i % 12 else -1 / 60)      # there and back, so that they stay on the screen
            p.flush(cv, (i * 0.1, 0))
    return cv, draw


@scene("stage")
def stage(dev):
    """The stress target of DESIGN.md: 10,000 moving actors, 100 lamps, light, water and bloom."""
    from kor.actors import Actors
    from kor.finish import Finish, Look, Water
    from kor.gbuffer import GBuffer
    from kor.light import LightField
    from kor.wind import Wind
    W, H, n, rng = 480, 270, 10_000, np.random.default_rng(1)
    g, light, wind, look, water = GBuffer(W, H, dev), LightField(W, H, dev), Wind(), Look(), Water(y=200)
    finish, actors = Finish(g, light, dev), Actors(_sheet(dev), capacity=n)
    actors.add("ball8", rng.uniform(0, W, n), rng.uniform(90, H, n), vx=rng.uniform(-4, 4, n), sway=1.0)
    lamps = np.column_stack([rng.uniform(0, W, 100), rng.uniform(0, H, 100), np.full(100, 6.0), rng.random((100, 3))])

    class Stage:
        t = 0.0

        def present(self, pix, w, h):
            finish.render(pix, w, h, look, water, wind=wind, t=self.t)
    cv = Stage()

    def draw(i):
        cv.t = i / 360
        wind.update(1 / 360)
        g.wipe((0.1, 0.12, 0.2))
        actors.flush(g, (0, 0), cv.t, wind)
        light.lamps(lamps)
        light.solve(g, sky=(0.1, 0.1, 0.2))
    return cv, draw


# ── measuring ──
def measure(factory, dev, frames=1000, rounds=3, size=(1920, 1080), graphs=True):
    """The best round of a scene: {"python": (p50, p99), "gpu": …, "frame": …} in ms, and the graph's statistics."""
    dev = wp.get_device(dev)
    canvas, draw = factory(dev)
    graph, pix, i = FrameGraph(dev, graphs), wp.zeros(size[0] * size[1], dtype=wp.uint32, device=dev), 0

    def run(n):
        nonlocal i
        out = np.zeros((n, 3))
        for k in range(n):
            t0 = time.perf_counter()
            with graph:
                draw(i)
                canvas.present(pix, *size)
            t1 = time.perf_counter()
            wp.synchronize_device(dev)
            t2 = time.perf_counter()
            out[k] = t1 - t0, t2 - t1, t2 - t0
            i += 1
        return np.percentile(out * 1e3, (50, 99), axis=0)
    run(max(10, frames // 10))                                # loads modules, builds the graph, fills the caches
    gc.collect()
    gc.freeze()
    try:
        best = np.min([run(frames) for _ in range(rounds)], axis=0)
    finally:
        gc.unfreeze()
    return {k: (float(best[0, c]), float(best[1, c])) for c, k in enumerate(("python", "gpu", "frame"))}, graph.stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="frame times of scenes against the budget")
    ap.add_argument("scenes", nargs="*", help="default: all")
    ap.add_argument("--load", action="append", default=[], metavar="FILE", help="a Python file that registers scenes")
    ap.add_argument("--dev", default=None, help="default: the NVIDIA card")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-graph", action="store_true", help="launch every kernel by itself")
    a = ap.parse_args(argv)
    wp.config.quiet = True
    sys.modules.setdefault("bench", sys.modules[__name__])    # what `from bench import scene` in a loaded file means
    for f in a.load:
        runpy.run_path(f)
    unknown = [n for n in a.scenes if n not in SCENES]
    if unknown:
        ap.error(f"no scene {', '.join(unknown)}; there are {', '.join(SCENES)}")
    dev, over = a.dev or wp.get_preferred_device(), []
    print(f"{'ms':<14}{'python':>8}{'p99':>8}{'gpu':>8}{'p99':>8}{'frame':>8}{'p99':>8}")
    for name in a.scenes or SCENES:
        factory, budget = SCENES[name]
        try:
            m, stats = measure(factory, dev, a.frames, a.rounds, graphs=not a.no_graph)
        except ModuleNotFoundError as e:                      # a part of kor that isn't there (yet). Anything else is
            if not (e.name or "").startswith("kor."):         # broken, and must not pass as within budget
                raise
            print(f"{name:<14}skipped: {e}")
            continue
        bad = [f"{k} {v:.2f} > {budget[k]}" for k, v in
               (("python", m["python"][0]), ("gpu", m["gpu"][0]), ("frame", m["frame"][1])) if v > budget[k]]
        over += bad
        print(f"{name:<14}" + "".join(f"{v:8.3f}" for k in m for v in m[k]) + ("   OVER: " + ", ".join(bad) if bad else "")
              + (f"   ({stats['captures']} graphs built)" if stats["captures"] > 2 else ""), flush=True)
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
