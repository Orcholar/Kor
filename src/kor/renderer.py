"""The frame: scene → sample buffer → cells → pixels, with dissolves between scenes, auto-exposure and a
status bar. The renderer knows nothing about which scenes exist: a `show` object owns them."""

from __future__ import annotations

import re
import time

import numpy as np
import warp as wp

from .cells import Atlas, k_cells_ascii, k_cells_blocks, k_cells_braille
from .glyphs import EDGE_IDX, EDGE_SET, GLYPH_SHAPES, GLYPH_T, INK, SHADE_RAMP
from .gpu import k_dissolve
from .launch import FrameGraph, launch
from .raster import raster_kernel
from .util import F32


LOOKS = ("ascii", "blocks", "braille")


class Renderer:
    """Draws the show's current scene (and the outgoing one during a dissolve) every frame.

    `show(rng, dev, prefetch)` builds the object that owns the scenes. The renderer uses only:
      .scene, .prev            GScene-likes with ensure(c) and draw(c, out); prev is None outside a dissolve
      .fade_t, .FADE           when the current dissolve began, and how long it lasts (s)
      .context(t, dt, W, H, s, timeline, a, sx, sy) → the frame's Ctx"""

    def __init__(self, canvas=(3840, 2160), cell=(8, 16), dev=None, seed=None, hud=True, prefetch=True,
                 graphs=False, show=None):
        if show is None:
            raise TypeError("Renderer needs show=: a callable (rng, dev, prefetch) returning the show")
        self.dev = dev or wp.get_preferred_device()
        self.OW, self.OH = canvas
        self.cw, self.ch = cell
        self.hcw, self.hch = cell[0] * 2, cell[1] * 2          # the status bar uses double-size characters
        self.hud_on = hud
        self.hud_bg = wp.vec3(0.055, 0.05, 0.063)                # status-bar background
        self.atlas = Atlas(self.cw, self.ch, self.dev)
        self.hatlas = Atlas(self.hcw, self.hch, self.dev)
        self.look = "ascii"
        self.rng = np.random.default_rng(seed)
        self.show = show(np.random.default_rng(self.rng.integers(1 << 32)), self.dev, prefetch)
        self.expo = 0.75
        self.frame_no = 0
        self.layout()
        # tables for the ascii look
        ramp = "".join(chr(c) for c in SHADE_RAMP)
        self.ramp_idx = wp.array(self.atlas.idx(ramp), dtype=wp.int32, device=self.dev)
        self.ramp_ink = wp.array(np.array([INK[ord(g)] for g in ramp], F32), dtype=float, device=self.dev)
        edges = [g for g, _ in GLYPH_SHAPES if g in EDGE_SET]
        self.edge_idx = wp.array(self.atlas.idx("".join(edges)), dtype=wp.int32, device=self.dev)
        self.edge_t = wp.array(GLYPH_T[EDGE_IDX], dtype=float, device=self.dev)
        self.half = self.atlas.index[0x2580]
        self.braille0 = self.atlas.index[0x2801]
        self.timings = {}
        self.graph = FrameGraph(self.dev, graphs)               # off: every launch goes out directly

    def layout(self):
        self.scene_h = self.OH - (self.hch if self.hud_on else 0)
        self.rows, self.cols = self.scene_h // self.ch, self.OW // self.cw
        self.SW, self.SH = self.cols * 2, self.rows * 4          # 2×4 samples per character cell
        d = self.dev
        self.buf = wp.zeros((self.SH, self.SW), dtype=wp.vec3, device=d)
        self.buf_old = wp.zeros((self.SH, self.SW), dtype=wp.vec3, device=d)
        self.glyph = wp.zeros((self.rows, self.cols), dtype=wp.int32, device=d)
        self.fg = wp.zeros((self.rows, self.cols), dtype=wp.vec3, device=d)
        self.bg = wp.zeros((self.rows, self.cols), dtype=wp.vec3, device=d)
        self.lum = wp.zeros((self.rows, self.cols), dtype=float, device=d)
        self.lum_host = wp.empty((self.rows, self.cols), dtype=float, device="cpu", pinned=d.is_cuda)
        self.lum_evt = None                                  # the pending exposure readback (update_exposure)
        self.hud_text = None
        self.hud_n = self.OW // self.hcw
        self.hud_g = wp.zeros(self.hud_n, dtype=wp.int32, device=d)
        self.hud_fg = wp.zeros(self.hud_n, dtype=wp.vec3, device=d)

    def context(self, t, dt, engine, timeline):
        return self.show.context(t, dt, self.SW, self.SH, engine.position(), timeline, 1.0, 2, 4)

    def render_scene(self, c):
        """Draw the current scene (and the outgoing one during a dissolve) into the sample buffer."""
        sh = self.show
        sh.scene.ensure(c)
        sh.scene.draw(c, self.buf)
        p = (c.t - sh.fade_t) / sh.FADE
        if sh.prev is not None and p < 1:
            sh.prev.ensure(c)
            sh.prev.draw(c, self.buf_old)
            launch(self, k_dissolve, dim=(self.SH, self.SW), device=self.dev, inputs=[self.buf, self.buf_old, p, int(sh.fade_t * 1000) % 100000])
        elif sh.prev is not None:
            sh.prev = None

    def render_cells(self):
        dim = (self.rows, self.cols)
        if self.look == "ascii":
            launch(self, k_cells_ascii, dim=dim, device=self.dev,
                      inputs=[self.buf, self.glyph, self.fg, self.bg, self.lum, self.expo, self.ramp_idx, self.ramp_ink,
                              self.edge_idx, self.edge_t])
        elif self.look == "blocks":
            launch(self, k_cells_blocks, dim=dim, device=self.dev, inputs=[self.buf, self.glyph, self.fg, self.bg, self.lum, self.half])
        else:
            launch(self, k_cells_braille, dim=dim, device=self.dev,
                      inputs=[self.buf, self.glyph, self.fg, self.bg, self.lum, self.expo, self.braille0])

    def update_exposure(self):
        """Auto-exposure (like a camera) from the brightness of the cells, every 15 frames. On CUDA the readback is
        asynchronous: copy into pinned host memory now and use it next time, so the render thread never waits for
        the GPU here (lum.numpy() did: a sync + 255 KB D2H every 15 frames). Exposure lags one period (15 frames)."""
        if not self.dev.is_cuda:
            self.expo = float(max(40 / 255, np.percentile(self.lum.numpy(), 97)))
            return
        if self.lum_evt is not None:
            wp.synchronize_event(self.lum_evt)               # recorded 15 frames ago: long done
            self.expo = float(max(40 / 255, np.percentile(self.lum_host.numpy(), 97)))
        wp.copy(self.lum_host, self.lum)
        self.lum_evt = wp.record_event(self.lum_evt)

    def set_hud(self, text_ansi):
        if text_ansi == self.hud_text:                       # the status line changes a few times a second
            return
        self.hud_text = text_ansi
        codes, cols = [], []
        col = (200, 200, 200)
        for part in re.split(r"(\x1b\[38;2;\d+;\d+;\d+m)", text_ansi):
            m = re.match(r"\x1b\[38;2;(\d+);(\d+);(\d+)m", part)
            if m:
                col = tuple(map(int, m.groups()))
                continue
            for chh in part:
                codes.append(self.hatlas.index.get(ord(chh), 0))
                cols.append(col)
        codes = (codes + [0] * self.hud_n)[: self.hud_n]
        cols = (cols + [(0, 0, 0)] * self.hud_n)[: self.hud_n]
        self.hud_g.assign(np.array(codes, np.int32))
        self.hud_fg.assign(np.array(cols, F32) / 255)

    def raster(self, pix, view=None):
        """Cells → pixels. view=None: the whole canvas (OW×OH) into `pix`. view=(w, h): the canvas box-filtered
        down (or up) to w×h, computed straight from the cells (k_raster_view; the canvas itself is never written)."""
        k_canvas, k_view = raster_kernel(self.cw, self.ch, self.hcw)
        sh, hud = self.rows * self.ch, int(self.hud_on)
        if view is None:
            launch(self, k_canvas, dim=(self.OH, self.OW), device=self.dev,
                   inputs=[pix, self.glyph, self.fg, self.bg, self.atlas.masks, sh, self.hud_g, self.hud_fg,
                           self.hatlas.masks, self.hch, self.hud_bg, self.OW, self.OH, hud])
        else:
            w, h = view
            launch(self, k_view, dim=(h, w), device=self.dev,
                   inputs=[pix, self.glyph, self.fg, self.bg, self.atlas.sat, sh, self.hud_g, self.hud_fg,
                           self.hatlas.sat, self.hch, self.hud_bg, self.OW, self.OH, hud, w, self.OW / w, self.OH / h])

    def frame(self, c, pix, timed=False, view=None):
        """One whole frame: scene → cells → pixels written into `pix` (uint32 RGBA, bottom row first): the canvas,
        or with view=(w, h) the canvas scaled to w×h (see raster)."""
        if not timed:
            with self.graph:                                  # recorded, then submitted as one CUDA graph
                self.render_scene(c)
                self.render_cells()
                self.raster(pix, view)
            if self.frame_no % 15 == 0:                       # after the frame's kernels: reads this frame's lum
                self.update_exposure()
            self.frame_no += 1
            return
        t0 = time.perf_counter()
        self.render_scene(c)
        if timed:
            wp.synchronize_device(self.dev); t1 = time.perf_counter()
        self.render_cells()
        if timed:
            wp.synchronize_device(self.dev); t2 = time.perf_counter()
        self.raster(pix, view)
        if timed:
            wp.synchronize_device(self.dev); t3 = time.perf_counter()
            for k, v in (("scene", t1 - t0), ("cells", t2 - t1), ("raster", t3 - t2)):
                self.timings.setdefault(k, []).append(v)
        if self.frame_no % 15 == 0:
            self.update_exposure()
        self.frame_no += 1
