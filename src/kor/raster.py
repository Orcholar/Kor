"""Cells to pixels: the glyph atlas sampled into a canvas, or straight into a window-sized view as the exact
box filter of that canvas (per-glyph summed-area tables)."""

from __future__ import annotations

import warp as wp

from .gpu import comp


@wp.func
def pack(c: wp.vec3):
    r = wp.uint32(int(wp.clamp(c[0], 0.0, 1.0) * 255.0 + 0.5))
    g = wp.uint32(int(wp.clamp(c[1], 0.0, 1.0) * 255.0 + 0.5))
    b = wp.uint32(int(wp.clamp(c[2], 0.0, 1.0) * 255.0 + 0.5))
    return r | (g << wp.uint32(8)) | (b << wp.uint32(16)) | (wp.uint32(255) << wp.uint32(24))


@wp.func
def sat_at(sat: wp.array3d(dtype=float), g: int, u: float, v: float, nu: int, nv: int):
    """The integral of glyph g's mask over [0, u) × [0, v) (cell pixels, fractional): bilinear in its SAT."""
    i = wp.min(int(u), nu - 1)
    j = wp.min(int(v), nv - 1)
    fu = u - float(i)
    a = sat[g, j, i] + (sat[g, j, i + 1] - sat[g, j, i]) * fu
    b = sat[g, j + 1, i] + (sat[g, j + 1, i + 1] - sat[g, j + 1, i]) * fu
    return a + (b - a) * (v - float(j))


@wp.func
def sat_rect(sat: wp.array3d(dtype=float), g: int, u0: float, u1: float, v0: float, v1: float, nu: int, nv: int):
    """The integral of glyph g's mask over [u0, u1) × [v0, v1)."""
    return (sat_at(sat, g, u1, v1, nu, nv) - sat_at(sat, g, u0, v1, nu, nv) - sat_at(sat, g, u1, v0, nu, nv)
            + sat_at(sat, g, u0, v0, nu, nv))


_RASTER = {}


def raster_kernel(cw, ch, hcw):
    """k_raster for one cell size, with the cell size compiled in: the per-pixel divisions by cw/ch become
    multiply-shifts. One thread per canvas pixel. 330 → 268 µs at 4K/8×16, 150 → 122 µs at 1440p/6×12, output
    bit-identical (2026-11-24). (One thread per cell-row span was slower at 4K: its writes don't coalesce.)"""
    if (cw, ch, hcw) in _RASTER:
        return _RASTER[cw, ch, hcw]
    CW, CH, HCW = wp.constant(cw), wp.constant(ch), wp.constant(hcw)

    @wp.func
    def canvas_px(y: int, x: int, glyph: wp.array2d(dtype=wp.int32), fg: wp.array2d(dtype=wp.vec3),
                  bg: wp.array2d(dtype=wp.vec3), atlas: wp.array3d(dtype=float), scene_h: int,
                  hud_g: wp.array(dtype=wp.int32), hud_fg: wp.array(dtype=wp.vec3), hatlas: wp.array3d(dtype=float),
                  hch: int, hud_bg: wp.vec3, show_hud: int):
        """The colour of canvas pixel (y from the top, x)."""
        c = wp.vec3(0.0, 0.0, 0.0)
        if y < scene_h:
            cy = y // CH
            cx = x // CW
            if cx < glyph.shape[1] and cy < glyph.shape[0]:
                m = atlas[glyph[cy, cx], y - cy * CH, x - cx * CW]
                c = comp(bg[cy, cx], fg[cy, cx], m)
        elif show_hud == 1:
            hy = y - scene_h
            if hy < hch:
                k = x // HCW
                c = hud_bg
                if k < hud_g.shape[0]:
                    c = comp(hud_bg, hud_fg[k], hatlas[hud_g[k], hy, x - k * HCW])
        return c

    @wp.kernel(module="unique")
    def k_raster(pix: wp.array(dtype=wp.uint32), glyph: wp.array2d(dtype=wp.int32), fg: wp.array2d(dtype=wp.vec3),
                 bg: wp.array2d(dtype=wp.vec3), atlas: wp.array3d(dtype=float), scene_h: int,
                 hud_g: wp.array(dtype=wp.int32), hud_fg: wp.array(dtype=wp.vec3), hatlas: wp.array3d(dtype=float),
                 hch: int, hud_bg: wp.vec3, OW: int, OH: int, show_hud: int):
        y, x = wp.tid()
        c = canvas_px(y, x, glyph, fg, bg, atlas, scene_h, hud_g, hud_fg, hatlas, hch, hud_bg, show_hud)
        pix[(OH - 1 - y) * OW + x] = pack(c)                  # OpenGL textures start at the bottom row

    @wp.kernel(module="unique")
    def k_raster_view(out: wp.array(dtype=wp.uint32), glyph: wp.array2d(dtype=wp.int32),
                      fg: wp.array2d(dtype=wp.vec3), bg: wp.array2d(dtype=wp.vec3), sat: wp.array3d(dtype=float),
                      scene_h: int, hud_g: wp.array(dtype=wp.int32), hud_fg: wp.array(dtype=wp.vec3),
                      hsat: wp.array3d(dtype=float), hch: int, hud_bg: wp.vec3, OW: int, OH: int, show_hud: int,
                      w: int, kx: float, ky: float):
        """The canvas scaled to a w×h view with an exact box filter, without ever writing the canvas: a canvas
        pixel inside a cell is bg + (fg − bg)·mask, linear in the mask, so a footprint's average needs only the
        mask's integral over the covered part of each cell (≤ 2×2 cells, usually 1) — four lookups in the glyph's
        summed-area table. Matches a box filter of k_raster's canvas to ≤ 1 LSB."""
        oy, ox = wp.tid()                                     # oy counts from the bottom (OpenGL order)
        ax = float(ox) * kx                                   # footprint on the canvas: x in [ax, bx),
        bx = wp.min(ax + kx, float(OW))                       # rows (from the top) in [ty0, ty1)
        ty0 = wp.max(float(OH) - float(oy + 1) * ky, 0.0)
        ty1 = float(OH) - float(oy) * ky
        acc = wp.vec3(0.0, 0.0, 0.0)
        x1 = wp.min(bx, float(glyph.shape[1] * CW))           # the scene's cells (right of them: black)
        y1 = wp.min(ty1, float(scene_h))
        if x1 > ax and y1 > ty0:
            for cy in range(int(ty0) // CH, (int(wp.ceil(y1)) - 1) // CH + 1):
                top = float(cy * CH)
                v0 = wp.max(ty0, top) - top
                v1 = wp.min(y1, top + float(CH)) - top
                for cx in range(int(ax) // CW, (int(wp.ceil(x1)) - 1) // CW + 1):
                    left = float(cx * CW)
                    u0 = wp.max(ax, left) - left
                    u1 = wp.min(x1, left + float(CW)) - left
                    b = bg[cy, cx]
                    acc += b * ((u1 - u0) * (v1 - v0)) + (fg[cy, cx] - b) * sat_rect(sat, glyph[cy, cx], u0, u1, v0,
                                                                                     v1, CW, CH)
        if show_hud == 1:                                     # the status bar below the scene
            hy0 = wp.max(ty0, float(scene_h))
            hy1 = wp.min(ty1, float(scene_h + hch))
            if hy1 > hy0:
                v0 = hy0 - float(scene_h)
                v1 = hy1 - float(scene_h)
                xe = float(hud_g.shape[0] * HCW)
                x1 = wp.min(bx, xe)
                if x1 > ax:
                    for k in range(int(ax) // HCW, (int(wp.ceil(x1)) - 1) // HCW + 1):
                        left = float(k * HCW)
                        u0 = wp.max(ax, left) - left
                        u1 = wp.min(x1, left + float(HCW)) - left
                        acc += hud_bg * ((u1 - u0) * (v1 - v0)) + (hud_fg[k] - hud_bg) * sat_rect(
                            hsat, hud_g[k], u0, u1, v0, v1, HCW, hch)
                if bx > xe:                                   # past the last whole status-bar cell
                    acc += hud_bg * ((bx - wp.max(ax, xe)) * (hy1 - hy0))
        out[oy * w + ox] = pack(acc / ((bx - ax) * (ty1 - ty0)))

    _RASTER[cw, ch, hcw] = (k_raster, k_raster_view)
    return _RASTER[cw, ch, hcw]
