"""The cell stage: a sample buffer (2x4 samples per character cell) becomes glyphs with foreground and
background colours — ascii (brightness ramp + edge glyphs), blocks (▀) or braille. `Atlas` renders every
glyph the renderer can draw into coverage masks on the GPU."""

from __future__ import annotations

import os

import numpy as np
import warp as wp

from .glyphs import BRAILLE_BITS
from .gpu import clip3, luma, vec8
from .util import F32


FONT_CANDIDATES = [
    "C:/Windows/Fonts/CascadiaMono.ttf", "C:/Windows/Fonts/CascadiaCode.ttf", "C:/Windows/Fonts/consola.ttf",
    "/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf", "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
]


EXTRA = "✻●·♭"


SYMBOL_FONTS = ["C:/Windows/Fonts/seguisym.ttf", "/System/Library/Fonts/Apple Symbols.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]   # for status-bar symbols monospace fonts lack


class Atlas:
    """Every glyph the renderer can draw, as CH×CW coverage masks on the GPU."""

    def __init__(self, cw, ch, dev):
        from PIL import Image, ImageDraw, ImageFont
        path = next((p for p in FONT_CANDIDATES if os.path.exists(p)), None)
        size = cw / 0.6
        font = ImageFont.truetype(path, int(round(size))) if path else ImageFont.load_default()
        spath = next((p for p in SYMBOL_FONTS if os.path.exists(p)), None)
        sfont = ImageFont.truetype(spath, int(round(size * 0.9))) if spath else font
        cps = [32] + list(range(33, 127)) + [0x2580] + list(range(0x2801, 0x2900)) + [ord(c) for c in EXTRA]
        self.index = {cp: i for i, cp in enumerate(cps)}
        masks = np.zeros((len(cps), ch, cw), F32)
        asc, desc = font.getmetrics() if path else (ch * 0.8, ch * 0.2)
        yoff = int(round((ch - (asc + desc)) / 2))
        for i, cp in enumerate(cps):
            if cp == 32:
                continue
            if cp == 0x2580:
                masks[i, : ch // 2] = 1
            elif 0x2800 <= cp < 0x2900:                 # braille: round dots on a 2×4 grid
                bits = cp - 0x2800
                yy, xx = np.mgrid[0:ch, 0:cw]
                for r in range(4):
                    for c in range(2):
                        if bits & int(BRAILLE_BITS[r, c]):
                            cy, cx = (r + 0.5) * ch / 4, (c + 0.5) * cw / 2
                            rad = max(0.8, min(cw / 2, ch / 4) * 0.36)
                            masks[i] = np.maximum(masks[i], np.clip(rad + 0.5 - np.hypot(yy + 0.5 - cy, xx + 0.5 - cx), 0, 1))
            elif chr(cp) in EXTRA and chr(cp) != "·" and spath:
                # symbol-font glyphs: the symbol font's metrics differ from the text font's, so put them on
                # the text baseline, centre them in the cell and shrink any that are wider than the cell
                # (Segoe UI Symbol's ● is ~1.4 cells wide and was clipped)
                f, s = sfont, chr(cp)
                x0, _, x1, _ = f.getbbox(s, anchor="ls")
                if x1 - x0 > cw - 1:
                    f = ImageFont.truetype(spath, max(1, int(f.size * (cw - 1) / (x1 - x0))))
                    x0, _, x1, _ = f.getbbox(s, anchor="ls")
                im = Image.new("L", (cw, ch), 0)
                ImageDraw.Draw(im).text(((cw - (x1 - x0)) / 2 - x0, yoff + asc), s, font=f, fill=255, anchor="ls")
                masks[i] = np.asarray(im, F32) / 255
            else:
                im = Image.new("L", (cw, ch), 0)
                ImageDraw.Draw(im).text((0, yoff), chr(cp), font=font, fill=255)
                masks[i] = np.asarray(im, F32) / 255
        self.masks = wp.array(masks, dtype=float, device=dev)
        # summed-area tables, (G, ch+1, cw+1): sat[g, v, u] = coverage of glyph g summed over rows < v, columns < u.
        # Bilinear interpolation of it is the exact integral of the (piecewise-constant) mask up to a fractional
        # corner, which is what k_raster_view needs to box-filter a glyph over any sub-rectangle.
        sat = np.zeros((len(cps), ch + 1, cw + 1), np.float64)
        sat[:, 1:, 1:] = masks.astype(np.float64).cumsum(1).cumsum(2)
        self.sat = wp.array(sat.astype(F32), dtype=float, device=dev)
        self.cw, self.ch = cw, ch

    def idx(self, s):
        return np.array([self.index.get(ord(c), 0) for c in s], np.int32)


@wp.kernel
def k_cells_ascii(src: wp.array2d(dtype=wp.vec3), glyph: wp.array2d(dtype=wp.int32),
                  fgo: wp.array2d(dtype=wp.vec3), bgo: wp.array2d(dtype=wp.vec3), lumo: wp.array2d(dtype=float),
                  expo: float, ramp_idx: wp.array(dtype=wp.int32), ramp_ink: wp.array(dtype=float),
                  edge_idx: wp.array(dtype=wp.int32), edge_t: wp.array2d(dtype=float)):
    cy, cx = wp.tid()
    lum = vec8()
    avg = wp.vec3(0.0, 0.0, 0.0)
    lmin = float(9.0)
    lmax = float(-9.0)
    for k in range(8):
        c = src[cy * 4 + k // 2, cx * 2 + k % 2]
        avg = avg + c
        l = luma(c)
        lum[k] = l
        lmin = wp.min(lmin, l)
        lmax = wp.max(lmax, l)
    avg = avg / 8.0
    L = luma(avg)
    lumo[cy, cx] = L
    # brightness → density ramp, coloured with the cell's own colour over a darker tint of it
    v = wp.pow(wp.clamp(L / expo, 0.0, 1.0), 0.9)
    n = ramp_idx.shape[0]
    r = wp.clamp(int(v * float(n - 1) + 0.5), 0, n - 1)
    ink = ramp_ink[r]
    f = avg * (1.15 + 0.9 * (1.0 - ink)) + wp.vec3(0.055, 0.055, 0.055)
    m = wp.max(f[0], wp.max(f[1], f[2]))
    if m > 1.0:
        f = f / m                                         # scale down as a whole: keeps the hue
    g = ramp_idx[r]
    b = avg * 0.5
    if lmax - lmin > 0.216:                               # a strong edge: trace it with a shaped character
        mean = float(0.0)
        for k in range(8):
            mean = mean + lum[k]
        mean = mean / 8.0
        hi = wp.vec3(0.0, 0.0, 0.0)
        lo = wp.vec3(0.0, 0.0, 0.0)
        nh = float(0.0)
        for k in range(8):
            c = src[cy * 4 + k // 2, cx * 2 + k % 2]
            if lum[k] > mean:
                hi = hi + c
                nh = nh + 1.0
            else:
                lo = lo + c
        if nh > 0.0 and nh < 8.0:
            hi = hi / nh
            lo = lo / (8.0 - nh)
            lf = luma(hi)
            lb = luma(lo)
            best = int(0)
            beste = float(1.0e9)
            for e in range(edge_idx.shape[0]):
                err = float(0.0)
                for k in range(8):
                    tk = wp.clamp((lum[k] - lb) / wp.max(lf - lb, 0.004), 0.0, 1.0)
                    dlt = tk - edge_t[e, k]
                    err = err + dlt * dlt
                if err < beste:
                    beste = err
                    best = e
            g = edge_idx[best]
            f = clip3(hi * 1.1 + wp.vec3(0.04, 0.04, 0.04))
            b = lo * 0.8
    glyph[cy, cx] = g
    fgo[cy, cx] = f
    bgo[cy, cx] = b


@wp.kernel
def k_cells_blocks(src: wp.array2d(dtype=wp.vec3), glyph: wp.array2d(dtype=wp.int32),
                   fgo: wp.array2d(dtype=wp.vec3), bgo: wp.array2d(dtype=wp.vec3), lumo: wp.array2d(dtype=float),
                   half: int):
    cy, cx = wp.tid()
    top = wp.vec3(0.0, 0.0, 0.0)
    bot = wp.vec3(0.0, 0.0, 0.0)
    for k in range(4):
        top = top + src[cy * 4 + k // 2, cx * 2 + k % 2]
        bot = bot + src[cy * 4 + 2 + k // 2, cx * 2 + k % 2]
    glyph[cy, cx] = half
    fgo[cy, cx] = top / 4.0
    bgo[cy, cx] = bot / 4.0
    lumo[cy, cx] = luma((top + bot) / 8.0)


@wp.kernel
def k_cells_braille(src: wp.array2d(dtype=wp.vec3), glyph: wp.array2d(dtype=wp.int32),
                    fgo: wp.array2d(dtype=wp.vec3), bgo: wp.array2d(dtype=wp.vec3), lumo: wp.array2d(dtype=float),
                    expo: float, base: int):
    cy, cx = wp.tid()
    bits = int(0)
    on = wp.vec3(0.0, 0.0, 0.0)
    off = wp.vec3(0.0, 0.0, 0.0)
    non = float(0.0)
    tot = wp.vec3(0.0, 0.0, 0.0)
    for k in range(8):
        r = k // 2
        c2 = k % 2
        c = src[cy * 4 + r, cx * 2 + c2]
        tot = tot + c
        l = wp.pow(wp.clamp(luma(c) / expo, 0.0, 1.0), 0.8)
        bayer = float(0.0)                                # 2×4 ordered dither
        if k == 0:
            bayer = 0.5
        elif k == 1:
            bayer = 4.5
        elif k == 2:
            bayer = 6.5
        elif k == 3:
            bayer = 2.5
        elif k == 4:
            bayer = 1.5
        elif k == 5:
            bayer = 5.5
        elif k == 6:
            bayer = 7.5
        else:
            bayer = 3.5
        if l > bayer / 8.0 * 0.85 + 0.05:
            bit = int(1)
            if r < 3:
                bit = 1 << (r + 3 * c2)
            else:
                bit = 64 << c2
            bits = bits | bit
            on = on + c
            non = non + 1.0
        else:
            off = off + c
    lumo[cy, cx] = luma(tot / 8.0)
    if bits == 0:
        glyph[cy, cx] = 0
        fgo[cy, cx] = tot / 8.0
        bgo[cy, cx] = tot / 8.0 * 0.6
    else:
        glyph[cy, cx] = base + bits - 1
        fgo[cy, cx] = clip3(on / non * 1.15)
        if non < 8.0:
            bgo[cy, cx] = off / (8.0 - non) * 0.6
        else:
            bgo[cy, cx] = on / non * 0.6
