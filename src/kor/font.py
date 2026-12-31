"""A 5×7 bitmap font for the pixel look, as sprites: add_font(sheet) before build(), then text(batch, ...).

A HUD says the same thing for many frames, so text() remembers the sprites of each line it drew. Given a TextLayer instead
of a SpriteBatch, a HUD that didn't change isn't even sent to the GPU again."""

from __future__ import annotations

import numpy as np

from .launch import launch
from .sprites import TILE, SpriteBatch, k_sprites

HEIGHT = 8
# ASCII 32–126, five columns per glyph, bit 0 at the top (the classic 5×7 LCD character set)
_COLS = bytes.fromhex(
    "0000000000" "00005f0000" "0007000700" "147f147f14" "242a7f2a12" "2313086462" "3649562050" "0008070300"
    "001c224100" "0041221c00" "2a1c7f1c2a" "08083e0808" "0080703000" "0808080808" "0000606000" "2010080402"
    "3e5149453e" "00427f4000" "7249494946" "2141494d33" "1814127f10" "2745454539" "3c4a494931" "4121110907"
    "3649494936" "464949291e" "0000140000" "0040340000" "0008142241" "1414141414" "0041221408" "0201590906"
    "3e415d594e" "7c1211127c" "7f49494936" "3e41414122" "7f4141413e" "7f49494941" "7f09090901" "3e41415173"
    "7f0808087f" "00417f4100" "2040413f01" "7f08142241" "7f40404040" "7f021c027f" "7f0408107f" "3e4141413e"
    "7f09090906" "3e4151215e" "7f09192946" "2649494932" "03017f0103" "3f4040403f" "1f2040201f" "3f4038403f"
    "6314081463" "0304780403" "6159494d43" "007f414141" "0204081020" "004141417f" "0402010204" "4040404040"
    "0003070800" "2054547840" "7f28444438" "3844444428" "384444287f" "3854545418" "00087e0902" "18a4a49c78"
    "7f08040478" "00447d4000" "2040403d00" "7f10284400" "00417f4000" "7c04780478" "7c08040478" "3844444438"
    "fc18242418" "18242418fc" "7c08040408" "4854545424" "04043f4424" "3c4040207c" "1c2040201c" "3c4030403c"
    "4428102844" "4c9090907c" "4464544c44" "0008364100" "0000770000" "0041360800" "0201020402")


def add_font(sheet, prefix="font"):
    """Adds every glyph, trimmed to its own width (proportional spacing)."""
    for i in range(95):
        cols = _COLS[i * 5:i * 5 + 5]
        used = [k for k, c in enumerate(cols) if c]
        cols = cols[used[0]:used[-1] + 1] if used else b"\0\0\0"
        g = np.zeros((HEIGHT, len(cols), 4), np.uint8)
        for x, c in enumerate(cols):
            for y in range(HEIGHT):
                if c >> y & 1:
                    g[y, x] = 255
        sheet.add(f"{prefix}:{chr(32 + i)}", g, (0, 0))


def width(sheet, s, scale=1, prefix="font"):
    return max(0, sum(sheet.regions.get(f"{prefix}:{c}", sheet.regions[f"{prefix}:?"]).w + 1 for c in s) - 1) * scale


RUNS = 1024                                                  # lines remembered per batch; then the oldest goes


def text(batch, s, x, y, color=(1, 1, 1), *, align=0.0, scale=1, alpha=1.0, shadow=(0.05, 0.04, 0.07), prefix="font"):
    """One line with its top-left at (x, y); align 0.5 centres it on x, 1 right-aligns. Returns its width.
    The same line at the same place costs ~1 µs from the second time on (~2 µs per character the first time)."""
    if type(batch).draw is not SpriteBatch.draw:
        return _draw(batch, s, x, y, color, align, scale, alpha, shadow, prefix)
    sheet = batch.sheet
    runs = batch.__dict__.get("_runs")
    if runs is None or batch._runs_of != (sheet, sheet.version):
        runs, batch._runs_of = {}, (sheet, sheet.version)
        batch._runs = runs
    key = (s, x, y, color, align, scale, alpha, shadow, prefix, batch.lit, batch.camera)
    try:
        run = runs.get(key)
    except TypeError:                                         # a colour given as a list or an array
        return _draw(batch, s, x, y, color, align, scale, alpha, shadow, prefix)
    if run is None:
        at = len(batch.rows)
        w = _draw(batch, s, x, y, color, align, scale, alpha, shadow, prefix)
        if len(runs) >= RUNS:
            del runs[next(iter(runs))]
        runs[key] = batch.rows[at:], w
        return w
    batch.rows += run[0]
    return run[1]


def _draw(batch, s, x, y, color, align, scale, alpha, shadow, prefix):
    regs = batch.sheet.regions
    w = width(batch.sheet, s, scale, prefix)
    x = int(x - w * align)
    for dx, col in (((scale, shadow), (0, color)) if shadow is not None else ((0, color),)):
        cx = x + dx
        for c in s:
            r = regs.get(f"{prefix}:{c}") or regs[f"{prefix}:?"]
            if c != " ":
                batch.draw(r, cx, y + dx, scale=float(scale), tint=col, alpha=alpha)
            cx += (r.w + 1) * scale
    return w


class TextLayer(SpriteBatch):
    """A SpriteBatch for what rarely changes (a HUD: text, icons, bars). Fill it every frame as usual: when that comes out
    as it did last time, flush() draws what the GPU still has instead of packing, sending and sorting it again."""

    sent = None                                               # (the sheet and its version, the canvas, the rows)

    def flush(self, canvas):
        rows, of = self.rows, (self.sheet, self.sheet.version, canvas)
        if rows and self.sent is not None and self.sent[0] == of and self.sent[1] == rows:
            launch(self, k_sprites, dim=(canvas.H, canvas.W), device=canvas.dev,
                   inputs=[canvas.color, canvas.mask, self.inst, self.count, self.items, self.tw, self.sheet.atlas])
            return
        if self.inst is not None and (self.tw, self.th) != (-(-canvas.W // TILE), -(-canvas.H // TILE)):
            self.inst = None                                  # its tiles are for a canvas of another size: make them anew
        super().flush(canvas)
        if rows:
            self.sent = of, rows.copy()
