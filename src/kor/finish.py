"""From surfaces and light to the window's pixels: mist, the river, bloom, grading and the overlay (HUD).

Two sizes on purpose. Whatever belongs to one art pixel (the ripple's shift, normal, gloss, mist) is worked out once at
canvas size, in k_surface; it leaves each pixel as `gain · light + own`. Only what must be smooth, the light and the bloom,
is read bilinearly for each window pixel, in k_window, which also grades. So the window's 2 million pixels stay cheap, and the
river costs no more than the shore: it is a canvas pixel that takes its surface from somewhere else."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import warp as wp

from .canvas import k_clear
from .gbuffer import Surface, encode_srgb
from .launch import launch
from .util import mix
from .wind import Wind, WindState, wind_at

wp.set_module_options({"enable_backward": False})             # no gradients needed: compiles in half the time
SUN_STEPS = 26                                               # ≈ 100 px
LEVELS = 4                                                   # of bloom; the widest has pixels of 16 canvas pixels
# Kernels count time in float32, which would stutter after days (or with t = time.time()). So t starts again every 22 hours,
# unseen: the noise repeats after PERIOD bumps, and every rate in here that is multiplied by t brings DAY_LONG to a multiple
# of it (multiples of 0.05 do).
PERIOD = 4096
DAY_LONG = PERIOD / 0.05
LAP = 2 * np.pi * 9126 / DAY_LONG                            # 0.7 rad/s, a whole number of waves in that time


@dataclass(frozen=True)
class Look:
    """How a scene is developed. Look() is neutral: flat colours come out as drawn. Colours are linear light.
    Frozen, so that an unchanged Look costs nothing: use dataclasses.replace() or Look.mix()."""
    ambient: tuple = (0.0, 0.0, 0.0)         # light from everywhere, added to the light field
    exposure: float = 1.0
    shoulder: float = 1.0                    # brightness from which highlights are pressed together; 1: they clip
    saturation: float = 1.0
    contrast: float = 1.0
    shadows: tuple = (1.0, 1.0, 1.0)         # tint of dark parts …
    highlights: tuple = (1.0, 1.0, 1.0)      # … and of bright ones
    vignette: float = 0.0                    # how much light the corners lose
    bloom: float = 0.0                       # how much of the light above `threshold` spreads
    threshold: float = 1.0
    mist: float = 0.0                        # density towards the horizon (Surface.far = 1)
    mist_low: float = 0.0                    # opacity of the banks that drift over the ground, 0 … 1
    mist_rise: float = 40.0                  # how high mist stands above the waterline (without water: the bottom)
    mist_color: tuple = (0.6, 0.65, 0.7)     # what it reflects; the light gives it its colour
    sun: tuple = (0.0, 0.0, 0.0)             # light from one side: rims on what faces it, shadows behind what is solid, and
    sun_from: tuple = (0.5, -0.86)           # shafts in the mist. sun_from: the way to it (x right, y down), length 1

    mix = staticmethod(mix)                  # mix(a, b, k): a … b for k = 0 … 1: dusk falling, a storm coming up


@dataclass(frozen=True)
class Water:
    """A river across the whole canvas, from row `y` down; it covers what is drawn there, except surfaces with far < 0
    (reeds and posts that stand in front of it)."""
    y: float                                 # the waterline, in canvas pixels
    color: tuple = (0.020, 0.045, 0.055)     # the water itself, linear, under white light
    clarity: float = 0.85                    # how much of a mirror it is
    ripple: float = 1.0                      # 0: a still mirror, 1: a river, 2: a storm; the wind adds to it
    reach: float = 2.0                       # canvas pixels mirrored per row, on average. At the shore it is always 1, so
                                             # people keep their shape; further down treetops and sky are squeezed in
    glint: float = 1.0                       # crests that catch light, the paths under lamps, the line at the shore


# Starting points. Muted, with one strong colour each; the light field and the art bring the rest.
DAY = Look(ambient=(0.30, 0.35, 0.40), exposure=1.16, shoulder=0.66, saturation=1.02, contrast=1.14, shadows=(0.92, 1.0, 1.08),
           highlights=(1.05, 1.01, 0.93), vignette=0.14, bloom=0.35, threshold=0.90, mist=0.95, mist_low=0.24,
           mist_rise=34.0, mist_color=(0.70, 0.76, 0.72))
DUSK = Look(ambient=(0.17, 0.13, 0.20), exposure=1.05, shoulder=0.55, saturation=1.02, contrast=1.16, shadows=(0.95, 0.94, 1.14),
            highlights=(1.08, 0.99, 0.88), vignette=0.28, bloom=0.60, threshold=0.70, mist=1.5, mist_low=0.35,
            mist_rise=42.0, mist_color=(0.95, 0.62, 0.52))
NIGHT = Look(ambient=(0.016, 0.030, 0.056), exposure=1.25, shoulder=0.50, saturation=1.08, contrast=1.10,
             shadows=(0.86, 0.98, 1.20), highlights=(1.06, 1.0, 0.92), vignette=0.36, bloom=0.80, threshold=0.60, mist=1.3,
             mist_low=0.45, mist_rise=38.0, mist_color=(0.68, 0.70, 0.78))
STORM = Look(ambient=(0.11, 0.135, 0.15), exposure=0.95, shoulder=0.60, saturation=0.62, contrast=1.20,
             shadows=(0.92, 1.02, 1.08), highlights=(0.97, 1.0, 1.02), vignette=0.36, bloom=0.35, threshold=0.75, mist=2.3,
             mist_low=0.60, mist_rise=70.0, mist_color=(0.55, 0.62, 0.66))


@wp.struct
class GLook:
    ambient: wp.vec3
    exposure: float
    shoulder: float
    saturation: float
    contrast: float
    shadows: wp.vec3
    highlights: wp.vec3
    vignette: float
    bloom: float
    threshold: float
    mist: float
    mist_low: float
    mist_rise: float
    mist_color: wp.vec3
    sun: wp.vec3
    sun_from: wp.vec2


@wp.struct
class GWater:
    y: float
    color: wp.vec3
    clarity: float
    ripple: float
    reach: float
    glint: float


def _struct(cls, values):
    """A frozen dataclass → its kernel struct (same field names)."""
    s = cls()
    for f in fields(values):
        v = getattr(values, f.name)
        setattr(s, f.name, (wp.vec2 if len(v) == 2 else wp.vec3)(*(float(c) for c in v)) if hasattr(v, "__len__") else float(v))
    return s


# ── noise ──
@wp.func
def _hash(i: int, j: int):
    h = wp.uint32(i) * wp.uint32(0x1E3779B1) ^ wp.uint32(j) * wp.uint32(0x65EBCA77)
    h = (h ^ (h >> wp.uint32(15))) * wp.uint32(0x42B2AE3D)
    h = (h ^ (h >> wp.uint32(13))) * wp.uint32(0x27D4EB2F)
    return float((h ^ (h >> wp.uint32(16))) & wp.uint32(0xFFFF)) / 65535.0


@wp.func
def _noise(x: float, y: float):
    """Smooth value noise, 0 … 1, one bump per unit; y (where time goes) repeats after PERIOD."""
    fx = wp.floor(x)
    fy = wp.floor(y)
    i = int(fx)
    j = int(fy) & (PERIOD - 1)
    j1 = (j + 1) & (PERIOD - 1)
    u = x - fx
    v = y - fy
    u = u * u * (3.0 - 2.0 * u)
    v = v * v * (3.0 - 2.0 * v)
    return wp.lerp(wp.lerp(_hash(i, j), _hash(i + 1, j), u), wp.lerp(_hash(i, j1), _hash(i + 1, j1), u), v)


# ── the sun ──
@wp.kernel
def k_sun(sun: wp.array2d(dtype=float), g: Surface, k: GLook):
    """How much of the sun reaches each pixel, 0 … 1: a walk towards it through what is solid, in growing steps."""
    y, x = wp.tid()
    if k.sun[0] + k.sun[1] + k.sun[2] <= 0.0:
        sun[y, x] = 0.0
        return
    depth = float(0.0)
    far = float(1.0)
    for i in range(SUN_STEPS):
        step = 1.0 + 0.22 * float(i)
        px = x + int(wp.floor(k.sun_from[0] * far + 0.5))
        py = y + int(wp.floor(k.sun_from[1] * far + 0.5))
        if py < 0 or py >= g.H or depth > 5.0:
            break                                            # (beside the picture its last column goes on: a forest doesn't
        depth = depth - wp.log(1.0 - wp.min(g.solid[py, wp.clamp(px, 0, g.W - 1)], 0.98)) * step     # end at the edge)
        far = far + step
    sun[y, x] = wp.exp(-depth)


@wp.kernel
def k_soften(out: wp.array2d(dtype=float), sun: wp.array2d(dtype=float), H: int, W: int):
    """Edges of shadows one pixel soft: it takes the stripes out that whole steps leave between beams."""
    y, x = wp.tid()
    a = float(0.0)
    for j in range(-1, 2):
        for i in range(-1, 2):
            a = a + sun[wp.clamp(y + j, 0, H - 1), wp.clamp(x + i, 0, W - 1)] * float((2 - wp.abs(i)) * (2 - wp.abs(j)))
    out[y, x] = a / 16.0


# ── one art pixel ──
@wp.struct
class Parts:
    """colour = gain · light + own"""
    gain: wp.vec3
    own: wp.vec3


@wp.func
def _shade(g: Surface, flu: wp.array2d(dtype=wp.vec3), lx: wp.array2d(dtype=wp.vec3), ly: wp.array2d(dtype=wp.vec3),
           sun: wp.array2d(dtype=float), k: GLook, wind: WindState, t: float, cam: wp.vec2, ground: float, y: int, x: int):
    """The surface at (y, x) with the relief its normal gives it, its highlight, and the mist in front of it."""
    lit = g.lit[y, x]
    albedo = g.albedo[y, x]
    beam = k.sun * sun[y, x]
    light = k.ambient + flu[y, x] + beam
    n = g.normal[y, x]
    dx = lx[y, x] + beam * k.sun_from[0]
    dy = ly[y, x] + beam * k.sun_from[1]
    # relief as a factor on the smooth light, from −100 % to +100 %: so it stays smooth within an art pixel. (No light comes
    # more from one side than there is; held to that, or a dark pixel beside bright ones would flash)
    dn = dx * n[0] + dy * n[1]
    relief = wp.vec3(1.0 + dn[0] / (light[0] + 1.0e-4), 1.0 + dn[1] / (light[1] + 1.0e-4), 1.0 + dn[2] / (light[2] + 1.0e-4))
    p = Parts()
    p.gain = wp.cw_mul(albedo, wp.vec3(wp.clamp(relief[0], 0.0, 2.0), wp.clamp(relief[1], 0.0, 2.0),
                                      wp.clamp(relief[2], 0.0, 2.0))) * lit
    p.own = albedo * (1.0 - lit) + g.emit[y, x]
    gloss = g.gloss[y, x]
    if gloss > 0.0:                                           # Blinn-Phong, the light standing a little before the picture
        ax = dx[0] + dx[1] + dx[2]
        ay = dy[0] + dy[1] + dy[2]
        a = wp.sqrt(ax * ax + ay * ay) + 1.0e-6
        hv = wp.normalize(wp.vec3(0.85 * ax / a, 0.85 * ay / a, 1.5))
        nz = wp.sqrt(wp.max(0.0, 1.0 - n[0] * n[0] - n[1] * n[1]))
        s = wp.pow(wp.max(0.0, hv[0] * n[0] + hv[1] * n[1] + hv[2] * nz), 6.0 + 26.0 * gloss)
        col = wp.vec3(wp.sqrt(dx[0] * dx[0] + dy[0] * dy[0]), wp.sqrt(dx[1] * dx[1] + dy[1] * dy[1]),
                      wp.sqrt(dx[2] * dx[2] + dy[2] * dy[2]))
        p.own = p.own + wp.cw_mul(col, albedo * 0.5 + wp.vec3(0.5, 0.5, 0.5)) * (0.55 * gloss * lit * s)
    far = wp.max(g.far[y, x], 0.0)
    up = wp.max(ground - float(y), 0.0) / wp.max(k.mist_rise, 1.0)
    keep = wp.exp(-k.mist * far * (0.28 + 0.72 * wp.exp(-0.5 * up)))
    keep = keep * (1.0 - _bank(k, wind, t, float(x) + cam[0], float(y) + cam[1], up) * (0.12 + 0.88 * far))
    p.gain = p.gain * keep + k.mist_color * (1.0 - keep)      # mist is one more thing the light falls on
    p.own = p.own * keep
    return p


@wp.func
def _bank(k: GLook, wind: WindState, t: float, x: float, y: float, up: float):
    """How thick a bank of low mist is here, 0 … 1. It goes where the wind goes, and turns over slowly."""
    if k.mist_low <= 0.0 or up > 3.0:
        return 0.0
    u = (x - wind.travel * 0.22) * 0.013
    v = y * 0.045
    a = 0.65 * _noise(u, v + t * 0.05) + 0.35 * _noise(u * 2.7 + 9.0, v * 2.3 - t * 0.1)
    return k.mist_low * wp.exp(-up * up) * wp.smoothstep(0.25, 0.75, a)


# ── the river ──
@wp.func
def _dash(x: float, row: int, t: float):
    """0 … 1 along one row, unrelated to the next: a threshold on it gives dashes one art pixel high, however near."""
    return _noise(x + 400.0 * _hash(row, 71), t + 40.0 * _hash(row, 113))


@wp.func
def _mirror_row(row: float, reach: float, depth: float):
    """How many rows above the shore the water mirrors, `row` rows below it."""
    return row * (1.0 + (reach - 1.0) * row / wp.max(depth, 1.0))


@wp.kernel
def k_lamps(lamps: wp.array(dtype=wp.vec4), g: Surface, q: GWater):
    """What glows above each column of the river: its colour, and how high it stands (for the path of light below it)."""
    x = wp.tid()
    line = wp.min(int(wp.floor(q.y)), g.H)
    c = wp.vec3(0.0, 0.0, 0.0)
    ws = float(0.0)
    hs = float(0.0)
    for y in range(line):
        e = g.emit[y, x]
        v = wp.max(e[0], wp.max(e[1], e[2]))
        if v > 0.15 and g.far[y, x] >= 0.0:
            w = wp.smoothstep(0.15, 0.6, v)
            c = c + e * w
            ws = ws + w * v
            hs = hs + w * v * float(line - 1 - y)
    c = c * 0.10                                              # by its size too: a star leaves no path, the moon does
    c = c / (1.0 + 0.6 * wp.max(c[0], wp.max(c[1], c[2])))
    lamps[x] = wp.vec4(c[0], c[1], c[2], hs / wp.max(ws, 1.0e-6))


@wp.kernel
def k_surface(gain: wp.array2d(dtype=wp.vec3), own: wp.array2d(dtype=wp.vec3), light: wp.array2d(dtype=wp.vec3),
              hot: wp.array2d(dtype=wp.vec3), g: Surface, flu: wp.array2d(dtype=wp.vec3), lx: wp.array2d(dtype=wp.vec3),
              ly: wp.array2d(dtype=wp.vec3), sun: wp.array2d(dtype=float), lamps: wp.array(dtype=wp.vec4), k: GLook, q: GWater, wind: WindState, t: float,
              cam: wp.vec2):
    y, x = wp.tid()
    line = int(wp.floor(q.y))
    ground = float(line)                                      # (also when the waterline is below the view)
    p = Parts()
    if y < line or g.far[y, x] < 0.0:
        p = _shade(g, flu, lx, ly, sun, k, wind, t, cam, ground, y, x)
        L = k.ambient + flu[y, x] + k.sun * sun[y, x]
    else:
        row = float(y - line)
        # the surface lies flat: towards the viewer everything on it gets wider, taller and (with the camera) faster
        near = 1.0 + row * 0.022
        X = (float(x) + 0.5 - 0.5 * float(g.W)) / near + 0.5 * float(g.W) + cam[0]
        Z = 20.0 * wp.log(1.0 + row / 16.0)
        push = wind_at(wind, X)
        flow = X - wind.travel * 0.12
        rough = q.ripple * (0.45 + 1.1 * wp.abs(push))        # a gust is seen to run over the river
        a = _noise(flow * 0.085, Z * 0.95 + t * 0.9) - 0.5
        b = _noise(flow * 0.19 + 31.0, Z * 1.6 - t * 1.3) - 0.5
        wave = a + 0.55 * b
        # whole pixels: rows break into dashes instead of blurring
        amp = rough * (0.9 + row * 0.13)
        high = _mirror_row(row, q.reach, float(g.H - line))
        my = wp.max(line - 1 - int(high), -g.H)
        sy = my + int(wp.floor(wave * amp * 2.2 + 0.5))
        sx = x + int(wp.floor((b * 1.5 - a * 0.4) * amp * 0.9 + 0.5))
        sx = wp.clamp(wp.where(sx < 0, -sx, wp.where(sx >= g.W, 2 * g.W - 2 - sx, sx)), 0, g.W - 1)
        sy = wp.min(sy, line - 1)
        top = wp.smoothstep(0.0, 28.0, float(sy))             # above the picture there is nothing to mirror
        sy = wp.max(sy, 0)
        p = _shade(g, flu, lx, ly, sun, k, wind, t, cam, ground, sy, sx)
        L = k.ambient + flu[wp.max(my, 0), x] + k.sun * sun[wp.max(my, 0), x]     # without the ripple: light stays smooth
        # seen flat (at the shore) water mirrors; seen from above (at your feet) one looks into it
        deep = wp.smoothstep(0.0, 1.0, row / 95.0)
        mirror = q.clarity * (0.94 - 0.46 * deep) * top
        hue = q.color / wp.max(1.0e-4, wp.max(q.color[0], wp.max(q.color[1], q.color[2])))
        tint = wp.lerp(wp.vec3(0.90, 0.92, 0.94), hue, 0.10 + 0.32 * deep) * mirror
        body = q.color * ((1.0 - mirror) * (1.0 + 1.1 * wave))
        p.gain = wp.cw_mul(p.gain, tint) + body
        p.own = wp.cw_mul(p.own, tint)
        # crests catch the light that stands above them …
        gust = 0.10 * wp.abs(push) * wp.min(q.ripple, 2.0)
        crest = _dash(flow * 0.115, y - line, t * 0.8) + gust
        if crest > 0.92:
            p.gain = p.gain + wp.vec3(1.0, 1.0, 1.0) * (0.24 * q.glint * (1.0 - 0.75 * deep))
        elif crest > 0.76:
            p.own = p.own + flu[wp.max(line - 2, 0), x] * (q.glint * 0.10 * wp.exp(-row / 42.0))
        # … and under each lamp they draw a path, from its mirror image towards the viewer, wider and looser as it comes
        from_ = x + int(wp.floor((_dash(flow * 0.21, y - line, 9.0 - t * 1.1) - 0.5) * (3.0 + 0.24 * row) * 2.0 + 0.5))
        lamp = lamps[wp.clamp(from_, 0, g.W - 1)]
        off = high - lamp[3]
        path = wp.where(off < 0.0, wp.exp(-off * off / (30.0 + 0.10 * lamp[3] * lamp[3])), wp.exp(-off / 75.0))
        # still water shows the lamp and no path; in daylight the path hardly shows
        path = path * wp.min(rough * 2.0, 1.0) / (1.0 + 0.5 * (L[0] + L[1] + L[2]))
        on = _dash(flow * 0.17 + 90.0, y - line, t * 1.7) + 0.55 * path * wp.max(lamp[0], wp.max(lamp[1], lamp[2]))
        if on > 0.94:
            p.own = p.own + wp.vec3(lamp[0], lamp[1], lamp[2]) * (q.glint * 0.65 * path)
        # the shore: a broken bright line, and one that laps a little below it
        lap = 2.0 + 1.6 * wp.sin(t * LAP + X * 0.021)
        foam = float(0.0)
        if row < 1.0:
            foam = 0.18 + 0.42 * wp.smoothstep(0.46, 0.56, _noise(X * 0.085, t * 0.35))
        elif int(row) == int(lap):
            foam = 0.26 * wp.smoothstep(0.52, 0.60, _noise(X * 0.09 + 50.0, t * 0.4))
        p.gain = p.gain + wp.vec3(0.80, 0.88, 0.90) * (foam * q.glint)
        # low mist lies on the water too, thinner towards the viewer
        up = row / wp.max(k.mist_rise * 0.55, 1.0)
        m = _bank(k, wind, t, X, float(y) + cam[1], up) * 0.6
        p.gain = p.gain * (1.0 - m) + k.mist_color * m
        p.own = p.own * (1.0 - m)
    gain[y, x] = p.gain
    own[y, x] = p.own
    light[y, x] = L
    # what is bright enough to bloom, with a soft knee; capped, so that one pixel can't flood the picture
    c = (wp.cw_mul(p.gain, L) + p.own) * k.exposure
    v = wp.max(c[0], wp.max(c[1], c[2]))
    knee = 0.5 * k.threshold + 1.0e-4
    s = wp.clamp(v - k.threshold + knee, 0.0, 2.0 * knee)
    s = wp.max(s * s / (4.0 * knee), v - k.threshold)
    hot[y, x] = c * (wp.min(s, 12.0) / wp.max(v, 1.0e-4))


# ── bloom ──
@wp.kernel
def k_down(out: wp.array2d(dtype=wp.vec3), src: wp.array2d(dtype=wp.vec3), H: int, W: int):
    """Half size, 1-3-3-1 both ways: soft enough that nothing flickers when it moves by a pixel."""
    y, x = wp.tid()
    c = wp.vec3(0.0, 0.0, 0.0)
    for j in range(4):
        wy = wp.where(j == 0 or j == 3, 1.0, 3.0)
        for i in range(4):
            c = c + src[wp.clamp(2 * y - 1 + j, 0, H - 1), wp.clamp(2 * x - 1 + i, 0, W - 1)] * \
                (wy * wp.where(i == 0 or i == 3, 1.0, 3.0))
    out[y, x] = c / 64.0


@wp.func
def _bilinear(a: wp.array2d(dtype=wp.vec3), u: float, v: float, W: int, H: int):
    u = wp.clamp(u - 0.5, 0.0, float(W - 1))
    v = wp.clamp(v - 0.5, 0.0, float(H - 1))
    x = int(u)
    y = int(v)
    p = u - float(x)
    q = v - float(y)
    x1 = wp.min(x + 1, W - 1)
    y1 = wp.min(y + 1, H - 1)
    return (a[y, x] * (1.0 - p) + a[y, x1] * p) * (1.0 - q) + (a[y1, x] * (1.0 - p) + a[y1, x1] * p) * q


@wp.kernel
def k_up(out: wp.array2d(dtype=wp.vec3), src: wp.array2d(dtype=wp.vec3), H: int, W: int, keep: float, add: float):
    """out · keep + the smaller level · add"""
    y, x = wp.tid()
    out[y, x] = out[y, x] * keep + _bilinear(src, (float(x) + 0.5) * 0.5, (float(y) + 0.5) * 0.5, W, H) * add


# ── the window ──
@wp.func
def _grade(c: wp.vec3, k: GLook):
    """Linear light → display values 0 … 1."""
    s = k.shoulder
    r = 1.0 / wp.max(1.0 - s, 1.0e-3)
    c = wp.vec3(_press(c[0], s, r), _press(c[1], s, r), _press(c[2], s, r))
    c = encode_srgb(c)
    # the rest in display values, where a step looks like a step; each is nothing at its neutral value
    e = k.contrast - 1.0
    c = wp.vec3(_bend(c[0], e), _bend(c[1], e), _bend(c[2], e))
    v = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    c = wp.vec3(v, v, v) + (c - wp.vec3(v, v, v)) * k.saturation
    c = wp.cw_mul(c, k.shadows + (k.highlights - k.shadows) * v)
    # what the screen can't show ends here: a HUD or a fade that lies over white must not find more than white
    return wp.vec3(wp.clamp(c[0], 0.0, 1.0), wp.clamp(c[1], 0.0, 1.0), wp.clamp(c[2], 0.0, 1.0))


@wp.func
def _press(v: float, s: float, r: float):
    if v <= s:
        return v
    u = (v - s) * r
    return s + (1.0 - s) * u / (1.0 + u)


@wp.func
def _bend(v: float, e: float):
    return v + e * 2.0 * v * (1.0 - v) * (2.0 * v - 1.0)


@wp.kernel
def k_window(pix: wp.array(dtype=wp.uint32), gain: wp.array2d(dtype=wp.vec3), own: wp.array2d(dtype=wp.vec3),
             light: wp.array2d(dtype=wp.vec3), glow: wp.array2d(dtype=wp.vec3), hud: wp.array2d(dtype=wp.uint32),
             W: int, H: int, w: int, h: int, kx: float, ky: float, k: GLook,
             fade: float):
    i, j = wp.tid()
    ya = float(h - 1 - i) * ky                                # bottom row first (OpenGL)
    yb = ya + ky
    xa = float(j) * kx
    xb = xa + kx
    # box filter, as Canvas.present: nearest when scaled up, with exactly blended seams
    A = wp.vec3(0.0, 0.0, 0.0)
    B = wp.vec3(0.0, 0.0, 0.0)
    O = wp.vec4(0.0, 0.0, 0.0, 0.0)
    ws = float(0.0)
    for y in range(int(ya), wp.min(int(wp.ceil(yb)), H)):
        wy = wp.min(yb, float(y + 1)) - wp.max(ya, float(y))
        for x in range(int(xa), wp.min(int(wp.ceil(xb)), W)):
            a = wy * (wp.min(xb, float(x + 1)) - wp.max(xa, float(x)))
            if a > 0.0:
                A = A + gain[y, x] * a
                B = B + own[y, x] * a
                n = hud[y, x]
                if n != wp.uint32(0):
                    O = O + wp.vec4(float(n & wp.uint32(255)), float((n >> wp.uint32(8)) & wp.uint32(255)),
                                    float((n >> wp.uint32(16)) & wp.uint32(255)), float(n >> wp.uint32(24))) * a
                ws = ws + a
    ws = 1.0 / wp.max(ws, 1.0e-9)
    u = 0.5 * (xa + xb)
    v = 0.5 * (ya + yb)
    c = (wp.cw_mul(A, _bilinear(light, u, v, W, H)) + B) * (ws * k.exposure) + _bilinear(glow, u, v, W, H) * k.bloom
    dx = 2.0 * u / float(W) - 1.0
    dy = 2.0 * v / float(H) - 1.0
    r2 = 0.5 * (dx * dx + dy * dy)
    c = _grade(c * (1.0 - k.vignette * r2 * (0.4 + 0.6 * r2)), k) * 255.0
    if O[3] > 0.0 or O[0] + O[1] + O[2] > 0.0:
        O = O * ws
        c = c * (1.0 - O[3] / 255.0) + wp.vec3(O[0], O[1], O[2])
    c = c * fade
    # half a step of dither instead of rounding: dark skies don't band, and a colour drawn flat stays exactly that
    e = 52.9829189 * wp.frac(0.06711056 * float(j) + 0.00583715 * float(i))
    d = 0.004 + 0.992 * wp.frac(e)
    c = wp.vec3(wp.clamp(c[0] + d, 0.0, 255.0), wp.clamp(c[1] + d, 0.0, 255.0), wp.clamp(c[2] + d, 0.0, 255.0))
    pix[i * w + j] = (wp.uint32(int(c[0])) | (wp.uint32(int(c[1])) << wp.uint32(8)) | (wp.uint32(int(c[2])) << wp.uint32(16))
                      | (wp.uint32(255) << wp.uint32(24)))


# ── the overlay ──
@wp.kernel
def k_pack(out: wp.array2d(dtype=wp.uint32), color: wp.array2d(dtype=wp.vec3), alpha: wp.array2d(dtype=float)):
    y, x = wp.tid()
    c = color[y, x]
    out[y, x] = (_byte(c[0]) | (_byte(c[1]) << wp.uint32(8)) | (_byte(c[2]) << wp.uint32(16))
                 | (_byte(alpha[y, x]) << wp.uint32(24)))


@wp.func
def _byte(v: float):
    return wp.uint32(int(wp.clamp(v, 0.0, 1.0) * 255.0 + 0.5))


class Overlay:
    """What lies over the picture and isn't lit: a HUD, menus, text. Fill a SpriteBatch as always and show() it:

        if hud.stale(day, health, coins):    # optional: saves building the rows too
            batch.begin()
            text(batch, "Day 3", 8, 8)
            hud.show(batch)

    It has a Canvas's `color` and `mask`, so batches flush into it unchanged. On black, their blending gives a
    premultiplied colour, and their `lit` (1 by default) ends up as its opacity; rows with lit=0 therefore add light."""

    def __init__(self, W, H, dev=None):
        self.W, self.H = W, H
        self.dev = wp.get_device(dev) if dev is not None else wp.get_preferred_device()
        self.color = wp.zeros((H, W), dtype=wp.vec3, device=self.dev)
        self.mask = wp.zeros((H, W), dtype=float, device=self.dev)
        self.rgba = wp.zeros((H, W), dtype=wp.uint32, device=self.dev)       # display values, premultiplied
        self.draws = 0                                                       # times it was redrawn
        self._shown, self._key = [], None

    def stale(self, *key):
        """True if `key` differs from the last call's: time to build the rows again."""
        if key == self._key:
            return False
        self._key = key
        return True

    def show(self, *batches):
        """Shows exactly these batches, first at the back. Costs only a comparison when they are as last time."""
        now = [(b.sheet.atlas, b.rows) for b in batches]
        if len(now) == len(self._shown) and all(a is c and r == s for (a, r), (c, s) in zip(now, self._shown)):
            return
        self._shown = [(a, list(r)) for a, r in now]          # (begin() empties the batch's own list)
        self.draws += 1
        launch(self, k_clear, dim=(self.H, self.W), device=self.dev,
               inputs=[self.color, self.mask, wp.vec3(0.0, 0.0, 0.0), 0.0])
        for b in batches:
            b.flush(self)
        launch(self, k_pack, dim=(self.H, self.W), device=self.dev, inputs=[self.rgba, self.color, self.mask])


class _Level:
    """One size of the bloom pyramid; launches live on it, so that each keeps its fixed size."""

    def __init__(self, W, H, dev):
        self.W, self.H = W, H
        self.a = wp.zeros((H, W), dtype=wp.vec3, device=dev)


class Finish:
    """light: anything with canvas-size vec3 arrays .fluence, .lx and .ly (kor.light.LightField)."""

    def __init__(self, gbuffer, light, dev=None):
        self.g, self.light = gbuffer, light
        self.W, self.H = W, H = gbuffer.W, gbuffer.H
        self.dev = wp.get_device(dev) if dev is not None else gbuffer.dev
        self.gain, self.own, self.smooth = (wp.zeros((H, W), dtype=wp.vec3, device=self.dev) for _ in range(3))
        self.levels = [_Level(W, H, self.dev)]
        for _ in range(LEVELS):
            p = self.levels[-1]
            self.levels.append(_Level((p.W + 1) // 2, (p.H + 1) // 2, self.dev))
        self.lamps = wp.zeros(W, dtype=wp.vec4, device=self.dev)
        self.sun, self._beam = (wp.zeros((H, W), dtype=float, device=self.dev) for _ in range(2))
        self.no_hud = wp.zeros((H, W), dtype=wp.uint32, device=self.dev)
        self.calm = Wind(0.0, 0.0).state
        self.fade = 1.0                                       # 0: black, the overlay too (as Canvas.fade)
        self._look = self._water = False                      # what _gl and _gw were made of (None means no water)

    def render(self, pix, w, h, look, water=None, overlay=None, wind=None, t=0.0, camera=(0.0, 0.0)):
        """The finished picture at w×h into `pix` (uint32 RGBA, bottom row first). camera: the world position of the
        canvas's top-left corner; it keeps mist and ripples in place while the view moves."""
        if w < 1 or h < 1:                                    # a window without an area
            return
        if overlay is not None and (overlay.W, overlay.H) != (self.W, self.H):    # (kernels don't check bounds)
            raise ValueError(f"the overlay is {overlay.W}×{overlay.H}, the canvas {self.W}×{self.H}")
        if look is not self._look:
            self._look, self._gl = look, _struct(GLook, look)
        if water is not self._water:
            self._water, self._gw = water, _struct(GWater, water or Water(self.H))
        W, H, dev, lv, li = self.W, self.H, self.dev, self.levels, self.light
        launch(self, k_lamps, dim=W, device=dev, inputs=[self.lamps, self.g.g, self._gw])
        launch(self, k_sun, dim=(H, W), device=dev, inputs=[self._beam, self.g.g, self._gl])
        launch(self, k_soften, dim=(H, W), device=dev, inputs=[self.sun, self._beam, H, W])
        launch(self, k_surface, dim=(H, W), device=dev,
               inputs=[self.gain, self.own, self.smooth, lv[0].a, self.g.g, li.fluence, li.lx, li.ly, self.sun, self.lamps,
                       self._gl, self._gw, wind.state if wind is not None else self.calm, float(t) % DAY_LONG,
                       wp.vec2(float(camera[0]), float(camera[1]))])
        for big, small in zip(lv, lv[1:]):
            launch(small, k_down, dim=(small.H, small.W), device=dev, inputs=[small.a, big.a, big.H, big.W])
        for i in range(LEVELS - 1, -1, -1):                   # each wider one counts a little less; all together 1
            big, small = lv[i], lv[i + 1]
            launch(big, k_up, dim=(big.H, big.W), device=dev,
                   inputs=[big.a, small.a, small.H, small.W, 0.42 if i else 0.0, 0.58 if i else 1.0])
        launch(self, k_window, dim=(h, w), device=dev,
               inputs=[pix, self.gain, self.own, self.smooth, lv[0].a, overlay.rgba if overlay is not None else self.no_hud,
                       W, H, w, h, W / w, H / h, self._gl, float(self.fade)])

    def image(self, w, h, look, *args, **kw):
        """render() as a PIL image (a readback: for screenshots and tests)."""
        from PIL import Image
        pix = wp.zeros(w * h, dtype=wp.uint32, device=self.dev)
        self.render(pix, w, h, look, *args, **kw)
        return Image.fromarray(np.ascontiguousarray(pix.numpy().view(np.uint8).reshape(h, w, 4)[::-1, :, :3]), "RGB")
