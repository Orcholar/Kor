"""Light that spreads, casts shadows and bounces, solved anew every frame: 2-D global illumination for a `Stage`.

The method is that of "Holographic Radiance Cascades for 2D Global Illumination" (2025). For each quarter of the compass, level n
has a probe on every 2^n-th column and on every row, and splits the quarter into 2^n cones. Rays of level n + 1 are made of
two of level n, so nothing is traced over long distances; then the light in the cones is gathered from the farthest level
to the nearest. The work is the same whatever the scene holds and however many lamps there are, and there is no noise and
nothing to wait for: a light that moves leaves no trail. Unlike the usual cascades (probes thinned out along both axes) it
shows no rings around small, bright sources, and those are what a night is lit by.

Probes stand at the corners of 2 × 2 blocks of pixels, but rays are traced through the full-size picture, and the last step
goes from each pixel to the probes it can see. So a wall one pixel thick stops light and has a bright and a dark side.

Surfaces throw light back one frame later. What falls on them is kept per face of a pixel, so that a wall lit from the
left shines to the left only, and by the cosine, as a matt wall does: the light in the end is that of radiosity."""

from __future__ import annotations

import math
from array import array

import numpy as np
import warp as wp

from .launch import launch, upload
from .util import F32, TAU

wp.set_module_options({"enable_backward": False})             # no gradients needed: compiles in half the time

DIRECT = 3              # levels 0 … 2 are traced pixel by pixel, the others are put together from them
FIXED = 16384.0         # lamps are summed in fixed point: whole numbers add up to the same in any order
MOST = 8192.0           # brighter than this is cut off: half floats end at 65504, and one inf would black out the picture
FLAME = 0.5             # how opaque a pixel is that glows without being solid (a flame): thick flames aren't brighter than drawn
NEAR_LAMP = 48.0        # px beyond the margin where a lamp off-screen has faded out


# ── four halves in one word: one load for the GPU instead of four ──
@wp.func_native("""
    x = x < 65504.0f ? x : 65504.0f; y = y < 65504.0f ? y : 65504.0f; z = z < 65504.0f ? z : 65504.0f;    // (no inf)
    wp::half a = wp::float_to_half(x), b = wp::float_to_half(y), c = wp::float_to_half(z), d = wp::float_to_half(w);
    return wp::uint64(a.u) | (wp::uint64(b.u) << 16) | (wp::uint64(c.u) << 32) | (wp::uint64(d.u) << 48);
""")
def pack4(x: float, y: float, z: float, w: float) -> wp.uint64: ...


@wp.func_native("""
    wp::half a, b, c, d;
    a.u = (unsigned short)(p); b.u = (unsigned short)(p >> 16); c.u = (unsigned short)(p >> 32); d.u = (unsigned short)(p >> 48);
    return wp::vec4(wp::half_to_float(a), wp::half_to_float(b), wp::half_to_float(c), wp::half_to_float(d));
""")
def unpack4(p: wp.uint64) -> wp.vec4: ...


@wp.func_native("""
    wp::half a = wp::float_to_half(x), b = wp::float_to_half(y);
    return wp::uint32(a.u) | (wp::uint32(b.u) << 16);
""")
def pack2(x: float, y: float) -> wp.uint32: ...


@wp.func_native("""
    wp::half a, b;
    a.u = (unsigned short)(p); b.u = (unsigned short)(p >> 16);
    return wp::vec2(wp::half_to_float(a), wp::half_to_float(b));
""")
def unpack2(p: wp.uint32) -> wp.vec2: ...


@wp.func_native("""
    auto q = [](float v) { return wp::uint32((v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v) * 255.0f + 0.5f); };
    return q(x) | (q(y) << 8) | (q(z) << 16) | (q(w) << 24);
""")
def pack_shares(x: float, y: float, z: float, w: float) -> wp.uint32: ...


@wp.func_native("""return ((p >> (8 * k)) & 255u) * (1.0f / 255.0f);""")
def share(p: wp.uint32, k: int) -> float: ...


@wp.func
def sample_bilinear(a: wp.array2d(dtype=wp.vec3), u: float, v: float):
    """a at (u, v) in its own pixels, centres at +0.5; the edge goes on outside."""
    h, w = a.shape[0], a.shape[1]
    x, y = wp.clamp(u - 0.5, 0.0, float(w - 1)), wp.clamp(v - 0.5, 0.0, float(h - 1))
    x0, y0 = int(x), int(y)
    x1, y1 = wp.min(x0 + 1, w - 1), wp.min(y0 + 1, h - 1)
    fx, fy = x - float(x0), y - float(y0)
    return (a[y0, x0] * (1.0 - fx) + a[y0, x1] * fx) * (1.0 - fy) + (a[y1, x0] * (1.0 - fx) + a[y1, x1] * fx) * fy


# ── what light passes through ──
@wp.func
def solid_at(solid: wp.array2d(dtype=float), y: int, x: int):
    """The edge goes on outside: the ground doesn't end there, and no sky shines into it from the side."""
    return wp.clamp(solid[wp.clamp(y, 0, solid.shape[0] - 1), wp.clamp(x, 0, solid.shape[1] - 1)], 0.0, 1.0)


@wp.func
def in_sight(solid: wp.array2d(dtype=float), y0: int, x0: int, y1: int, x1: int):
    """How open the way between two pixels is. What the first one is buried in doesn't count: a lamp may hang on a post."""
    n = wp.max(wp.abs(x1 - x0), wp.abs(y1 - y0))
    open, out = float(1.0), int(0)
    y, x = y0, x0
    for k in range(n + 1):
        v = y0 + int(wp.floor(float((y1 - y0) * k) / float(wp.max(n, 1)) + 0.5))
        u = x0 + int(wp.floor(float((x1 - x0) * k) / float(wp.max(n, 1)) + 0.5))
        o = 1.0 - solid_at(solid, v, u)
        if u != x and v != y:                               # (nor does light slip between two that touch at the corners)
            o = wp.min(o, 1.0 - wp.min(solid_at(solid, v, x), solid_at(solid, y, u)))
        if o > 0.5:
            out = 1
        if out == 1:
            open = wp.min(open, o)
        y, x = v, u
    return wp.where(out == 1, open, 0.0)


@wp.func
def sane(e: wp.vec3):
    """No light below 0, and neither NaN nor inf, which would stay for good: surfaces throw back the last frame's light."""
    return wp.vec3(wp.where(e[0] > 0.0, wp.min(e[0], MOST), 0.0), wp.where(e[1] > 0.0, wp.min(e[1], MOST), 0.0),
                   wp.where(e[2] > 0.0, wp.min(e[2], MOST), 0.0))


@wp.kernel
def k_lamps(lamp: wp.array(dtype=float), n: int, total: int, margin: int, solid: wp.array2d(dtype=float),
            acc: wp.array2d(dtype=wp.vec3i)):
    """One thread per pixel of each lamp's box. lamp: x, y, radius, r, g, b, and as whole numbers: the width of its box and the
    threads before it."""
    i = wp.tid()
    if i >= total:
        return
    lo, hi = int(0), int(n - 1)                             # the lamp this thread belongs to
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if wp.cast(lamp[8 * mid + 7], int) <= i:
            lo = mid
        else:
            hi = mid - 1
    o = 8 * lo
    H, W = acc.shape[0], acc.shape[1]
    x, y, r = lamp[o] + float(margin), lamp[o + 1] + float(margin), lamp[o + 2]
    cx, cy = wp.clamp(x, 1.0, float(W - 1)), wp.clamp(y, 1.0, float(H - 1))     # those too far out shine from the edge
    fade = 1.0 - wp.length(wp.vec2(x - cx, y - cy)) / NEAR_LAMP
    R = wp.max(1.4 * r, 4.0)                                # a soft disc, wide enough not to flicker as it moves
    w, j = wp.cast(lamp[o + 6], int), i - wp.cast(lamp[o + 7], int)
    h = wp.min(int(wp.ceil(2.0 * R)) + 1, H)
    px = wp.clamp(int(wp.floor(cx - R)), 0, W - w) + j % w
    py = wp.clamp(int(wp.floor(cy - R)), 0, H - h) + j // w
    if py >= H:                                             # (the host may round the height of the box up)
        return
    dx, dy = float(px) + 0.5 - cx, float(py) + 0.5 - cy
    f = 1.0 - (dx * dx + dy * dy) / (R * R)
    if f > 0.0 and fade > 0.0:                              # (false for NaN, too)
        # as much light as a flat disc of that radius sends out: 2 r · colour = the sum over all of (1 − d²/R²)²
        c = sane(wp.vec3(lamp[o + 3], lamp[o + 4], lamp[o + 5]) * (fade * 2.0 * r / (1.0472 * R * R)))
        # and it is cut off at walls, or a lamp close to one would shine on the other side as well
        f *= f * FIXED * in_sight(solid, int(cy) - margin, int(cx) - margin, py - margin, px - margin)
        wp.atomic_add(acc, py, px, wp.vec3i(int(c[0] * f + 0.5), int(c[1] * f + 0.5), int(c[2] * f + 0.5)))


@wp.func
def veil(e: wp.vec3):
    """How opaque glowing air is. A faint glow hardly at all: it must not cast a shadow in the light of others."""
    m = wp.max(e[0], wp.max(e[1], e[2]))
    return FLAME * m * m / (m * m + 0.05)


@wp.func
def lum(r: float, g: float, b: float):
    return 0.3 * r + 0.55 * g + 0.15 * b


@wp.kernel
def k_medium(solid: wp.array2d(dtype=float), emit: wp.array2d(dtype=wp.vec3), albedo: wp.array2d(dtype=wp.vec3),
             lit: wp.array2d(dtype=float), last: wp.array2d(dtype=wp.uint64), faces: wp.array2d(dtype=wp.uint32), bounce: float,
             margin: int, acc: wp.array2d(dtype=wp.vec3i), med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32)):
    """Each pixel as a ray meets it: the light it adds over one pixel's length, and its optical depth. `sides`: how much of that
    light a ray sees through each face (numbered like the quarters: 0 is met by rays that go right …). A wall one pixel
    thick throws light back to the side it came from, not to the other."""
    i, j = wp.tid()
    y, x = i - margin, j - margin
    q = acc[i, j]
    acc[i, j] = wp.vec3i(0, 0, 0)
    s = solid_at(solid, y, x)
    glow = wp.vec3(float(q[0]), float(q[1]), float(q[2])) * ((1.0 - s) / FIXED)
    # a slanted line of pixels that touch only at their corners would let slanted rays slip through: close the corners
    u, l, r = solid_at(solid, y - 1, x), solid_at(solid, y, x - 1), solid_at(solid, y, x + 1)
    a, b = wp.min(u, l), wp.min(u, r)
    shut = s
    if a > s:
        shut = wp.max(shut, a * (1.0 - solid_at(solid, y - 1, x - 1)))
    if b > s:
        shut = wp.max(shut, b * (1.0 - solid_at(solid, y - 1, x + 1)))
    o = 0.0
    each = pack_shares(1.0, 1.0, 1.0, 1.0)
    if x >= 0 and y >= 0 and x < solid.shape[1] and y < solid.shape[0]:
        e = sane(emit[y, x])
        o = veil(e)
        glow = glow + e * s
        for k in range(9):                                  # flames spread a little: rays then don't miss the smallest ones
            dy, dx = k // 3 - 1, k % 3 - 1
            v, h = y + dy, x + dx
            if v >= 0 and h >= 0 and v < solid.shape[0] and h < solid.shape[1]:
                e = sane(emit[v, h])
                w = float((2 - wp.abs(dy)) * (2 - wp.abs(dx))) / 16.0
                if k != 4:                                  # not into a wall, nor between two that touch at the corners
                    w *= (1.0 - s) * (1.0 - wp.min(solid_at(solid, y, h), solid_at(solid, v, x)))
                glow += e * (w * veil(e) * (1.0 - wp.clamp(solid[v, h], 0.0, 1.0)))
        A = sane(albedo[y, x])
        A = wp.vec3(wp.min(A[0], 0.95), wp.min(A[1], 0.95), wp.min(A[2], 0.95))
        f = unpack4(last[y, x])
        back = wp.cw_mul(A, wp.vec3(f[0], f[1], f[2])) * (bounce * shut * wp.clamp(lit[y, x], 0.0, 1.0))
        # what is solid throws light back like a matt wall, leaves and smoke the same way in all directions
        p = faces[y, x]
        t = wp.vec4(share(p, 0), share(p, 1), share(p, 2), share(p, 3)) * (3.1416 * shut)
        t += wp.vec4(1.0, 1.0, 1.0, 1.0) * (1.0 - shut)
        most = wp.max(wp.max(t[0], t[1]), wp.max(t[2], t[3]))
        own, thrown = lum(glow[0], glow[1], glow[2]), lum(back[0], back[1], back[2])
        if thrown > 0.0:
            n = 1.0 / wp.max(own + thrown * most, 1.0e-9)
            each = pack_shares((own + thrown * t[0]) * n, (own + thrown * t[1]) * n, (own + thrown * t[2]) * n,
                                (own + thrown * t[3]) * n)
        glow += back * most
    tau = -wp.log(wp.max((1.0 - shut) * (1.0 - o), 1.0e-7))
    med[i, j] = pack4(glow[0], glow[1], glow[2], tau)
    sides[i, j] = each


# ── the cascades ──
# Quarters: 0 right, 1 left, 2 down, 3 up. Within one, `a` counts probes ahead and `c` across (down or right). All four lie in one
# array per level, across innermost, so that neighbouring threads read neighbouring words.
@wp.struct
class Grid:
    gw: int             # probes across the picture and down it
    gh: int
    air: float          # optical depth of one pixel of air


@wp.func
def along(g: Grid, q: int):
    return wp.where(q < 2, g.gw, g.gh)


@wp.func
def across(g: Grid, q: int):
    return wp.where(q < 2, g.gh, g.gw)


@wp.func
def slot(g: Grid, q: int, n: int, per: int, a: int, k: int, c: int):
    """Where level n keeps ray or cone k (of `per`) of probe (a, c)."""
    r = (1 << n) - 1
    h, v = ((g.gw + r) >> n) * per * g.gh, ((g.gh + r) >> n) * per * g.gw
    base = wp.where(q < 2, q * h, 2 * h + (q - 2) * v)
    return base + (a * per + k) * across(g, q) + c


@wp.func
def place(g: Grid, n: int, per: int, i: int):
    """slot() backwards: (q, a, k, c)."""
    r = (1 << n) - 1
    h, v = ((g.gw + r) >> n) * per * g.gh, ((g.gh + r) >> n) * per * g.gw
    q = int(0)
    if i >= 2 * h:
        i -= 2 * h
        q = 2 + i // v
        i -= (q - 2) * v
    else:
        q = i // h
        i -= q * h
    C = across(g, q)
    u = i // C
    return wp.vec4i(q, u // per, u % per, i - u * C)


@wp.func
def med_at(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), g: Grid, q: int, side: int, a: int, c: int):
    """The medium at pixel a ahead, c across, of quarter q, for a ray that comes in through face q or `side`."""
    A, C = 2 * along(g, q), 2 * across(g, q)
    e, f = wp.clamp(a, 0, A - 1), wp.clamp(c, 0, C - 1)
    out = e != a or f != c
    if q == 1 or q == 3:
        e = A - 1 - e
    y, x = wp.where(q < 2, f, e), wp.where(q < 2, e, f)
    m = unpack4(med[y, x])
    if out:                                                 # what stands at the edge goes on outside, but sends no light
        m = wp.vec4(0.0, 0.0, 0.0, m[3])
    elif m[3] > 0.0:
        p = sides[y, x]
        w = wp.max(share(p, q), share(p, side))
        m = wp.vec4(m[0] * w, m[1] * w, m[2] * w, m[3])
    return m


@wp.func
def next_to(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), g: Grid, q: int, side: int, px: int, py: int):
    """The medium at the pixel after (px, py) in direction q."""
    a, c = wp.where(q < 2, px, py), wp.where(q < 2, py, px)
    if q == 1 or q == 3:
        a = 2 * along(g, q) - 1 - a
    return med_at(med, sides, g, q, side, a + 1, c)


@wp.func
def walk(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), g: Grid, q: int, a0: int, c0: float, slope: float,
         pixels: int):
    """Along a ray, a pixel ahead at a time: the light it gathers, and how much light gets through."""
    step = wp.sqrt(1.0 + slope * slope)
    side = q                                                # the face it meets if it comes from the side
    if slope != 0.0:
        side = wp.where(q < 2, 2, 0) + wp.where(slope > 0.0, 0, 1)
    L, t = wp.vec3(0.0, 0.0, 0.0), float(1.0)
    for s in range(pixels):
        m = med_at(med, sides, g, q, side, a0 + s, int(wp.floor(c0 + slope * (float(s) + 0.5))))
        d = wp.exp(-step * m[3])
        L += wp.vec3(m[0], m[1], m[2]) * (t * (1.0 + (step - 1.0) * d))
        t *= d
    return wp.vec4(L[0], L[1], L[2], t)


@wp.func
def straight(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), g: Grid, q: int, a0: int, c0: int,
             pixels: int):
    """Straight ahead a ray runs between two rows of pixels: the mean of both, or the open one along a surface."""
    r0 = walk(med, sides, g, q, a0, float(c0) - 0.5, 0.0, pixels)
    r1 = walk(med, sides, g, q, a0, float(c0) + 0.5, 0.0, pixels)
    w = (r0[3] + 1.0e-4) / (r0[3] + r1[3] + 2.0e-4)
    return r0 * w + r1 * (1.0 - w)


@wp.kernel
def k_trace(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), g: Grid, n: int,
            ray: wp.array(dtype=wp.uint64)):
    """Short rays, pixel by pixel."""
    i = wp.tid()
    K = 1 << n
    p = place(g, n, K + 1, i)
    q, k = p[0], p[2]
    slope = float(2 * k - K) / float(K)
    a, c = 2 * (p[1] << n) + 1, 2 * p[3] + 1
    r = wp.vec4(0.0, 0.0, 0.0, 0.0)
    if 2 * k == K:
        r = straight(med, sides, g, q, a, c, 2 * K)
    else:
        r = walk(med, sides, g, q, a, float(c), slope, 2 * K)
    air = wp.exp(-g.air * wp.sqrt(1.0 + slope * slope) * float(K))  # (that in the middle of the way, for all of it)
    ray[i] = pack4(r[0] * air, r[1] * air, r[2] * air, r[3])


@wp.kernel
def k_extend(half: wp.array(dtype=wp.uint64), g: Grid, n: int, tab: wp.array2d(dtype=wp.vec3), ray: wp.array(dtype=wp.uint64)):
    """A ray of level n from two of level n − 1. Those in between two of their directions take both ways, half of each."""
    i = wp.tid()
    K = 1 << n
    p = place(g, n, K + 1, i)
    q, a, k, c = p[0], 2 * p[1], p[2], p[3]
    A, C, H = (along(g, q) + (K >> 1) - 1) >> (n - 1), across(g, q), K >> 1
    out = wp.vec4(0.0, 0.0, 0.0, 0.0)
    ways = 1 + (k & 1)
    for w in range(ways):
        k0 = k // 2 + w
        k1 = k - k0
        r0 = unpack4(half[slot(g, q, n - 1, H + 1, a, k0, c)])
        c1 = c + 2 * k0 - H
        if a + 1 < A and c1 >= 0 and c1 < C:
            r1 = unpack4(half[slot(g, q, n - 1, H + 1, a + 1, k1, c1)])
            f = r0[3] * tab[n - 1, k0][2]
            r0 = wp.vec4(r0[0] + f * r1[0], r0[1] + f * r1[1], r0[2] + f * r1[2], r0[3] * r1[3])
        out += r0
    out /= float(ways)
    ray[i] = pack4(out[0], out[1], out[2], out[3])


@wp.func
def looks_up(q: int, n: int, j: int):
    """Does cone j of level n ≥ 1 look above the horizon?"""
    return q == 3 or (q < 2 and 2 * j < (1 << n))


@wp.kernel
def k_far(ray: wp.array(dtype=wp.uint64), g: Grid, n: int, tab: wp.array2d(dtype=wp.vec3), cone: wp.array(dtype=wp.uint64),
          sky: wp.array(dtype=wp.uint32)):
    """The farthest level: its rays leave the picture."""
    i = wp.tid()
    K = 1 << n
    p = place(g, n, K, i)
    q, a, j, c = p[0], p[1], p[2], p[3]
    r = (unpack4(ray[slot(g, q, n, K + 1, a, j, c)]) + unpack4(ray[slot(g, q, n, K + 1, a, j + 1, c)])) * (0.5 * tab[n, j][0])
    s = tab[n, j][1]
    cone[i] = pack4(r[0], r[1], r[2], lum(r[0], r[1], r[2]) * s)
    v = wp.where(looks_up(q, n, j), r[3], 0.0)
    sky[i] = pack2(v, v * s)


@wp.kernel
def k_gather(ray: wp.array(dtype=wp.uint64), ray2: wp.array(dtype=wp.uint64), far: wp.array(dtype=wp.uint64),
             farsky: wp.array(dtype=wp.uint32), g: Grid, n: int, tab: wp.array2d(dtype=wp.vec3),
             cone: wp.array(dtype=wp.uint64), sky: wp.array(dtype=wp.uint32)):
    """The light in cone j of a probe of level n: its two halves are cones of level n + 1, seen from the end of a ray along their
    outer edge. Every other probe also stands on level n + 1 itself: it takes the mean of its own cone there and one seen
    from two steps on, so that it doesn't look sharper than its neighbour."""
    i = wp.tid()
    K = 1 << n
    p = place(g, n, K, i)
    q, a, j, c = p[0], p[1], p[2], p[3]
    A, C = (along(g, q) + 2 * K - 1) >> (n + 1), across(g, q)
    even = (a & 1) == 0
    out, osky = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0)
    for s in range(2):
        jj, k = 2 * j + s, j + s
        cn = tab[n + 1, jj]
        r = wp.vec4(0.0, 0.0, 0.0, 0.0)
        air = 1.0
        ce = c + 2 * k - K
        if even:
            r = unpack4(ray2[slot(g, q, n + 1, 2 * K + 1, a >> 1, 2 * k, c)])
            air = tab[n + 1, 2 * k][2]
            ce = c + 4 * k - 2 * K
        else:
            r = unpack4(ray[slot(g, q, n, K + 1, a, k, c)])
            air = tab[n, k][2]
        ae = (a >> 1) + 1
        f, v = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0)
        if ae < A and ce >= 0 and ce < C:
            e = slot(g, q, n + 1, 2 * K, ae, jj, ce)
            f, v = unpack4(far[e]), unpack2(farsky[e])
        elif looks_up(q, n + 1, jj):
            v = wp.vec2(cn[0], cn[0] * cn[1])
        L = wp.vec4(r[0], r[1], r[2], lum(r[0], r[1], r[2]) * cn[1]) * cn[0] + f * (r[3] * air)
        v = v * r[3]
        if even:
            e = slot(g, q, n + 1, 2 * K, a >> 1, jj, c)
            L = (L + unpack4(far[e])) * 0.5
            v = (v + unpack2(farsky[e])) * 0.5
        out += L
        osky += v
    cone[i] = pack4(out[0], out[1], out[2], out[3])
    sky[i] = pack2(osky[0], osky[1])


@wp.kernel
def k_ahead(med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32), cone: wp.array(dtype=wp.uint64),
            sky: wp.array(dtype=wp.uint32), g: Grid, tab: wp.array2d(dtype=wp.vec3), near: wp.array(dtype=wp.uint64),
            nearsky: wp.array(dtype=wp.uint32)):
    """Rays along the outer edges of their cones spread light as if every probe stood one step farther back than it does: the
    quarters would overlap, in bright lines at 45°. So each probe takes what the next one ahead sees, through what is between.
    The mean with the probes before and after that one evens out probes that also stand on level 1 and those that don't."""
    i = wp.tid()
    p = place(g, 0, 1, i)
    q, a, c, A, C = p[0], p[1], p[3], along(g, p[0]), across(g, p[0])
    out, osky = unpack4(cone[i]) * 0.25, unpack2(sky[i]) * 0.25
    clear = float(1.0)
    L = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for s in range(1, 3):
        r = straight(med, sides, g, q, 2 * (a + s) - 1, 2 * c + 1, 2)
        L += wp.vec4(r[0], r[1], r[2], 0.0) * (0.25 * clear)
        clear *= r[3]
        f, v = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0)
        if a + s < A:
            f, v = unpack4(cone[i + s * C]), unpack2(sky[i + s * C])
        elif q == 3:
            v = wp.vec2(0.25, 0.0)
        elif q < 2:
            v = wp.vec2(tab[1, 0][0], tab[1, 0][0] * tab[1, 0][1])
        w = wp.where(s == 1, 0.5, 0.25)
        out += (L + f * (clear * wp.exp(-2.0 * g.air * float(s)))) * w
        osky += v * (clear * w)
    near[i] = pack4(out[0], out[1], out[2], out[3])
    nearsky[i] = pack2(osky[0], osky[1])


# ── from the probes to the pixels ──
@wp.func
def corner_of(q: int, after: bool):
    """The number of the neighbour at the corner that lies in direction q and after (or before) the pixel across."""
    if q < 2:
        return q + wp.where(after, 0, 2)
    return 2 * (q - 2) + wp.where(after, 0, 1)


@wp.kernel
def k_resolve(solid: wp.array2d(dtype=float), med: wp.array2d(dtype=wp.uint64), sides: wp.array2d(dtype=wp.uint32),
              near: wp.array(dtype=wp.uint64), nearsky: wp.array(dtype=wp.uint32), g: Grid, margin: int, sky: wp.vec3,
              flu: wp.array2d(dtype=wp.vec3), lx: wp.array2d(dtype=wp.vec3), ly: wp.array2d(dtype=wp.vec3),
              last: wp.array2d(dtype=wp.uint64), faces: wp.array2d(dtype=wp.uint32)):
    """What arrives at each pixel, not counting that it stops light itself. Quarter by quarter from the four probes around, as far
    as light can get from there to here. And for the next frame's bounce, `faces`: how much of it falls on each face."""
    y, x = wp.tid()
    px, py = x + margin, y + margin
    own = wp.exp(-med_at(med, sides, g, 0, 0, px, py)[3])
    real = wp.clamp(solid[y, x], 0.0, 1.0)
    if own < 0.3 and real < 0.5:                               # open, and only shut as the corner between two others: it must not
        own = 1.0 - real                                    # look around them as a surface does
    nb = wp.mat44()                                         # the neighbours: right, left, down, up
    for q in range(4):
        nb[q] = next_to(med, sides, g, q, q, px, py)
    clear = wp.vec4(wp.exp(-nb[0][3]), wp.exp(-nb[1][3]), wp.exp(-nb[2][3]), wp.exp(-nb[3][3]))
    # the nearest probe stands on a corner of this pixel, which may be shut in by walls; the farthest beyond the pixel at the
    # opposite corner
    dx, dy = 1 - 2 * (px & 1), 1 - 2 * (py & 1)
    r, l, d, u = clear[0], clear[1], clear[2], clear[3]
    corner = wp.max(wp.where(dx > 0, r, l), wp.where(dy > 0, d, u))
    across2 = wp.max(wp.where(dx > 0, l, r), wp.where(dy > 0, u, d)) * wp.exp(-med_at(med, sides, g, 0, 0, px - dx, py - dy)[3])
    F, X, Y = wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 0.0)
    face, slant = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec4(1.0, 1.0, 1.0, 1.0)
    if own < 0.99:                                          # the neighbours at the corners: right or left, down or up
        for k in range(4):
            slant[k] = wp.exp(-med_at(med, sides, g, 0, 0, px + 1 - 2 * (k & 1), py + 1 - (k & 2))[3])
    for q in range(4):
        A, C = along(g, q), across(g, q)
        a, c = wp.where(q < 2, px, py), wp.where(q < 2, py, px)
        if q == 1 or q == 3:
            a = 2 * A - 1 - a
        odd = a & 1                                         # the probe ahead is half a pixel off, or one and a half
        ahead = (a >> 1) + odd
        side = 1 - 2 * (c & 1)                              # the nearer probe across is on this side (+1: after the pixel)
        wa = 0.75 - 0.5 * float(odd)
        before, after = wp.where(q < 2, 3, 1), wp.where(q < 2, 2, 0)
        L, V, W = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0), float(0.0)
        for s in range(2):
            up = (s == 0) == (side > 0)                     # this probe lies after the pixel, across
            open = clear[wp.where(up, after, before)]
            ci = (c >> 1) + s * wp.where(side > 0, -1, 1)
            if ci < 0 or ci >= C:
                continue
            # across: linear in the open; on a surface, the sides that aren't buried
            wc = own * wp.where(s == 0, 0.75, 0.25 * open) + 1.0e-4
            wc += (1.0 - own) * (0.5 * open + wp.where(s == 0, 0.0075, 0.0025))
            seen = float(1.0)                               # the probe ahead and the one behind: is one of these two that?
            seen2 = float(1.0)
            if s == 0:
                seen, seen2 = wp.where(odd == 0, corner, 1.0), wp.where(odd == 1, corner, 1.0)
            else:
                seen, seen2 = wp.where(odd == 1, across2, 1.0), wp.where(odd == 0, across2, 1.0)
            if ahead < A:
                e = slot(g, q, 0, 1, ahead, 0, ci)
                f, v = unpack4(near[e]), unpack2(nearsky[e])
                if odd == 1:                                # through the next pixel; from a surface also around it
                    t = wp.max(clear[q], (1.0 - own) * open * slant[corner_of(q, up)])
                    m = nb[q]
                    f = f * t + wp.vec4(m[0], m[1], m[2], 0.0) * (0.25 * (1.0 - (1.0 - own) * open))
                    v = v * t
                w = wc * wa * (seen + 1.0e-4)
                L += f * w
                V += v * w
                W += w
            if ahead > 0:                                   # behind: its light comes through this pixel, or past it
                t = own * wp.where(odd == 1, 1.0, clear[q ^ 1]) + (
                    1.0 - own) * open * wp.where(odd == 1, 1.0, slant[corner_of(q ^ 1, up)])
                e = slot(g, q, 0, 1, ahead - 1, 0, ci)
                w = wc * (1.0 - wa) * t * seen2
                L += unpack4(near[e]) * w
                V += unpack2(nearsky[e]) * w
                W += w
        if W > 0.0:
            L /= W
            V /= W
        rgb = wp.vec3(L[0], L[1], L[2])
        lu = lum(rgb[0], rgb[1], rgb[2])
        s1 = wp.clamp(L[3] / wp.max(lu, 1.0e-6), -0.7071, 0.7071)
        s2 = wp.clamp(V[1] / wp.max(V[0], 1.0e-6), -0.7071, 0.7071)
        S = sky * V[0]
        # only the mean across is known; ahead lies between that of one direction (√(1−s²)) and of an even quarter (0.9)
        f1, f2 = rgb * (0.96 * wp.sqrt(1.0 - s1 * s1)) + S * (0.93 * wp.sqrt(1.0 - s2 * s2)), rgb * s1 + S * s2
        F += rgb + S
        # the light on a face, as the cosine has it: all from ahead of it, and from both sides what comes at it. A wall's own
        # light must not count as that: 0.0466 is the share of a flat wall going on to that side, at its brightness there
        ls = lum(S[0], S[1], S[2])
        face[q ^ 1] += 0.9 * (lu * wp.sqrt(1.0 - s1 * s1) + ls * wp.sqrt(1.0 - s2 * s2))
        f3 = lu * s1 + ls * s2
        if own < 0.5:
            m0, m1 = next_to(med, sides, g, q, before ^ 1, px, py), next_to(med, sides, g, q, after ^ 1, px, py)
            w0, w1 = clear[before] + 1.0e-4, clear[after] + 1.0e-4
            n = 1.0 / (w0 + w1)
            f3 -= 0.0466 * n * (w0 * lum(m0[0], m0[1], m0[2]) - w1 * lum(m1[0], m1[1], m1[2]))
            f3 = wp.where(f3 < 0.0, f3 / wp.max(w0 * n, 0.5), f3 / wp.max(w1 * n, 0.5))
            f3 *= 1.0 - clear[q] * (1.0 - slant[corner_of(q, f3 > 0.0)])   # (not past a slanted wall to the face behind)
        face[before ^ 1] += wp.max(-f3, 0.0)
        face[after ^ 1] += wp.max(f3, 0.0)
        if q == 1 or q == 3:
            f1 = -f1
        if q < 2:
            X += f1
            Y += f2
        else:
            X += f2
            Y += f1
    flu[y, x] = F
    lx[y, x] = X
    ly[y, x] = Y
    last[y, x] = pack4(F[0], F[1], F[2], 0.0)
    n = 1.0 / wp.max(lum(F[0], F[1], F[2]), 1.0e-6)         # (a face that touches another solid pixel is seen by nobody)
    faces[y, x] = pack_shares(face[0] * l * n, face[1] * r * n, face[2] * u * n,
                              face[3] * d * n)


# ── how surfaces are seen ──
# From the side one looks at the front of a wall and not into it, so the light that meets its edges is let fade over some pixels
# instead of ending at the first. Only for the eye: nothing gets through a wall by it. In cells of 4 × 4 pixels.
CELL = 4


@wp.kernel
def k_edges(solid: wp.array2d(dtype=float), flu: wp.array2d(dtype=wp.vec3), lx: wp.array2d(dtype=wp.vec3),
            ly: wp.array2d(dtype=wp.vec3), out: wp.array2d(dtype=wp.uint64), way: wp.array2d(dtype=wp.uint32),
            gap: wp.array2d(dtype=float)):
    """The light in the open pixels of a cell, times how many there are; `way`: where it comes from; `gap`: how open the cell
    is to what goes across it (a wall one pixel thick shuts it)."""
    i, j = wp.tid()
    f, d, most = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0), float(0.0)
    for a in range(CELL):
        row = float(1.0)
        for b in range(CELL):
            y, x = wp.min(i * CELL + a, flu.shape[0] - 1), wp.min(j * CELL + b, flu.shape[1] - 1)
            t = 1.0 - wp.clamp(solid[y, x], 0.0, 1.0)       # (a flame counts as open)
            f += wp.vec4(flu[y, x][0], flu[y, x][1], flu[y, x][2], 1.0) * t
            d += wp.vec2(lum(lx[y, x][0], lx[y, x][1], lx[y, x][2]), lum(ly[y, x][0], ly[y, x][1], ly[y, x][2])) * t
            row *= t
        most = wp.max(most, row)
    n = 1.0 / float(CELL * CELL)
    out[i, j] = pack4(f[0] * n, f[1] * n, f[2] * n, f[3] * n)
    way[i, j] = pack2(d[0] * n, d[1] * n)
    gap[i, j] = most


@wp.kernel
def k_fade(cells: wp.array2d(dtype=wp.uint64), gap: wp.array2d(dtype=float), src: wp.array2d(dtype=wp.uint64),
           srcway: wp.array2d(dtype=wp.uint32), step: int, fade: float, out: wp.array2d(dtype=wp.uint64),
           way: wp.array2d(dtype=wp.uint32)):
    """Spreads the light with weights that fall off exponentially: at depth d under a flat surface, half of exp(−d) is left.
    Step 0 across, 1 up and down: from inside a solid only as far as the first open air, and what lies beyond goes on as bright
    as that, so that a post outside a hut doesn't glow with the light inside. But over ground, step 0 also spreads the light
    through the open, up to the next wall: under a fire there is a round pool of it then, not a streak. Step 2 evens out what
    is left of that, across again and only within solids."""
    i, j = wp.tid()
    f, d, sum = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0), float(0.0)
    air, airway, here = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0), gap[i, j]
    for side in range(2):
        held, heldway, shut = wp.vec4(0.0, 0.0, 0.0, 0.0), wp.vec2(0.0, 0.0), float(1.0)    # the air met so far; how much not yet
        way_open = float(1.0)
        for t in range(9):
            s = wp.where(side == 0, t, -t)
            y = wp.clamp(i + wp.where(step == 1, s, 0), 0, src.shape[0] - 1)
            x = wp.clamp(j + wp.where(step == 1, 0, s), 0, src.shape[1] - 1)
            v, r, o = unpack4(src[y, x]), unpack2(srcway[y, x]), unpack4(cells[y, x])[3]
            w = wp.exp(-fade * float(t)) * wp.where(t == 0, 0.5, 1.0)
            if step == 2:
                w *= shut * (1.0 - o) + wp.where(t == 0, 1.0e-3, 0.0)
                f += v * w
                d += r * w
            else:
                f += (held + v * shut) * w
                d += (heldway + r * shut) * w
            sum += w
            if t > 0:
                way_open *= gap[y, x]
            air += v * (w * way_open)
            airway += r * (w * way_open)
            w = shut * wp.where(step == 1, o, 1.0)          # (at first the light is already that of the open part of a cell)
            held += v * w
            heldway += r * w
            shut *= 1.0 - o
    f /= sum
    d /= sum
    if step == 0 and air[3] > 1.0e-3:
        f = f * (1.0 - here) + air * (here / air[3])
        d = d * (1.0 - here) + airway * (here / air[3])
    out[i, j] = pack4(f[0], f[1], f[2], f[3])
    way[i, j] = pack2(d[0], d[1])


@wp.kernel
def k_soak(solid: wp.array2d(dtype=float), soft: wp.array2d(dtype=wp.uint64), way: wp.array2d(dtype=wp.uint32),
           flu: wp.array2d(dtype=wp.vec3), lx: wp.array2d(dtype=wp.vec3), ly: wp.array2d(dtype=wp.vec3)):
    y, x = wp.tid()
    s = wp.min(2.0 * solid[y, x], 1.0)
    if s < 0.01:
        return
    H, W = soft.shape[0], soft.shape[1]
    u = wp.clamp((float(x) + 0.5) / float(CELL) - 0.5, 0.0, float(W - 1))
    v = wp.clamp((float(y) + 0.5) / float(CELL) - 0.5, 0.0, float(H - 1))
    x0, y0 = int(u), int(v)
    x1, y1, fx, fy = wp.min(x0 + 1, W - 1), wp.min(y0 + 1, H - 1), u - float(x0), v - float(y0)
    f = (unpack4(soft[y0, x0]) * (1.0 - fx) + unpack4(soft[y0, x1]) * fx) * (1.0 - fy) + (
        unpack4(soft[y1, x0]) * (1.0 - fx) + unpack4(soft[y1, x1]) * fx) * fy
    d = (unpack2(way[y0, x0]) * (1.0 - fx) + unpack2(way[y0, x1]) * fx) * (1.0 - fy) + (
        unpack2(way[y1, x0]) * (1.0 - fx) + unpack2(way[y1, x1]) * fx) * fy
    k = wp.min(1.5, 1.0 / wp.max(f[3], 1.0e-3))             # (2: as bright as the air before it); thin things: all the light
    F = flu[y, x]
    # what is missing up to that much light, from where most of it comes
    add = wp.vec3(wp.max(f[0] * k - F[0], 0.0), wp.max(f[1] * k - F[1], 0.0), wp.max(f[2] * k - F[2], 0.0)) * s
    l = wp.max(lum(f[0], f[1], f[2]), 1.0e-6)
    flu[y, x] = F + add
    lx[y, x] = lx[y, x] + add * (d[0] / l)
    ly[y, x] = ly[y, x] + add * (d[1] / l)


class LightField:
    """lamp() any number of times, then solve() once a frame. The numbers below may be changed at any time.

    reach: how far light gets in the air, in pixels: over that distance it falls to a third, on top of spreading out (2-D
        light alone falls off only as 1/distance, and one fire would light everything). 0: clear air. The sky isn't dimmed.
    bounce: how much of the light that surfaces throw back is kept: 0 none … 1 all.
    soak: over how many pixels light fades inside a solid, as seen (up to about 12; it reaches 32 at most). Only for the eye:
        it isn't thrown back, and never lights the air behind a wall. 0: as real."""

    def __init__(self, W, H, dev=None, margin=16):
        self.W, self.H = W, H
        self.dev = dev = wp.get_device(dev) if dev is not None else wp.get_preferred_device()
        self.reach, self.bounce, self.soak = 260.0, 1.0, 12.0
        self.margin = margin                                # px around the picture that light is also followed through
        g = self.grid = Grid()
        g.gw, g.gh = -(-(W + 2 * margin) // 2), -(-(H + 2 * margin) // 2)
        self.top = max(DIRECT, math.ceil(math.log2(max(g.gw, g.gh))))
        self.fluence, self.lx, self.ly = (wp.zeros((H, W), dtype=wp.vec3, device=dev) for _ in range(3))
        self._acc = wp.zeros((2 * g.gh, 2 * g.gw), dtype=wp.vec3i, device=dev)
        self._med = wp.zeros((2 * g.gh, 2 * g.gw), dtype=wp.uint64, device=dev)
        self._sides = wp.zeros((2 * g.gh, 2 * g.gw), dtype=wp.uint32, device=dev)
        self._last, self._faces = (wp.zeros((H, W), dtype=t, device=dev) for t in (wp.uint64, wp.uint32))

        def cells(n):                                       # probes on level n, all quarters
            r = (1 << n) - 1
            return 2 * (((g.gw + r) >> n) * g.gh + ((g.gh + r) >> n) * g.gw)
        levels = range(self.top + 1)
        self._ray = [wp.zeros(cells(n) * ((1 << n) + 1), dtype=wp.uint64, device=dev) for n in levels]
        self._cone = [wp.zeros(cells(n) << n, dtype=wp.uint64, device=dev) for n in levels]
        self._sky = [wp.zeros(cells(n) << n, dtype=wp.uint32, device=dev) for n in levels]
        self._near, self._nearsky = wp.zeros_like(self._cone[0]), wp.zeros_like(self._sky[0])
        coarse = (-(-H // CELL), -(-W // CELL))
        self._soft = [tuple(wp.zeros(coarse, dtype=t, device=dev) for t in (wp.uint64, wp.uint32)) for _ in range(3)]
        self._gap = wp.zeros(coarse, dtype=float, device=dev)
        self._tab, self._reach = wp.zeros((self.top + 1, (1 << self.top) + 1), dtype=wp.vec3, device=dev), None
        self._lamps, self._area = array("f"), 16384
        self._lamp = wp.zeros(8 * 256, dtype=float, device=dev)

    def _table(self):
        """Per level and cone or ray k: the cone's share of the circle, the sine of its middle, how clear the ray's air is."""
        self._reach = self.reach
        self.grid.air = 1 / self.reach if self.reach > 0 else 0.0
        t = np.zeros(self._tab.shape + (3,), F32)
        for n in range(self.top + 1):
            s = np.arange(-(1 << n), (1 << n) + 1, 2) / (1 << n)        # slopes of the rays
            th = np.arctan(s)
            t[n, :len(s) - 1, 0] = np.diff(th) / TAU
            t[n, :len(s) - 1, 1] = np.sin((th[1:] + th[:-1]) / 2)
            t[n, :len(s), 2] = np.exp(-self.grid.air * (2 << n) * np.sqrt(1 + s * s))
        upload(self, self._tab, t.reshape(-1, 3))

    def lamp(self, x, y, radius, color):
        """A light whose source isn't seen, for this frame: a disc that shines with `color` and blocks nothing. Up to `margin`
        pixels outside the picture it is exact; farther out it fades away. Walls cut its disc off; one inside something solid
        shines only as far as its disc (at least 4 px in radius) sticks out."""
        r, g, b = color
        self._lamps.extend((x, y, radius, r, g, b))

    def lamps(self, rows):
        """Many at once: a numpy array of rows (x, y, radius, r, g, b)."""
        self._lamps.frombytes(np.asarray(rows, F32).reshape(-1, 6).tobytes())

    def forget_lamps(self):
        """Takes back the lamps added since the last solve()."""
        self._lamps = array("f")

    def reset(self):
        """After a cut to another scene: forget the light that surfaces would throw back from the last frame."""
        for a in (self.fluence, self.lx, self.ly, self._last, self._faces):
            a.zero_()

    def _send_lamps(self, solid):
        a = np.frombuffer(self._lamps, F32).reshape(-1, 6)
        self._lamps = array("f")
        H, W = self._acc.shape
        n = len(a)
        rows = np.empty((n, 8), F32)
        rows[:, :6] = a
        r = rows[:, 2] = np.fmin(np.fmax(a[:, 2], 0), 1.0e6)            # (NaN becomes 0)
        side = np.ceil(np.maximum(2.8 * r, 8.0)).astype(np.int32) + 1   # of its box, but no larger than the picture
        w, whole = np.minimum(side, W), rows.view(np.int32)             # (whole numbers: a float ends at 2²⁴)
        area = w * np.minimum(side, H)
        ends = np.cumsum(area, dtype=np.int32)
        whole[:, 6], whole[:, 7] = w, ends - area
        total = int(ends[-1])
        while self._lamp.size < rows.size:
            self._lamp = wp.zeros(2 * self._lamp.size, dtype=float, device=self.dev)
        while self._area < total:
            self._area *= 2                                 # grows to what it needs, then stays
        upload(self, self._lamp, rows.ravel())
        launch(self, k_lamps, dim=self._area, device=self.dev,
               inputs=[self._lamp, n, total, self.margin, solid, self._acc])

    def solve(self, gbuffer, sky=(0.0, 0.0, 0.0)):
        if (gbuffer.W, gbuffer.H) != (self.W, self.H):
            raise ValueError(f"a GBuffer of {gbuffer.W} × {gbuffer.H} for a LightField of {self.W} × {self.H}")
        s, g, dev, top, m = gbuffer.g, self.grid, self.dev, self.top, self.margin
        ray, cone, skyc, tab, med = self._ray, self._cone, self._sky, self._tab, (self._med, self._sides)
        if self.reach != self._reach:
            self._table()
        if self._lamps:
            self._send_lamps(s.solid)
        launch(self, k_medium, dim=self._med.shape, device=dev,
               inputs=[s.solid, s.emit, s.albedo, s.lit, self._last, self._faces, float(self.bounce), m, self._acc, *med])
        for n in range(DIRECT):
            launch(self, k_trace, dim=ray[n].size, device=dev, inputs=[*med, g, n, ray[n]])
        for n in range(DIRECT, top + 1):
            launch(self, k_extend, dim=ray[n].size, device=dev, inputs=[ray[n - 1], g, n, tab, ray[n]])
        launch(self, k_far, dim=cone[top].size, device=dev, inputs=[ray[top], g, top, tab, cone[top], skyc[top]])
        for n in range(top - 1, -1, -1):
            launch(self, k_gather, dim=cone[n].size, device=dev,
                   inputs=[ray[n], ray[n + 1], cone[n + 1], skyc[n + 1], g, n, tab, cone[n], skyc[n]])
        near, out = (self._near, self._nearsky), (self.fluence, self.lx, self.ly)
        launch(self, k_ahead, dim=cone[0].size, device=dev, inputs=[*med, cone[0], skyc[0], g, tab, *near])
        launch(self, k_resolve, dim=(self.H, self.W), device=dev,
               inputs=[s.solid, *med, *near, g, m, wp.vec3(*sky), *out, self._last, self._faces])
        if self.soak > 0:
            (a, b, c), fade = self._soft, CELL / max(self.soak, 2.0)
            launch(self, k_edges, dim=a[0].shape, device=dev, inputs=[s.solid, *out, *a, self._gap])
            launch(self, k_fade, dim=a[0].shape, device=dev, inputs=[a[0], self._gap, *a, 0, fade, *b])
            launch(self, k_fade, dim=a[0].shape, device=dev, inputs=[a[0], self._gap, *b, 1, fade, *c])
            launch(self, k_fade, dim=a[0].shape, device=dev, inputs=[a[0], self._gap, *c, 2, 2 * fade, *b])
            launch(self, k_soak, dim=(self.H, self.W), device=dev, inputs=[s.solid, *b, *out])
